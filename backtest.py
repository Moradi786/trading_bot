"""Backtest of the bot's own strategies. Standard library only, no API key.

It runs analyze_signal() from trading_bot.py on Binance USDT futures 15m candles,
enters at the next open, checks the stop before the target and subtracts costs.
Settings are chosen on the first 70% of the period and judged once on the last 30%.

  python backtest.py --months 24 --coins BTC,ETH,SOL
"""
import argparse
import ast
import csv
import datetime as dt
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://data.binance.vision/data/futures/um/monthly/klines/{0}/15m/{0}-15m-{1}.zip"
COINS = "BTC,ETH,SOL,XRP,BNB,DOGE,ADA,AVAX,LINK,LTC,BCH,DOT,NEAR,UNI,AAVE,SUI,APT,ARB,OP,PEPE"
THOUSANDS = {"PEPE", "SHIB", "BONK", "FLOKI"}
BAR = 900_000
WINDOW = 199          # the bot loads 200 candles and drops the open one
MAX_HOLD = 96         # 24 hours, like AUTO_LEARN_MAX_HOURS
COOLDOWN = 24         # 6 hours, like SIGNAL_COOLDOWN_MINUTES=360
TRAIN = 0.70
SETTING = re.compile(r"^(S1_|S2_|S3_|TL_|MTF_|RANGE_ADX|MIN_SIGNAL_SCORE|MAX_SLIPPAGE|MAX_BREAKOUT|MAX_SL_PERCENT)")
STRATEGIES = {"S1": "DMI/EMA20", "S2": "Candle Setup", "S3": "HH/LL Breakout",
              "S1-S3 combined": "score of the bot", "S4 TL": "Trendline Book"}
EXITS = ("TP 1R", "TP 1.5R", "TP 2R", "TP 3R", "half 1R, rest 3R")
GRID = {"min_sl": (0, .5, .8, 1.2), "adx": (0, 20, 25), "vol": (0, 1.2, 1.5), "h4": (False, True)}
BASE = {"min_sl": 0, "adx": 0, "vol": 0, "h4": False}
# Chosen on 2024-12..2026-04 and never changed since; --frozen tests it on other years.
FROZEN = ("S4 TL", "TP 3R", {"min_sl": 1.2, "adx": 25, "vol": 1.5, "h4": True})
BASE_EXIT = "TP 2R"   # TP1 of S1-S3 in the bot


def load_settings():
    """Strategy settings from .env. No other name is read; real environment values win."""
    path = HERE / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            name, sep, value = line.partition("=")
            if sep and SETTING.match(name.strip()):
                os.environ.setdefault(name.strip(), value.split(" #")[0].strip().strip("\"'"))


def load_engine():
    """Only the pure functions and settings of the bot, without Telegram or keys."""
    sys.path.insert(0, str(HERE))
    import trendline_book as tl
    names = {"calc_rsi", "calc_atr", "calc_dmi", "calc_ema", "_swing_high", "_swing_low",
             "find_pivots", "dow_trend", "analyze_signal", "_pivot_points"}
    ns = {"os": os, "tl": tl}
    for node in ast.parse((HERE / "trading_bot.py").read_text(encoding="utf-8")).body:
        keep = isinstance(node, ast.FunctionDef) and node.name in names
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            keep = bool(SETTING.match(node.targets[0].id))
        if keep:
            exec(compile(ast.Module([node], type_ignores=[]), "trading_bot.py", "exec"), ns)
    return ns


def months_back(n, today=None):
    d = (today or dt.date.today()).replace(day=1)
    out = []
    for _ in range(n):
        d = (d - dt.timedelta(days=1)).replace(day=1)
        out.append(d.strftime("%Y-%m"))
    return out[::-1]


def parse_zip(blob):
    rows = []
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for r in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8")):
            if not r or not r[0].isdigit():
                continue
            t = int(r[0])
            rows.append((t // 1000 if t > 10 ** 14 else t, *map(float, r[1:6])))
    return rows


def download(coin, months, folder):
    symbol = ("1000" if coin in THOUSANDS else "") + coin + "USDT"
    rows, missing = {}, []
    for m in months:
        path = folder / f"{symbol}-{m}.zip"
        if not path.exists():
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(URL.format(symbol, m), timeout=60) as r:
                        path.write_bytes(r.read())
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        break
                    if attempt == 2:
                        raise
                except (urllib.error.URLError, TimeoutError):
                    if attempt == 2:
                        raise
                time.sleep(2 + attempt * 3)
        if path.exists():
            rows.update((r[0], r) for r in parse_zip(path.read_bytes()))
        else:
            missing.append(m)
    return [rows[t] for t in sorted(rows)], missing


def resample(bars, size):
    """Complete higher timeframe candles only: (close time, high, low)."""
    need, groups = size // BAR, {}
    for t, _, h, l, _, _ in bars:
        groups.setdefault(t // size, []).append((h, l))
    return [((k + 1) * size, max(x[0] for x in g), min(x[1] for x in g))
            for k, g in sorted(groups.items()) if len(g) == need]


def trend_at(engine, bars, size):
    """Function giving the bot's trend from candles that were closed at that time."""
    rows = resample(bars, size)
    closes, memo = [r[0] for r in rows], {}

    def at(now):
        n = bisect_right(closes, now)
        if n not in memo:
            part = rows[max(0, n - WINDOW):n]
            memo[n] = "NEUTRAL" if len(part) < 49 else engine["dow_trend"](
                *engine["find_pivots"]([r[1] for r in part], [r[2] for r in part]))
        return memo[n]
    return at


def simulate(bars, i, side, stop, cost, slippage_limit):
    """Outcome of every exit plan for a signal on bar i: {name: (net R, gross R, exit index)}.

    cost is the round trip cost as a fraction of price. When one candle touches both
    the stop and the target, the stop counts. A stop gapped through fills at the open.
    """
    if i + 1 >= len(bars) or bars[i + 1][0] != bars[i][0] + BAR:
        return None
    entry, signal_price = bars[i + 1][1], bars[i][4]
    risk = side * (entry - stop)
    if risk <= 0 or abs(entry / signal_price - 1) * 100 > slippage_limit:
        return None
    end = min(i + MAX_HOLD, len(bars) - 1)
    if end < i + MAX_HOLD:
        return None  # not enough future data to judge it
    charge = cost * entry / risk
    plans = {"TP 1R": [(1, 1)], "TP 1.5R": [(1.5, 1)], "TP 2R": [(2, 1)], "TP 3R": [(3, 1)],
             "half 1R, rest 3R": [(1, .5), (3, .5)]}
    out = {}
    for name, legs in plans.items():
        level, left, gross, done = -1.0, 1.0, 0.0, None
        legs = list(legs)
        for j in range(i + 1, end + 1):
            _, o, h, l, c, _ = bars[j]
            worst = side * ((l if side > 0 else h) - entry) / risk
            best = side * ((h if side > 0 else l) - entry) / risk
            opened = side * (o - entry) / risk
            if worst <= level:
                gross, done = gross + left * min(level, opened), j
                break
            while legs and best >= legs[0][0]:
                goal, share = legs.pop(0)
                gross += share * goal
                left -= share
                level = 0.0  # stop to entry, active from the next candle
            if not legs:
                done = j
                break
        if done is None:
            gross, done = gross + left * side * (bars[end][4] - entry) / risk, end
        out[name] = (gross - charge, gross, done)
    return out, risk / entry * 100


def signals_for_coin(args):
    coin, months, folder, cost, book_only = args
    load_settings()
    engine = load_engine()
    analyze = engine["analyze_signal"]
    weights = {"DMI/EMA20": engine["S1_SCORE"], "Candle Setup": engine["S2_SCORE"],
               "HH/LL Breakout": engine["S3_SCORE"]}
    minimum, bonus = engine["MIN_SIGNAL_SCORE"], engine["MTF_1H_SCORE"]
    max_sl = engine.get("MAX_SL_PERCENT", 2.0)
    limit = engine["MAX_SLIPPAGE"]
    # Report every single strategy; the bot's own score is applied below.
    engine["S1_SCORE"] = engine["S2_SCORE"] = engine["S3_SCORE"] = 1000
    bars, missing = download(coin, months, Path(folder))
    if len(bars) < WINDOW + MAX_HOLD + 200:
        return coin, [], missing, 0, None
    h1, h4 = trend_at(engine, bars, 3_600_000), trend_at(engine, bars, 14_400_000)
    found, gap = [], -1
    for i in range(1, len(bars)):
        if bars[i][0] != bars[i - 1][0] + BAR:
            gap = i  # restart the window after a hole in the data
        if i - max(gap, 0) < WINDOW:
            continue
        now = bars[i][0] + BAR
        window = bars[i - WINDOW + 1:i + 1]
        last = window[-1][4]
        window.append((now, last, last, last, last, 0.0))
        trend = h1(now)
        jobs = [analyze(window, coin, "15m", [], [], book_mode="only")]
        if trend != "NEUTRAL" and not book_only:
            jobs.append(analyze(window, coin, "15m", [], [], h4(now), trend, max_sl=max_sl, book_mode="skip"))
        for sig in jobs:
            if not sig:
                continue
            side = 1 if sig["direction"] == "LONG" else -1
            result = simulate(bars, i, side, sig["stop_loss"], cost, limit)
            if not result:
                continue
            names = sig["strategy"].split(" + ")
            if sig["book"]:
                kinds = ["S4 TL"]
            else:
                kinds = [k for k in ("S1", "S2", "S3") if STRATEGIES[k] in names]
                if sum(weights[n] for n in names) + bonus >= minimum:
                    kinds.append("S1-S3 combined")
            found.append({"coin": coin, "i": i, "t": now, "side": side, "kinds": kinds,
                          "sl": result[1], "adx": sig["adx"], "vol": sig["vol_ratio"],
                          "h4": h4(now) == ("BULLISH" if side > 0 else "BEARISH"), "exits": result[0]})
    return coin, found, missing, len(bars), (bars[0][0], bars[-1][0])


def trades(signals, kind, plan, rule):
    """One open position per coin and strategy, with the bot's cooldown per direction."""
    busy, recent, out = {}, {}, []
    for s in signals:
        if kind not in s["kinds"] or s["sl"] < rule["min_sl"] or s["adx"] < rule["adx"] \
                or s["vol"] < rule["vol"] or (rule["h4"] and not s["h4"]):
            continue
        if s["i"] < busy.get(s["coin"], -1) or s["i"] < recent.get((s["coin"], s["side"]), -10 ** 9) + COOLDOWN:
            continue
        net, gross, done = s["exits"][plan]
        busy[s["coin"]] = done
        recent[s["coin"], s["side"]] = s["i"]
        out.append((s["t"], net, gross, s["coin"], s["side"]))
    return out


def stats(rows):
    """Coins move together, so the error is calculated per day and not per trade."""
    n = len(rows)
    if not n:
        return None
    net = [r[1] for r in rows]
    mean = sum(net) / n
    days = {}
    for r in rows:
        days[r[0] // 86_400_000] = days.get(r[0] // 86_400_000, 0) + r[1] - mean
    error = math.sqrt(sum(v * v for v in days.values())) / n if len(days) > 1 else float("inf")
    win, loss = sum(x for x in net if x > 0), -sum(x for x in net if x < 0)
    total = peak = drop = 0.0
    for r in sorted(rows):
        total += r[1]
        peak = max(peak, total)
        drop = max(drop, peak - total)
    return {"n": n, "win": sum(x > 0 for x in net) / n, "mean": mean, "gross": sum(r[2] for r in rows) / n,
            "low": mean - 1.96 * error, "high": mean + 1.96 * error, "pf": win / loss if loss else float("inf"),
            "total": total, "drawdown": drop, "error": error}


def choose(train, kind, min_trades):
    """Best setting on the training part, by its cautious estimate (mean minus one error)."""
    best = None
    for plan in EXITS:
        for values in product(*GRID.values()):
            rule = dict(zip(GRID, values))
            s = stats(trades(train, kind, plan, rule))
            if s and s["n"] >= min_trades and (best is None or s["mean"] - s["error"] > best[0]):
                best = (s["mean"] - s["error"], plan, rule, s)
    return best


def describe(rule, plan):
    parts = [plan]
    if rule["min_sl"]:
        parts.append(f"SL≥{rule['min_sl']}%")
    if rule["adx"]:
        parts.append(f"ADX≥{rule['adx']}")
    if rule["vol"]:
        parts.append(f"Vol≥{rule['vol']}")
    if rule["h4"]:
        parts.append("4H هم‌جهت")
    return "، ".join(parts)


def verdict(s):
    if not s or s["n"] < 30:
        return "⚪ نمونه کم"
    if s["low"] > 0:
        return "🟢 سودده در آزمون"
    if s["high"] < 0:
        return "🔴 ضررده"
    return "🟡 نامعلوم" if s["mean"] > 0 else "🟠 احتمالاً ضررده"


def row(name, s):
    if not s:
        return f"| {name} | 0 | - | - | - | - | - | - |"
    pf = "∞" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    return (f"| {name} | {s['n']} | {s['win']:.0%} | {s['gross']:+.3f} | {s['mean']:+.3f} | "
            f"{s['low']:+.2f} … {s['high']:+.2f} | {pf} | {s['drawdown']:.0f}R |")


HEAD = "| {} | معامله | برد | R پیش از هزینه | R خالص | بازهٔ ۹۵٪ | PF | بیشترین افت |\n|---|---|---|---|---|---|---|---|"


def report(signals, span, cost, info, min_trades):
    cut = span[0] + (span[1] - span[0]) * TRAIN
    # A training trade may last up to MAX_HOLD candles, so leave that gap before the test.
    train = [s for s in signals if s["t"] < cut - MAX_HOLD * BAR]
    test = [s for s in signals if s["t"] >= cut]
    day = lambda ms: dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d")
    lines = ["# نتیجهٔ بک‌تست", "",
             f"{info['coins']} کوین، Binance Futures 15m، از {day(span[0])} تا {day(span[1])}. "
             f"هزینهٔ هر معامله {cost * 100:.2f}٪ (رفت و برگشت).", "",
             "R یعنی مقدار ریسک یک معامله. ‎+0.10R‎ با ریسک ۱٪ یعنی حدود ۰٫۱٪ حساب در هر معامله.", "",
             "## ۱. ربات با تنظیمات فعلی (کل دوره، هدف 2R)", "", HEAD.format("استراتژی")]
    data = {"base": {}, "tuned": {}}
    for kind in STRATEGIES:
        s = stats(trades(signals, kind, BASE_EXIT, BASE))
        data["base"][kind] = s
        lines.append(row(kind, s))
    lines += ["", "## ۲. بهترین تنظیمات از ۷۰٪ اول، آزمایش روی ۳۰٪ آخر", "",
              f"آزمون از {day(cut)} شروع می‌شود. تنظیمات این بخش را ندیده‌اند.", "",
              "| استراتژی | تنظیمات انتخاب‌شده | R خالص در ۷۰٪ | R خالص در آزمون | معامله | بازهٔ ۹۵٪ | نتیجه |",
              "|---|---|---|---|---|---|---|"]
    for kind in STRATEGIES:
        best = choose(train, kind, min_trades)
        if not best:
            lines.append(f"| {kind} | کمتر از {min_trades} معامله | - | - | - | - | ⚪ نمونه کم |")
            continue
        _, plan, rule, s = best
        rows = trades(test, kind, plan, rule)
        t = stats(rows)
        data["tuned"][kind] = {"exit": plan, "rule": rule, "train": s, "test": t}
        tail = f"{t['mean']:+.3f} | {t['n']} | {t['low']:+.2f} … {t['high']:+.2f}" if t else "- | 0 | -"
        lines.append(f"| {kind} | {describe(rule, plan)} | {s['mean']:+.3f} | {tail} | {verdict(t)} |")
    lines += ["", "## ۳. خرید و فروش جدا (تنظیمات فعلی)", "", HEAD.format("استراتژی")]
    for kind in STRATEGIES:
        for side, label in ((1, "LONG"), (-1, "SHORT")):
            rows = [r for r in trades(signals, kind, BASE_EXIT, BASE) if r[4] == side]
            lines.append(row(f"{kind} {label}", stats(rows)))
    lines += ["", "## محدودیت‌ها", "",
              "- فیلترهای Order Book، هوش مصنوعی، Gemini، روند BTC و سقف روزانه حساب نشده‌اند؛ دادهٔ گذشتهٔ آن‌ها وجود ندارد یا جدا آزمایش نشده است.",
              "- Funding حساب نشده است. اگر یک کندل هم استاپ و هم هدف را لمس کند، استاپ حساب می‌شود.",
              "- کوین‌ها از لیست امروز انتخاب شده‌اند، پس نتیجه کمی خوش‌بینانه است.",
              f"- برای هر استراتژی {len(EXITS) * math.prod(map(len, GRID.values()))} ترکیب امتحان شده است. "
              "اگر آزمون را بارها با تغییر تنظیمات تکرار کنیم، دیگر آزمون بی‌طرف نیست.",
              "- سود گذشته تضمین سود آینده نیست."]
    if info["missing"]:
        lines.append("- دادهٔ ناقص: " + "، ".join(info["missing"]))
    return "\n".join(lines) + "\n", data


def frozen_report(signals, span, cost, info):
    kind, plan, rule = FROZEN
    day = lambda ms: dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d")
    rows = trades(signals, kind, plan, rule)
    s = stats(rows)
    lines = ["# آزمایش Trendline فیلترشده روی سال‌های دیگر", "",
             f"{info['coins']} کوین، از {day(span[0])} تا {day(span[1])}، هزینه {cost * 100:.2f}٪. "
             f"تنظیمات ثابت: {describe(rule, plan)}.", "", HEAD.format("بخش"), row("کل", s)]
    for y in sorted({day(r[0])[:4] for r in rows}):
        lines.append(row(y, stats([r for r in rows if day(r[0])[:4] == y])))
    for side, label in ((1, "LONG"), (-1, "SHORT")):
        lines.append(row(label, stats([r for r in rows if r[4] == side])))
    lines += ["", f"**نتیجه: {verdict(s)}**"]
    if info["missing"]:
        lines += ["", "دادهٔ ناقص: " + "، ".join(info["missing"])]
    return "\n".join(lines) + "\n", {"frozen": s}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coins", default=COINS)
    p.add_argument("--months", type=int, default=24)
    p.add_argument("--fee", type=float, default=0.05, help="percent per side")
    p.add_argument("--slippage", type=float, default=0.02, help="percent per side")
    p.add_argument("--min-trades", type=int, default=100)
    p.add_argument("--end", default="", help="last month, YYYY-MM (default: last complete month)")
    p.add_argument("--frozen", action="store_true", help="only test the FROZEN setting")
    p.add_argument("--data", default="backtest_data")
    p.add_argument("--out", default="backtest_results")
    a = p.parse_args()
    if not 3 <= a.months <= 48:
        p.error("--months must be between 3 and 48")
    coins = list(dict.fromkeys(c.strip().upper() for c in a.coins.split(",") if c.strip()))
    if not coins or not all(re.fullmatch(r"[A-Z0-9]{1,15}", c) for c in coins):
        p.error("--coins must be names such as BTC,ETH")
    Path(a.data).mkdir(parents=True, exist_ok=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    until = None
    if a.end:
        year, month = map(int, a.end.split("-"))
        until = dt.date(year + month // 12, month % 12 + 1, 1)
    cost, months = 2 * (a.fee + a.slippage) / 100, months_back(a.months, until)
    signals, spans, missing = [], [], []
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for coin, found, gone, n, span in pool.map(signals_for_coin, [(c, months, a.data, cost, a.frozen) for c in coins]):
            print(f"{coin}: {n} candles, {len(found)} signals", flush=True)
            signals += found
            if span:
                spans.append(span)
            if gone:
                missing.append(f"{coin} ({len(gone)} ماه)")
    if not spans:
        sys.exit("No data was downloaded.")
    signals.sort(key=lambda s: (s["t"], s["coin"]))
    span = min(s[0] for s in spans), max(s[1] for s in spans)
    info = {"coins": len(spans), "missing": missing}
    text, data = frozen_report(signals, span, cost, info) if a.frozen else report(
        signals, span, cost, info, a.min_trades)
    (Path(a.out) / "report.md").write_text(text, encoding="utf-8")
    (Path(a.out) / "results.json").write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
