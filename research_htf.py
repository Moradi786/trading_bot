"""Test of four simple 4h/daily ideas on Binance USDT futures. Standard library only.

The ideas and their few variants were written down before seeing any result.
A variant is chosen on data before 2024 and judged once on 2024 and later.
Costs: fees and slippage per trade, plus the real funding rate while a trade is open.
"""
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
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = "https://data.binance.vision/data/futures/um/monthly/"
COINS = "BTC,ETH,SOL,XRP,BNB,DOGE,ADA,AVAX,LINK,LTC,BCH,DOT,NEAR,UNI,AAVE,SUI,APT,ARB,OP,PEPE".split(",")
THOUSANDS = {"PEPE", "SHIB", "BONK", "FLOKI"}
BAR, DAY = 14_400_000, 86_400_000
COST = 0.0014                 # round trip: 0.05% fee and 0.02% slippage per side
DEFAULT_FUNDING = 0.0001      # per 8 hours, charged to both sides where data is missing
SPLIT = int(dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
VARIANTS = {
    "روند Donchian روزانه": [("donchian", 20, 10), ("donchian", 55, 20)],
    "شکست 4H با استاپ متحرک": [("breakout", n, k) for n in (60, 120) for k in (3, 5)],
    "مومنتوم روزانه": [("momentum", 28, 0), ("momentum", 90, 0)],
    "پولبک در روند روزانه": [("pullback", 100, 0), ("pullback", 200, 0)],
}
SIDES = {"هر دو جهت": (1, -1), "فقط LONG": (1,), "فقط SHORT": (-1,)}


def month_list(first, last):
    y, m = map(int, first.split("-"))
    out = []
    while f"{y}-{m:02d}" <= last:
        out.append(f"{y}-{m:02d}")
        y, m = y + m // 12, m % 12 + 1
    return out


def fetch(url, path):
    if path.exists():
        return path.read_bytes()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                blob = r.read()
            path.write_bytes(blob)
            return blob
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
        time.sleep(2 + attempt * 3)


def rows_of(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for r in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8")):
            if r and r[0].isdigit():
                t = int(r[0])
                yield (t // 1000 if t > 10 ** 14 else t), r


def load(coin, months, folder, pool):
    s = ("1000" if coin in THOUSANDS else "") + coin + "USDT"
    k = [pool.submit(fetch, f"{ROOT}klines/{s}/4h/{s}-4h-{m}.zip", folder / f"{s}-4h-{m}.zip") for m in months]
    f = [pool.submit(fetch, f"{ROOT}fundingRate/{s}/{s}-fundingRate-{m}.zip", folder / f"{s}-f-{m}.zip") for m in months]
    bars, rates, holes = {}, {}, 0
    for a, b in zip(k, f):
        a, b = a.result(), b.result()
        if not a:
            continue
        month = {t: (t, *map(float, r[1:5])) for t, r in rows_of(a)}
        bars.update(month)
        if b:
            rates.update((t, float(r[2])) for t, r in rows_of(b))
        elif month:
            holes += 1
            rates.update((t, None) for t in month if t % 28_800_000 == 0)
    return [bars[t] for t in sorted(bars)], sorted(rates.items()), holes


def ema(x, n):
    out, v, k = [], None, 2 / (n + 1)
    for i, c in enumerate(x):
        v = c if v is None else c * k + v * (1 - k)
        out.append(v if i >= n - 1 else None)
    return out


def sma(x, n):
    out, total = [], 0.0
    for i, c in enumerate(x):
        total += c - (x[i - n] if i >= n else 0)
        out.append(total / n if i >= n - 1 else None)
    return out


def atr(b, n):
    out, v = [], None
    for i, (_, _, h, l, _) in enumerate(b):
        tr = h - l if not i else max(h - l, abs(h - b[i - 1][4]), abs(l - b[i - 1][4]))
        v = tr if v is None else v + (tr - v) / n
        out.append(v if i >= n else None)
    return out


def rsi(x, n):
    out, up, down = [None], 0.0, 0.0
    for i in range(1, len(x)):
        d = x[i] - x[i - 1]
        up += (max(d, 0) - up) / n
        down += (max(-d, 0) - down) / n
        out.append(100 * up / (up + down) if i >= n * 5 and up + down else None)
    return out


def daily(bars):
    """Complete days: [(day, o, h, l, c)] and the index of the 4h bar that closes each day."""
    groups = {}
    for i, b in enumerate(bars):
        groups.setdefault(b[0] // DAY, []).append(i)
    days, last = [], []
    for d, idx in sorted(groups.items()):
        if len(idx) == 6:
            g = [bars[i] for i in idx]
            days.append((d * DAY, g[0][1], max(x[2] for x in g), min(x[3] for x in g), g[-1][4]))
            last.append(idx[-1])
    return days, last


def plan(bars, kind, a, b):
    """Signals known at the close of a 4h bar.

    entries {i: (side, stop distance)}, exits {(i, side)}, trailing distance per bar, longest hold.
    """
    entries, exits, trail, hold = {}, set(), None, 10 ** 9
    days, at = daily(bars)
    c = [d[4] for d in days]
    if kind == "breakout":
        close, width = [x[4] for x in bars], atr(bars, 14)
        slow, d = ema(c, 100), -1
        trail = [w and w * b for w in width]
        for i in range(a, len(bars)):
            while d + 1 < len(at) and at[d + 1] <= i:
                d += 1
            if d < 0 or slow[d] is None or not width[i]:
                continue
            if close[i] > max(x[2] for x in bars[i - a:i]) and c[d] > slow[d]:
                entries[i] = (1, trail[i])
            elif close[i] < min(x[3] for x in bars[i - a:i]) and c[d] < slow[d]:
                entries[i] = (-1, trail[i])
        return entries, exits, trail, hold
    width = atr(days, 20)
    if kind == "donchian":
        for i in range(a, len(days)):
            if not width[i]:
                continue
            if c[i] > max(x[2] for x in days[i - a:i]):
                entries[at[i]] = (1, 2 * width[i])
            elif c[i] < min(x[3] for x in days[i - a:i]):
                entries[at[i]] = (-1, 2 * width[i])
            if c[i] < min(x[3] for x in days[i - b:i]):
                exits.add((at[i], 1))
            if c[i] > max(x[2] for x in days[i - b:i]):
                exits.add((at[i], -1))
    elif kind == "momentum":
        for i in range(a + 1, len(days)):
            now, before = c[i] - c[i - a], c[i - 1] - c[i - 1 - a]
            if width[i] and now > 0 >= before:
                entries[at[i]] = (1, 3 * width[i])
            elif width[i] and now < 0 <= before:
                entries[at[i]] = (-1, 3 * width[i])
            exits.add((at[i], 1 if now < 0 else -1))
    elif kind == "pullback":
        slow, fast, r, hold = sma(c, a), sma(c, 5), rsi(c, 3), 60
        for i in range(a, len(days)):
            if width[i] and r[i] is not None:
                if c[i] > slow[i] and r[i] < 15:
                    entries[at[i]] = (1, 3 * width[i])
                elif c[i] < slow[i] and r[i] > 85:
                    entries[at[i]] = (-1, 3 * width[i])
            exits.add((at[i], 1 if c[i] > fast[i] else -1))
    return entries, exits, trail, hold


def run(bars, rates, variant, sides, cost=COST):
    """One position at a time. Returns [(entry time, net R, gross R, side)]."""
    entries, exits, trail, hold = plan(bars, *variant)
    times, total = [t for t, _ in rates], [0.0]
    for _, v in rates:
        total.append(total[-1] + (v or 0.0))
    unknown = [0]
    for _, v in rates:
        unknown.append(unknown[-1] + (v is None))
    out, i, n = [], 0, len(bars)
    while i < n - 1:
        signal = entries.get(i)
        if not signal or signal[0] not in sides or bars[i + 1][0] != bars[i][0] + BAR:
            i += 1
            continue
        side, risk = signal
        start, entry = i + 1, bars[i + 1][1]
        stop, best, price, j = entry - side * risk, entry, None, start
        while j < n:
            _, o, h, l, c = bars[j]
            if side * (o - stop) <= 0:
                price = o                      # gapped through the stop
            elif side * ((l if side > 0 else h) - stop) <= 0:
                price = stop
            if price is not None:
                break
            if j + 1 < n and ((j, side) in exits or j - start + 1 >= hold):
                j += 1
                price = bars[j][1]
                break
            best = max(best, h) if side > 0 else min(best, l)
            if trail and trail[j]:
                stop = side * max(side * stop, side * (best - side * trail[j]))
            j += 1
        if price is None:
            break                              # still open at the end of the data
        lo, hi = bisect_left(times, bars[start][0] + 1), bisect_left(times, bars[j][0] + 1)
        funding = side * (total[hi] - total[lo]) + (unknown[hi] - unknown[lo]) * DEFAULT_FUNDING
        gross = side * (price - entry) / risk
        out.append((bars[start][0], gross - (cost + funding) * entry / risk, gross, side))
        i = j
    return out


def stats(rows):
    """Trades of one month move together, so the error is calculated per month."""
    n = len(rows)
    if not n:
        return None
    mean, groups = sum(r[1] for r in rows) / n, {}
    for r in rows:
        key = dt.datetime.fromtimestamp(r[0] / 1000, dt.timezone.utc).strftime("%Y-%m")
        groups[key] = groups.get(key, 0) + r[1] - mean
    error = math.sqrt(sum(v * v for v in groups.values())) / n if len(groups) > 2 else float("inf")
    win, loss = sum(max(r[1], 0) for r in rows), sum(max(-r[1], 0) for r in rows)
    total = peak = drop = 0.0
    for r in sorted(rows):
        total += r[1]
        peak = max(peak, total)
        drop = max(drop, peak - total)
    return {"n": n, "win": sum(r[1] > 0 for r in rows) / n, "gross": sum(r[2] for r in rows) / n, "mean": mean,
            "error": error, "low": mean - 1.96 * error, "high": mean + 1.96 * error,
            "pf": win / loss if loss else float("inf"), "total": total, "drawdown": drop}


def verdict(s):
    if not s or s["n"] < 50:
        return "⚪ نمونه کم"
    if s["low"] > 0:
        return "🟢 قبول"
    if s["high"] < 0:
        return "🔴 ضررده"
    return "🟡 مثبت ولی نامطمئن" if s["mean"] > 0 else "🟠 رد"


HEAD = ("| {} | معامله | برد | R خالص | بازهٔ ۹۵٪ | PF | مجموع | بیشترین افت |\n"
        "|---|---|---|---|---|---|---|---|")


def line(name, s):
    if not s:
        return f"| {name} | 0 | - | - | - | - | - | - |"
    return (f"| {name} | {s['n']} | {s['win']:.0%} | {s['mean']:+.3f} | {s['low']:+.2f} … {s['high']:+.2f} | "
            f"{s['pf']:.2f} | {s['total']:+.0f}R | {s['drawdown']:.0f}R |")


def main():
    folder, out = Path("backtest_data_htf"), Path("backtest_results")
    folder.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    coins = [c for c in os.getenv("COINS", "").upper().split(",") if re.fullmatch(r"[A-Z0-9]{1,15}", c)] or COINS
    last = (dt.date.today().replace(day=1) - dt.timedelta(days=1)).strftime("%Y-%m")
    months = month_list(os.getenv("FIRST_MONTH", "2020-01"), last)
    data, holes = {}, 0
    with ThreadPoolExecutor(16) as pool:
        for coin in coins:
            bars, rates, missing = load(coin, months, folder, pool)
            holes += missing
            print(f"{coin}: {len(bars)} candles, {len(rates)} funding rates", flush=True)
            if len(bars) > 1500:
                data[coin] = bars, rates
    if not data:
        sys.exit("No data was downloaded.")
    lines = ["# ایده‌های ۴ ساعته و روزانه", "",
             f"{len(data)} کوین، {months[0]} تا {last}. هزینه {COST * 100:.2f}٪ برای هر معامله + Funding واقعی.",
             "نوع هر ایده از دادهٔ پیش از ۲۰۲۴ انتخاب و روی ۲۰۲۴ به بعد آزمایش شده است.", "",
             "| ایده | نوع انتخاب‌شده | R پیش از ۲۰۲۴ | R در آزمون | معامله | بازهٔ ۹۵٪ | نتیجه |",
             "|---|---|---|---|---|---|---|"]
    detail, saved = [], {}
    for idea, variants in VARIANTS.items():
        best, everything = None, []
        for v in variants:
            for label, sides in SIDES.items():
                rows = [r for bars, rates in data.values() for r in run(bars, rates, v, sides)]
                old, new = stats([r for r in rows if r[0] < SPLIT]), stats([r for r in rows if r[0] >= SPLIT])
                everything.append({"variant": v, "sides": label, "before": old, "test": new})
                if old and old["n"] >= 50 and (best is None or old["mean"] - old["error"] > best[0]):
                    best = old["mean"] - old["error"], v, label, old, new, rows
        saved[idea] = everything
        if not best:
            lines.append(f"| {idea} | - | - | - | - | - | ⚪ نمونه کم |")
            continue
        _, v, label, old, new, rows = best
        name = f"{v[1]}/{v[2]} {label}" if v[2] else f"{v[1]} {label}"
        tail = f"{new['mean']:+.3f} | {new['n']} | {new['low']:+.2f} … {new['high']:+.2f}" if new else "- | 0 | -"
        lines.append(f"| {idea} | {name} | {old['mean']:+.3f} | {tail} | {verdict(new)} |")
        year = lambda r: dt.datetime.fromtimestamp(r[0] / 1000, dt.timezone.utc).year
        detail += ["", f"## {idea} ({name})", "", HEAD.format("سال")]
        detail += [line(str(y), stats([r for r in rows if year(r) == y])) for y in sorted({year(r) for r in rows})]
    lines += detail + ["", "## محدودیت‌ها", "",
                       "- کوین‌ها از لیست امروز انتخاب شده‌اند؛ کوین‌های مرده در آزمایش نیستند، پس LONGها خوش‌بینانه‌اند.",
                       "- R هر معامله جدا حساب شده؛ معاملات هم‌زمان با هم می‌بازند و افت واقعی می‌تواند بزرگ‌تر باشد.",
                       "- ۳۰ حالت امتحان شده است. سود گذشته تضمین سود آینده نیست."]
    if holes:
        lines.append(f"- Funding برای {holes} ماه پیدا نشد و ۰٫۰۱٪ در هر ۸ ساعت حساب شد.")
    text = "\n".join(lines) + "\n"
    (out / "report_htf.md").write_text(text, encoding="utf-8")
    (out / "results_htf.json").write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
    print(text)
    print("ALL_VARIANTS")
    for idea, rows in saved.items():
        for r in rows:
            f = lambda s: f"{s['mean']:+.3f} n={s['n']} [{s['low']:+.2f},{s['high']:+.2f}]" if s else "-"
            print(r["variant"], r["sides"], "| before", f(r["before"]), "| test", f(r["test"]))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
