"""Futures market data from Coinalyze: /coin chart and a market check for signals.

Needs COINALYZE_API_KEY in the environment. The market check is informational:
it never rejects a signal, and its score is stored so results can be compared.
"""
import asyncio
import io
import json
import logging
import os
import time

LOGGER = logging.getLogger("SignalBot")
BASE = "https://api.coinalyze.net/v1/"
PREFERRED = ("binance", "bybit", "okx")
CALLS_PER_MINUTE = 36  # the documented limit is 40, and every symbol counts as one call
HOURS = 24
CHECK_HOURS = 4
CACHE_SECONDS = 300
MIN_OI_CHANGE = 0.3        # percent
MIN_BUY_SHARE_EDGE = 0.5   # percentage points away from 50
CROWDED_FUNDING = 0.03     # percent per funding period
CROWDED_LONG, CROWDED_SHORT = 2.5, 0.5  # long/short account ratio


class MarketDataError(Exception):
    """Message is safe to show to the user."""


_calls = []
_blocked_until = 0.0
_markets = {"at": None, "rows": []}
_cache = {}
_lock = asyncio.Lock()


def api_key():
    return os.getenv("COINALYZE_API_KEY", "").strip().strip("\"'")


async def _spend(cost, wait):
    while True:
        now = time.monotonic()
        _calls[:] = [t for t in _calls if now - t < 60]
        if now >= _blocked_until and len(_calls) + cost <= CALLS_PER_MINUTE:
            _calls.extend([now] * cost)
            return
        if not wait:
            raise MarketDataError("سهمیهٔ این دقیقهٔ Coinalyze تمام شده است.")
        await asyncio.sleep(2)


async def _get(session, path, cost=1, wait=False, **params):
    global _blocked_until
    if cost:
        await _spend(cost, wait)
    async with session.get(BASE + path, params=params, headers={"api_key": api_key()}) as r:
        if r.status == 200:
            return await r.json()
        if r.status == 429:
            try:
                delay = float(r.headers.get("Retry-After", 60))
            except ValueError:
                delay = 60
            _blocked_until = time.monotonic() + delay + 1
            raise MarketDataError("Coinalyze موقتاً محدود کرده است. یک دقیقه بعد امتحان کنید.")
        if r.status == 401:
            raise MarketDataError("کلید COINALYZE_API_KEY درست نیست.")
        raise MarketDataError(f"Coinalyze خطای HTTP {r.status} داد.")


def base_coin(symbol):
    s = symbol.upper().replace("-", "").replace("_", "").replace("/", "")
    if s.endswith("USDT") and len(s) > 4:
        s = s[:-4]
    return s[4:] if s.startswith("1000") and len(s) > 4 else s


def pick_markets(rows, names, coin):
    """Up to three USDT perpetuals of the coin, one per preferred exchange."""
    found = {}
    for m in rows:
        if not m.get("is_perpetual") or m.get("quote_asset") != "USDT":
            continue
        if base_coin(str(m.get("base_asset", ""))) != coin:
            continue
        name = names.get(m.get("exchange"), "").lower()
        for want in PREFERRED:
            if name.startswith(want):
                found.setdefault(want, m)
    return [found[w] for w in PREFERRED if w in found]


async def _find_markets(session, coin, wait):
    if _markets["at"] is None or time.monotonic() - _markets["at"] > 86400:
        exchanges = await _get(session, "exchanges", wait=wait)
        rows = await _get(session, "future-markets", wait=wait)
        names = {e["code"]: e["name"] for e in exchanges}
        _markets.update(at=time.monotonic(), rows=rows, names=names)
    return pick_markets(_markets["rows"], _markets["names"], coin)


def _by_time(result, field):
    """[{symbol, history}] -> list of {t: value}, one per symbol that has data."""
    return [{h["t"]: float(h[field]) for h in item["history"]} for item in result or [] if item.get("history")]


def combine(ohlcv, oi, liq, funding, ratio, first, start):
    """Merge exchanges into hourly rows. Funding, ratio and price come from the first market."""
    def pick(result, field):
        item = [i for i in result or [] if i.get("symbol") == first]
        return (_by_time(item, field) or [{}])[0]

    price = pick(ohlcv, "c") or (_by_time(ohlcv, "c") or [{}])[0]
    opened = pick(ohlcv, "o") or (_by_time(ohlcv, "o") or [{}])[0]
    times = sorted(t for t in price if t >= start)
    if len(times) < CHECK_HOURS + 1:
        raise MarketDataError("برای این کوین دادهٔ کافی نیست.")
    series = _by_time(oi, "c")
    # an hour missing on one exchange would look like a fall in open interest
    oi_total = {t: sum(s[t] for s in series) for t in times if series and all(t in s for s in series)}

    def total(result, field, t):
        return sum(s.get(t, 0) for s in _by_time(result, field))

    # Buy share per exchange first: volume units can differ between exchanges.
    shares = []
    for item in ohlcv or []:
        rows = [h for h in item.get("history", []) if h["t"] in times[-CHECK_HOURS:]]
        volume, buys = sum(h["v"] for h in rows), sum(h.get("bv") or 0 for h in rows)
        if volume > 0 and buys > 0:
            shares.append(buys / volume * 100)
    return {
        "times": times, "price": [price[t] for t in times], "open": opened.get(times[0], price[times[0]]),
        "oi": oi_total, "funding": {t: v for t, v in pick(funding, "c").items() if t in price and t >= start},
        "ratio": {t: v for t, v in pick(ratio, "r").items() if t in price and t >= start},
        "liq_long": [total(liq, "l", t) for t in times], "liq_short": [total(liq, "s", t) for t in times],
        "has_liq": bool(_by_time(liq, "l")), "buy_share": sum(shares) / len(shares) if shares else None,
    }


async def _load(coin, wait):
    import aiohttp
    now = int(time.time())
    start = now - now % 3600 - (HOURS - 1) * 3600
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        markets = await _find_markets(session, coin, wait)
        if not markets:
            raise MarketDataError(f"{coin} در Futures این صرافی‌ها پیدا نشد.")
        symbols = [m["symbol"] for m in markets]
        first = symbols[0]
        window = {"interval": "1hour", "from": start, "to": now}

        async def history(path, names, **extra):
            return await _get(session, path, 0, symbols=",".join(names), **window, **extra)

        # Reserve everything at once, so a report is never built from half the data.
        await _spend(3 * len(symbols) + 2, wait)
        candles = await history("ohlcv-history", symbols)

        async def optional(path, names, **extra):
            try:
                return await history(path, names, **extra)
            except MarketDataError as e:
                LOGGER.warning("Coinalyze %s unavailable: %s", path, e)
                return []

        oi, liq, funding, ratio = await asyncio.gather(
            optional("open-interest-history", symbols, convert_to_usd="true"),
            optional("liquidation-history", symbols, convert_to_usd="true"),
            optional("funding-rate-history", [first]),
            optional("long-short-ratio-history", [first]))
    data = combine(candles, oi, liq, funding, ratio, first, start)
    data["exchanges"] = [_markets["names"][m["exchange"]] for m in markets]
    return data


async def get_data(symbol, wait=False, load=_load):
    if not api_key():
        raise MarketDataError("COINALYZE_API_KEY در هاست تنظیم نشده است.")
    coin = base_coin(symbol)
    async with _lock:
        hit = _cache.get(coin)
        if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
            return hit[1]
        try:
            data = await load(coin, wait)
        except MarketDataError:
            raise
        except Exception as e:
            LOGGER.warning("Coinalyze %s: %s", coin, type(e).__name__)
            raise MarketDataError("دادهٔ Coinalyze دریافت نشد.") from None
        _cache[coin] = (time.monotonic(), data)
        return data


def pct(new, old):
    return (new / old - 1) * 100 if old else 0.0


def last(d):
    return d[max(d)] if d else None


def recent(data):
    """Changes over the last CHECK_HOURS hours; None where data is missing."""
    price = pct(data["price"][-1], data["price"][-1 - CHECK_HOURS])
    oi = data["oi"]
    then, now = data["times"][-1 - CHECK_HOURS], data["times"][-1]
    # The newest hour may not be published yet, so accept the one before it.
    end = now if now in oi else data["times"][-2]
    return {"price": price, "oi": pct(oi[end], oi[then]) if then in oi and end in oi else None,
            "buy": data["buy_share"], "funding": last(data["funding"]), "ratio": last(data["ratio"])}


def check(data, direction):
    """List of (passed, text). Checks without data are left out."""
    r, long = recent(data), direction == "LONG"
    side = 1 if long else -1
    out = []
    if r["oi"] is not None:
        ok = r["price"] * side > 0 and r["oi"] >= MIN_OI_CHANGE
        out.append((ok, f"Open Interest {r['oi']:+.1f}% | قیمت {r['price']:+.1f}%"))
    if r["buy"] is not None:
        out.append(((r["buy"] - 50) * side >= MIN_BUY_SHARE_EDGE, f"خرید تهاجمی {r['buy']:.1f}%"))
    if r["funding"] is not None:
        out.append((r["funding"] * side < CROWDED_FUNDING, f"Funding {r['funding']:+.4f}%"))
    if r["ratio"] is not None:
        ok = r["ratio"] < CROWDED_LONG if long else r["ratio"] > CROWDED_SHORT
        out.append((ok, f"Long/Short {r['ratio']:.2f}"))
    return out


async def confirm(symbol, direction):
    """Never raises and never blocks a signal for long. Returns None without data."""
    if not api_key():
        return None
    try:
        data = await asyncio.wait_for(get_data(symbol), timeout=12)
        checks = check(data, direction)
        if not checks:
            return None
        values = {k: v if v is None else round(v, 5) for k, v in recent(data).items()}
        return {"score": sum(ok for ok, _ in checks), "max": len(checks), "checks": checks,
                "data": json.dumps(values)}
    except MarketDataError as e:
        LOGGER.info("Market check skipped for %s: %s", symbol, e)
    except Exception as e:
        LOGGER.warning("Market check failed for %s: %s", symbol, type(e).__name__)
    return None


def signal_text(result):
    if not result:
        return ""
    lines = [f"\n🧭 *تأیید بازار |* `{result['score']}/{result['max']}` (4h)"]
    lines += [f"{'✅' if ok else '⚠️'} {text}" for ok, text in result["checks"]]
    return "\n".join(lines)


def results_text(rows):
    """rows: (market_score, market_max, wins, judged, total)"""
    if not rows:
        return "🧭 هنوز هیچ سیگنالی با تأیید بازار ثبت نشده است."
    lines = ["🧭 *تأیید بازار و نتیجهٔ سیگنال‌ها*", ""]
    judged_all = 0
    for score, top, wins, judged, total in rows:
        judged_all += judged
        rate = f"{wins / judged:.0%} برد" if judged else "بدون نتیجه"
        lines.append(f"`{score}/{top}`  {rate} ({judged} نتیجه از {total} سیگنال)")
    lines.append("")
    if judged_all < 100 or min(r[3] for r in rows) < 30:
        lines.append("⚠️ نمونه هنوز کم است؛ از روی این اعداد فیلتر نسازید.")
    lines.append("برد یعنی رسیدن به TP1 پیش از استاپ، یا بازخورد دستی شما.")
    return "\n".join(lines)


def usd(v, sign=False):
    mark = ("+" if v > 0 else "-" if v < 0 else "") if sign else ("-" if v < 0 else "")
    v = abs(v)
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= size:
            return f"{mark}${v / size:.1f}{unit}"
    return f"{mark}${v:.0f}"


def price_text(v):
    return f"${v:,.0f}" if v >= 1000 else f"${v:,.2f}" if v >= 1 else f"${v:.4g}"


def reading(data):
    """Plain English description of the last 24 hours."""
    out = []
    p, oi = pct(data["price"][-1], data["open"]), sorted(data["oi"])
    if len(oi) > 1:
        change = pct(data["oi"][oi[-1]], data["oi"][oi[0]])
        if abs(change) >= 1 and abs(p) >= .5:
            out.append(f"Price {'rose' if p > 0 else 'fell'} while open interest "
                       + ("rose: new positions were opened." if change > 0 else "fell: positions were closed."))
        else:
            out.append("No large move in price together with open interest.")
    longs, shorts = sum(data["liq_long"]), sum(data["liq_short"])
    if longs + shorts > 0:
        share = max(longs, shorts) / (longs + shorts)
        side = "longs" if longs > shorts else "shorts"
        out.append(f"{share:.0%} of liquidations were {side}." if share >= .6 else "Liquidations were balanced.")
    return out


def chart(coin, data, stamp=None):
    """PNG bytes. English labels only: matplotlib does not shape Persian text."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    bg, grid, ink, mute = "#101c25", "#223541", "#e8f0f4", "#93a7b4"
    up, down, blue = "#3fd0bd", "#ff7894", "#7db4ff"
    times, n = data["times"], len(data["times"])
    x = {t: i for i, t in enumerate(times)}
    fig = Figure(figsize=(7.2, 12.2), dpi=150, facecolor=bg)
    FigureCanvasAgg(fig)

    def text(px, py, s, color=ink, size=10.5, bold=False, right=False):
        fig.text(px, py, s, color=color, fontsize=size, va="center",
                 weight="bold" if bold else "normal", ha="right" if right else "left")

    text(.05, .966, f"{coin}, last 24h", size=20, bold=True)
    text(.95, .966, stamp or time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), mute, 10, right=True)
    p, oi_t = pct(data["price"][-1], data["open"]), sorted(data["oi"])
    fund, ratio = last(data["funding"]), last(data["ratio"])
    oi_change = pct(data["oi"][oi_t[-1]], data["oi"][oi_t[0]]) if oi_t else 0
    tone = lambda v: up if v >= 0 else down
    tiles = [
        (.05, "Price", price_text(data["price"][-1]), f"{p:+.1f}%", tone(p)),
        (.30, "Open interest", usd(data["oi"][oi_t[-1]]) if oi_t else "no data", f"{oi_change:+.1f}%" if oi_t else "", tone(oi_change)),
        (.55, "Funding", f"{fund:+.4f}%" if fund is not None else "no data",
         "" if not fund else "longs pay" if fund > 0 else "shorts pay", mute),
        (.80, "Long / short", f"{ratio:.2f}" if ratio is not None else "no data",
         f"{ratio / (1 + ratio):.0%} long" if ratio is not None else "", mute)]
    for px, label, value, note, color in tiles:
        text(px, .932, label, mute)
        text(px, .909, value, size=16 if value != "no data" else 12, bold=value != "no data")
        text(px, .887, note, color)

    def panel(y, title, note, has_data):
        text(.05, y + .142, title, size=13, bold=True)
        text(.95, y + .142, note, mute, 10, right=True)
        ax = fig.add_axes([.05, y, .82, .122], facecolor=bg)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.yaxis.tick_right()
        ax.tick_params(colors=mute, labelsize=9, length=0)
        ax.set_xlim(-.6, n - .4)
        if not has_data:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(.5, .5, "no data", color=mute, transform=ax.transAxes, ha="center")
            return None
        ax.grid(axis="y", color=grid, lw=.8)
        ax.set_axisbelow(True)
        ticks = [i for i in range(n - 1, -1, -6)]
        ax.set_xticks(ticks, ["now" if i == n - 1 else f"-{n - 1 - i}h" for i in ticks])
        ax.locator_params(axis="y", nbins=4)
        return ax

    ax = panel(.705, "Price", "USDT", True)
    ax.plot(range(n), data["price"], color=ink, lw=2)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}" if v >= 1000 else f"{v:.4g}")
    ax = panel(.53, "Open interest", "USD", bool(oi_t))
    if ax:
        ax.plot([x[t] for t in oi_t], [data["oi"][t] for t in oi_t], color=blue, lw=2)
        spread = max(data["oi"].values()) - min(data["oi"].values())
        top = max(data["oi"].values())
        size, unit = (1e9, "B") if top >= 1e9 else (1e6, "M") if top >= 1e6 else (1e3, "K")
        digits = 2 if spread / size < 1 else 1
        ax.yaxis.set_major_formatter(lambda v, _: f"{v / size:.{digits}f}{unit}")
    longs, shorts = sum(data["liq_long"]), sum(data["liq_short"])
    ax = panel(.355, "Liquidations", "USD per hour", data["has_liq"])
    if ax:
        ax.bar(range(n), data["liq_short"], color=up, width=.7)
        ax.bar(range(n), [-v for v in data["liq_long"]], color=down, width=.7)
        ax.axhline(0, color=mute, lw=.8)
        ax.yaxis.set_major_formatter(lambda v, _: usd(abs(v)).replace("$", ""))
        text(.24, .497, f"longs {usd(longs)}", down)
        text(.42, .497, f"shorts {usd(shorts)}", up)
    fund_t = sorted(data["funding"])
    ax = panel(.18, "Funding rate", "%", bool(fund_t))
    if ax:
        values = [data["funding"][t] for t in fund_t]
        ax.bar([x[t] for t in fund_t], values, color=[tone(v) for v in values], width=.7)
        ax.axhline(0, color=mute, lw=.8)
    text(.05, .125, "What it shows", size=13, bold=True)
    for i, line in enumerate(reading(data)):
        text(.05, .098 - i * .021, line, mute)
    text(.05, .03, f"{', '.join(data.get('exchanges', []))} via Coinalyze. Not financial advice.", mute, 9)
    out = io.BytesIO()
    fig.savefig(out, format="png", facecolor=bg)
    return out.getvalue()


async def send_coin(tg, symbol, chat_id):
    coin = base_coin(symbol)
    try:
        data = await get_data(coin, wait=True)
        png = await asyncio.to_thread(chart, coin, data)
        async with tg.send_lock:
            await asyncio.sleep(max(0, tg.next_send - time.monotonic()))
            tg.next_send = time.monotonic() + 3.2
            await tg.bot.send_photo(chat_id=chat_id, photo=png)
    except MarketDataError as e:
        # The variable name contains underscores, which Markdown would treat as italics.
        await tg.send("⚠️ " + str(e).replace("_", "\\_"), chat_id=chat_id)
    except Exception as e:
        LOGGER.warning("Coin chart failed: %s", type(e).__name__)
        await tg.send("⚠️ ساخت عکس ناکام شد. دوباره امتحان کنید.", chat_id=chat_id)
