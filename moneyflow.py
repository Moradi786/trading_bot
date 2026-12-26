"""Money flow for the /flow command: Binance spot + USDT futures, public data, no API key.

Net flow of a coin = taker buy volume - taker sell volume, in USDT.
It is an estimate from executed trades, not a transfer between coins.
"""
import asyncio
import io
import logging
import time

LOGGER = logging.getLogger("SignalBot")
SPOT_URL = "https://data-api.binance.vision/api/v3/klines?symbol={}USDT&interval={}&limit={}"
FUTURES_URL = "https://fapi.binance.com/fapi/v1/klines?symbol={}USDT&interval={}&limit={}"
CATEGORIES = {
    "Bitcoin & PoW": ["BTC", "LTC", "BCH", "ETC", "ZEC"],
    "Layer 1": ["ETH", "SOL", "XRP", "ADA", "AVAX", "SUI", "TRX", "DOT", "NEAR", "APT", "TON", "HBAR"],
    "Layer 2": ["ARB", "OP", "POL", "STRK", "ZK"],
    "DeFi": ["UNI", "AAVE", "LINK", "CRV", "LDO", "PENDLE", "ENA", "JUP"],
    "AI": ["TAO", "FET", "RENDER", "WLD", "VIRTUAL"],
    "Meme": ["DOGE", "SHIB", "PEPE", "BONK", "WIF", "FLOKI", "TRUMP"],
    "Exchange": ["BNB", "CAKE", "DYDX"],
    "RWA & Gold": ["ONDO", "PAXG", "INJ"],
}
COINS = [c for coins in CATEGORIES.values() for c in coins]
# Binance lists these futures in units of 1000 coins
FUTURES_NAMES = {c: "1000" + c for c in ("SHIB", "PEPE", "BONK", "FLOKI")}
# window -> (candle interval, number of candles); the last candle is still open
WINDOWS = {"5m": ("1m", 5), "15m": ("1m", 15), "1h": ("5m", 12), "4h": ("15m", 16), "1d": ("1h", 24)}
CACHE_SECONDS = 60
_cache = {}
_lock = asyncio.Lock()


def net_flow(klines):
    """Candle fields: 7 = quote volume, 10 = taker buy quote volume."""
    total = sum(float(k[7]) for k in klines)
    buy = sum(float(k[10]) for k in klines)
    return 2 * buy - total


def price_change(klines):
    return (float(klines[-1][4]) / float(klines[0][1]) - 1) * 100


async def _fetch_market(session, url, names, window, on_refused=None):
    """Return {coin: (net flow, price change %)} and stop as soon as Binance refuses."""
    interval, limit = WINDOWS[window]
    gate = asyncio.Semaphore(5)
    result = {}
    refused = False

    async def one(coin):
        nonlocal refused
        async with gate:
            if refused:
                return
            try:
                async with session.get(url.format(names.get(coin, coin), interval, limit)) as r:
                    if r.status in (403, 418, 429, 451):
                        first, refused = not refused, True
                        LOGGER.warning("Money flow: %s HTTP %s", url.split("/")[2], r.status)
                        if first and on_refused and r.status in (418, 429):
                            await on_refused(r)
                    elif r.status == 200:
                        rows = await r.json()
                        if rows:
                            result[coin] = (net_flow(rows), price_change(rows))
            except Exception as e:  # one bad coin must not lose the report
                LOGGER.debug("Money flow %s: %s", coin, type(e).__name__)

    await asyncio.gather(*(one(c) for c in COINS))
    return result


async def _fetch_all(window, limiter=None, pause=None):
    import aiohttp

    async def futures(session):
        # respect a Binance ban already known to the signal scanner
        if limiter and time.monotonic() < limiter.paused_until:
            return {}
        refused = (lambda r: pause(limiter, r)) if limiter and pause else None
        return await _fetch_market(session, FUTURES_URL, FUTURES_NAMES, window, refused)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        spot, fut = await asyncio.gather(_fetch_market(session, SPOT_URL, {}, window), futures(session))
    return {"spot": spot, "futures": fut}


async def get_data(window, fetch=_fetch_all, **kw):
    async with _lock:
        hit = _cache.get(window)
        if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
            return hit[1]
        data = await fetch(window, **kw)
        if data["spot"] or data["futures"]:
            _cache[window] = (time.monotonic(), data)
        return data


def summarize(data):
    """Totals, categories and top movers used by both the chart and the text."""
    spot, fut = data["spot"], data["futures"]
    net = {c: spot.get(c, (0, 0))[0] + fut.get(c, (0, 0))[0] for c in COINS if c in spot or c in fut}
    change = {c: (spot.get(c) or fut[c])[1] for c in net}
    groups = []
    for name, coins in CATEGORIES.items():
        have = sorted((c for c in coins if c in net), key=lambda c: -abs(net[c]))
        if have:
            groups.append({"name": name, "net": sum(net[c] for c in have), "coins": have,
                           "spot": sum(spot[c][0] for c in have if c in spot),
                           "futures": sum(fut[c][0] for c in have if c in fut)})
    groups.sort(key=lambda g: -g["net"])
    ranked = sorted(net, key=lambda c: -net[c])
    return {"net": net, "change": change, "groups": groups,
            "bought": [c for c in ranked if net[c] > 0], "sold": [c for c in ranked[::-1] if net[c] < 0],
            "spot": sum(v[0] for v in spot.values()), "futures": sum(v[0] for v in fut.values()),
            "missing": [n for n, d in (("Spot", spot), ("Futures", fut)) if not d]}


def money(v):
    sign = "+" if v > 0 else "-" if v < 0 else ""
    v = abs(v)
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= size:
            return f"{sign}{v / size:.1f}{unit}"
    return f"{sign}{v:.0f}"


def report(window, data):
    s = summarize(data)
    if not s["net"]:
        return "⚠️ داده از Binance دریافت نشد. کمی بعد دوباره امتحان کنید."
    net = s["net"]
    lines = [f"💸 *Money Flow | جریان پول* `{window}`", "",
             f"🟢 *IN:* `{money(sum(net[c] for c in s['bought']))}` ({len(s['bought'])} coins)",
             f"🔴 *OUT:* `{money(sum(net[c] for c in s['sold']))}` ({len(s['sold'])} coins)",
             f"⚖️ *NET:* `{money(sum(net.values()))}`",
             f"Spot `{money(s['spot'])}`  Futures `{money(s['futures'])}`", ""]
    for g in s["groups"]:
        lines.append(f"{'🟢' if g['net'] >= 0 else '🔴'} *{g['name']}* `{money(g['net'])}`")
        lines.append("`" + "  ".join(f"{c} {money(net[c])}" for c in g["coins"][:4]) + "`")
    if s["missing"]:
        lines += ["", f"⚠️ No data: {', '.join(s['missing'])}"]
    lines += ["", "خرید تهاجمی منهای فروش تهاجمی در Binance (USDT). تخمین است."]
    return "\n".join(lines)


def chart(window, data, stamp=None):
    """PNG bytes. English labels only: matplotlib does not shape Persian text."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    bg, track, ink, mute, up, down = "#101c25", "#223541", "#e8f0f4", "#93a7b4", "#3fd0bd", "#ff7894"
    s = summarize(data)
    net, change, groups = s["net"], s["change"], s["groups"]

    def tone(v):
        return up if v >= 0 else down

    movers = max(1, min(5, max(len(s["bought"]), len(s["sold"]))))
    list_top = 3.0 + len(groups) * 1.0
    height = list_top + .5 + movers * .36 + .55
    fig = Figure(figsize=(7.2, height), dpi=150, facecolor=bg)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def text(x, y, value, color=ink, size=10, bold=False, right=False):
        ax.text(x, y, value, color=color, fontsize=size, va="center",
                weight="bold" if bold else "normal", ha="right" if right else "left")

    text(5, .5, f"Money flow, {window}", size=20, bold=True)
    text(95, .5, stamp or time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), mute, right=True)
    total_in, total_out = (sum(net[c] for c in s[k]) for k in ("bought", "sold"))
    total = sum(net.values())
    for x, label, value, color in ((5, f"In ({len(s['bought'])} coins)", total_in, up),
                                   (38, f"Out ({len(s['sold'])} coins)", total_out, down),
                                   (71, "Net", total, tone(total))):
        text(x, 1.05, label, mute, 11)
        text(x, 1.45, money(value), color, 19, True)
    for x, label in ((5, "Spot"), (38, "Futures")):
        gone = label in s["missing"]
        value = s[label.lower()]
        text(x, 2.05, f"{label}  {'no data' if gone else money(value)}", mute if gone else tone(value), 12)

    top = max(abs(g["net"]) for g in groups) or 1
    for i, g in enumerate(groups):
        y = 2.7 + i * 1.0
        text(5, y, g["name"], size=13, bold=True)
        text(95, y, money(g["net"]), tone(g["net"]), 13, True, True)
        if not s["missing"]:
            text(78, y, f"spot {money(g['spot'])}   futures {money(g['futures'])}", mute, 9.5, right=True)
        ax.barh(y + .28, 90, left=5, height=.12, color=track)
        ax.barh(y + .28, max(.6, 90 * abs(g["net"]) / top), left=5, height=.12, color=tone(g["net"]))
        text(5, y + .53, "    ".join(f"{c} {money(net[c])}" for c in g["coins"][:5]), mute)

    for x, title, coins in ((5, "Most bought", s["bought"]), (53, "Most sold", s["sold"])):
        text(x, list_top, title, size=13, bold=True)
        text(x + 42, list_top, "price", mute, 9.5, right=True)
        for i, c in enumerate(coins[:5]):
            y = list_top + .42 + i * .36
            text(x, y, c, size=11)
            text(x + 28, y, money(net[c]), tone(net[c]), 11, right=True)
            text(x + 42, y, f"{change[c]:+.1f}%", tone(change[c]), 11, right=True)
    text(5, height - .2, "Taker buys minus taker sells on Binance, in USDT. Estimate only.", mute, 9)
    out = io.BytesIO()
    fig.savefig(out, format="png", facecolor=bg)
    return out.getvalue()


async def send_flow(tg, window, chat_id, limiter=None, pause=None):
    """Send the chart; fall back to the text report if the photo cannot be sent."""
    data = await get_data(window, limiter=limiter, pause=pause)
    if data["spot"] or data["futures"]:
        try:
            png = await asyncio.to_thread(chart, window, data)
            async with tg.send_lock:
                await asyncio.sleep(max(0, tg.next_send - time.monotonic()))
                tg.next_send = time.monotonic() + 3.2
                await tg.bot.send_photo(chat_id=chat_id, photo=png)
            return
        except Exception as e:
            LOGGER.warning("Flow chart failed, sending text: %s", type(e).__name__)
    await tg.send(report(window, data), chat_id=chat_id)
