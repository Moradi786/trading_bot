"""Money flow by category for the /flow command (Binance spot, public data, no API key).

Net flow of a coin = taker buy volume - taker sell volume, in USDT.
It is an estimate from executed trades, not a transfer between coins.
"""
import asyncio
import time

URL = "https://data-api.binance.vision/api/v3/klines?symbol={}USDT&interval={}&limit={}"
CATEGORIES = {
    "Layer 1": ["ETH", "SOL", "XRP", "ADA", "AVAX", "SUI", "BNB", "TRX", "DOT", "NEAR"],
    "Bitcoin & PoW": ["BTC", "LTC", "BCH", "ETC"],
    "Layer 2": ["ARB", "OP", "POL", "STRK", "ZK"],
    "DeFi": ["UNI", "AAVE", "LINK", "CRV", "LDO", "PENDLE"],
    "AI": ["TAO", "FET", "RENDER", "WLD"],
    "Meme": ["DOGE", "SHIB", "PEPE", "BONK", "WIF"],
}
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


async def _fetch_all(window):
    import aiohttp
    interval, limit = WINDOWS[window]
    gate = asyncio.Semaphore(5)
    flows = {}
    blocked = False

    async def one(session, coin):
        nonlocal blocked
        async with gate:
            if blocked:
                return
            try:
                async with session.get(URL.format(coin, interval, limit)) as r:
                    if r.status in (403, 418, 429, 451):
                        blocked = True  # stop asking when Binance refuses
                        return
                    if r.status == 200:
                        rows = await r.json()
                        if rows:
                            flows[coin] = net_flow(rows)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, IndexError, TypeError):
                pass

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        await asyncio.gather(*(one(session, c) for cs in CATEGORIES.values() for c in cs))
    return flows


async def get_flows(window, fetch=_fetch_all):
    async with _lock:
        hit = _cache.get(window)
        if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
            return hit[1]
        flows = await fetch(window)
        if flows:
            _cache[window] = (time.monotonic(), flows)
        return flows


def money(v):
    sign = "+" if v > 0 else "-" if v < 0 else ""
    v = abs(v)
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= size:
            return f"{sign}{v / size:.1f}{unit}"
    return f"{sign}{v:.0f}"


def report(window, flows):
    if not flows:
        return "⚠️ داده از Binance دریافت نشد. کمی بعد دوباره امتحان کنید."
    ups = [v for v in flows.values() if v > 0]
    downs = [v for v in flows.values() if v < 0]
    groups = []
    for name, coins in CATEGORIES.items():
        have = sorted(((c, flows[c]) for c in coins if c in flows), key=lambda x: -abs(x[1]))
        if have:
            groups.append((name, sum(v for _, v in have), have))
    groups.sort(key=lambda g: -g[1])
    lines = [f"💸 *Money Flow | جریان پول* `{window}`", "",
             f"🟢 *IN:* `{money(sum(ups))}` ({len(ups)} coins)",
             f"🔴 *OUT:* `{money(sum(downs))}` ({len(downs)} coins)",
             f"⚖️ *NET:* `{money(sum(flows.values()))}`", ""]
    for name, net, have in groups:
        lines.append(f"{'🟢' if net >= 0 else '🔴'} *{name}* `{money(net)}`")
        lines.append("`" + "  ".join(f"{c} {money(v)}" for c, v in have[:4]) + "`")
    missing = sum(map(len, CATEGORIES.values())) - len(flows)
    if missing:
        lines += ["", f"⚠️ {missing} coins without data"]
    lines += ["", "خرید تهاجمی منهای فروش تهاجمی در Binance Spot (USDT). تخمین است."]
    return "\n".join(lines)


def chart(window, flows, stamp=None):
    """PNG bytes. English labels only: matplotlib does not shape Persian text."""
    import io
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    bg, ink, mute, up, down = "#101c25", "#e8f0f4", "#93a7b4", "#3fd0bd", "#ff7894"
    groups = []
    for name, coins in CATEGORIES.items():
        have = sorted(((c, flows[c]) for c in coins if c in flows), key=lambda x: -abs(x[1]))
        if have:
            groups.append((name, sum(v for _, v in have), have[:4]))
    groups.sort(key=lambda g: -g[1])
    ups = [v for v in flows.values() if v > 0]
    downs = [v for v in flows.values() if v < 0]
    net = sum(flows.values())
    n = len(groups)
    fig = Figure(figsize=(7.2, 2.6 + n * 1.05), dpi=150, facecolor=bg)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    height = 2.6 + n * 1.05
    ax.set_xlim(0, 100)
    ax.set_ylim(height, 0)
    ax.axis("off")
    ax.text(5, .5, f"Money flow, {window}", color=ink, fontsize=20, weight="bold", va="center")
    ax.text(95, .5, stamp or time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            color=mute, fontsize=10, ha="right", va="center")
    for x, label, value, color in ((5, f"In ({len(ups)} coins)", sum(ups), up),
                                   (38, f"Out ({len(downs)} coins)", sum(downs), down),
                                   (71, "Net", net, up if net >= 0 else down)):
        ax.text(x, 1.05, label, color=mute, fontsize=11, va="center")
        ax.text(x, 1.45, money(value), color=color, fontsize=19, weight="bold", va="center")
    top = max(abs(g[1]) for g in groups) or 1
    for i, (name, value, coins) in enumerate(groups):
        y = 2.2 + i * 1.05
        color = up if value >= 0 else down
        ax.text(5, y, name, color=ink, fontsize=13, weight="bold", va="center")
        ax.text(95, y, money(value), color=color, fontsize=13, weight="bold", ha="right", va="center")
        ax.barh(y + .29, 90, left=5, height=.13, color="#223541")
        ax.barh(y + .29, max(.6, 90 * abs(value) / top), left=5, height=.13, color=color)
        ax.text(5, y + .55, "    ".join(f"{c} {money(v)}" for c, v in coins),
                color=mute, fontsize=10, va="center")
    ax.text(5, height - .18, "Taker buys minus taker sells, Binance spot (USDT). Estimate only.",
            color=mute, fontsize=9, va="center")
    out = io.BytesIO()
    fig.savefig(out, format="png", facecolor=bg)
    return out.getvalue()


async def send_flow(tg, window, chat_id):
    """Send the chart; fall back to the text report if the photo cannot be sent."""
    flows = await get_flows(window)
    if flows:
        try:
            png = await asyncio.to_thread(chart, window, flows)
            async with tg.send_lock:
                await asyncio.sleep(max(0, tg.next_send - time.monotonic()))
                tg.next_send = time.monotonic() + 3.2
                await tg.bot.send_photo(chat_id=chat_id, photo=png)
            return
        except Exception as e:
            import logging
            logging.getLogger("SignalBot").warning("Flow chart failed, sending text: %s", type(e).__name__)
    await tg.send(report(window, flows), chat_id=chat_id)
