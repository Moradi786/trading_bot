"""Paper trading of the 4h breakout idea (120 candles, 5 ATR trailing stop, LONG only).

Same rules as research_htf.py. No order is ever sent: trades are only recorded.
Do not change the numbers below while the test is running, or the result is worthless.
"""
import asyncio
import logging
import time

LOGGER = logging.getLogger("SignalBot")
COINS = ("BTC ETH SOL XRP BNB DOGE ADA AVAX LINK LTC BCH DOT NEAR UNI AAVE SUI APT ARB OP 1000PEPE").split()
BAR, DAY = 14_400_000, 86_400_000
LOOKBACK, ATR_STOP, ATR_PERIOD, DAILY_EMA = 120, 5, 14, 100
COST = 0.0014            # fees and slippage, round trip
FUNDING_8H = 0.0001      # assumed, always paid
FRESH = 30 * 60_000      # a breakout found later than this is skipped
CHECK_SECONDS = 300
BACKTEST_R, MIN_TRADES = 0.26, 50


def ema_last(x, n):
    v = x[0]
    for c in x[1:]:
        v += (c - v) * 2 / (n + 1)
    return v


def atr_series(bars):
    out, v = [], None
    for i, (_, _, h, l, _) in enumerate(bars):
        tr = h - l if not i else max(h - l, abs(h - bars[i - 1][4]), abs(l - bars[i - 1][4]))
        v = tr if v is None else v + (tr - v) / ATR_PERIOD
        out.append(v)
    return out


def clean(klines, size):
    """(time, o, h, l, c) rows, or [] when the candles do not start on UTC boundaries or have holes."""
    rows = [(int(k[0]), *map(float, k[1:5])) for k in klines or []]
    if any(r[0] % size for r in rows) or any(b[0] - a[0] != size for a, b in zip(rows, rows[1:])):
        return []
    return rows


def breakout(closed, daily_closes, width):
    """Risk per unit when the last closed 4h candle is a LONG breakout, otherwise None."""
    if len(closed) <= LOOKBACK or len(daily_closes) < DAILY_EMA:
        return None
    last = closed[-1][4]
    if last > max(b[2] for b in closed[-1 - LOOKBACK:-1]) and daily_closes[-1] > ema_last(daily_closes, DAILY_EMA):
        return ATR_STOP * width
    return None


def advance(pos, closed, widths, forming=None):
    """Move the stop through new closed candles. Returns (exit price, time) or None; updates pos."""
    for b, w in zip(closed, widths):
        if b[0] <= pos["last_ms"]:
            continue
        if b[0] != pos["opened_ms"] and b[1] <= pos["stop"]:
            return b[1], b[0]
        if b[3] <= pos["stop"]:
            return pos["stop"], b[0]
        pos["best"] = max(pos["best"], b[2])
        pos["stop"] = max(pos["stop"], pos["best"] - ATR_STOP * w)
        pos["last_ms"] = b[0]
    if forming and forming[0] > pos["last_ms"]:
        if forming[0] != pos["opened_ms"] and forming[1] <= pos["stop"]:
            return forming[1], forming[0]
        if forming[3] <= pos["stop"]:
            return pos["stop"], forming[0]
    return None


def result(pos, price, end_ms):
    gross = (price - pos["entry"]) / pos["risk"]
    fees = COST + FUNDING_8H * max(0, end_ms - pos["opened_ms"]) / 28_800_000
    return gross, gross - fees * pos["entry"] / pos["risk"]


def price_text(v):
    return f"{v:,.2f}" if v >= 100 else f"{v:.6g}"


def name(symbol):
    return symbol.removesuffix("USDT")


def open_text(p):
    distance = p["risk"] / p["entry"] * 100
    return (f"📝 *معاملهٔ آزمایشی | شکست 4H*\n\n`{name(p['symbol'])}` 🟢 LONG\n"
            f"ورود: `{price_text(p['entry'])}`\nاستاپ: `{price_text(p['stop'])}` ({distance:.1f}% دورتر)\n"
            f"هدف ثابت ندارد؛ استاپ پشت قیمت حرکت می‌کند.\n"
            f"برای ریسک ۱٪، حجم = {100 / distance:.0f}% حساب\n\n⚠️ آزمایش بدون پول است، نه توصیهٔ خرید.")


def close_text(p, price, net):
    return (f"{'✅' if net > 0 else '❌'} *بسته شد | معاملهٔ آزمایشی*\n\n`{name(p['symbol'])}` LONG\n"
            f"ورود: `{price_text(p['entry'])}`\nخروج: `{price_text(price)}`\n"
            f"نتیجه بعد از هزینه: `{net:+.2f}R`\n\nکل نتیجه‌ها: /paper")


def summary(open_rows, closed):
    """open_rows: (symbol, entry, stop, risk); closed: net R values, oldest first."""
    lines = ["📝 *معاملات آزمایشی | شکست 4H*", ""]
    if closed:
        total = peak = drop = 0.0
        for r in closed:
            total += r
            peak = max(peak, total)
            drop = max(drop, peak - total)
        wins = sum(r > 0 for r in closed)
        lines += [f"بسته‌شده: `{len(closed)}` | برد: `{wins / len(closed):.0%}`",
                  f"متوسط: `{total / len(closed):+.2f}R` (بک‌تست: `{BACKTEST_R:+.2f}R`)",
                  f"مجموع: `{total:+.1f}R` | بیشترین افت: `{drop:.1f}R`"]
        if len(closed) < MIN_TRADES:
            lines.append(f"⚠️ تا {MIN_TRADES} معامله {MIN_TRADES - len(closed)} مانده؛ هنوز قضاوت نکنید.")
    else:
        lines.append("هنوز معاملهٔ بسته‌شده‌ای نیست.")
    lines += ["", f"*باز: {len(open_rows)}*"]
    for symbol, entry, stop, risk in open_rows:
        lines.append(f"`{name(symbol)}` ورود {price_text(entry)} | استاپ {price_text(stop)} "
                     f"({(stop - entry) / risk:+.1f}R)")
    return "\n".join(lines)


class PaperHTF:
    FIELDS = ("id", "symbol", "opened_ms", "entry", "risk", "stop", "best", "last_ms", "last_close")

    def __init__(self, db, fetch, send):
        self.db, self.fetch, self.send = db, fetch, send
        self.scanned = {}  # symbol -> start of the 4h candle in which it was last scanned

    async def setup(self):
        await self.db("CREATE TABLE IF NOT EXISTS htf_paper (id TEXT PRIMARY KEY, symbol TEXT, opened_ms INTEGER, "
                      "entry REAL, risk REAL, stop REAL, best REAL, last_ms INTEGER, last_close REAL, "
                      "closed_ms INTEGER, exit_price REAL, gross_r REAL, net_r REAL, status TEXT)")

    async def positions(self):
        rows = await self.db(f"SELECT {', '.join(self.FIELDS)} FROM htf_paper WHERE status='open'")
        return {r[1]: dict(zip(self.FIELDS, r)) for r in rows or []}

    async def step(self, session, symbol, pos, now_ms):
        """Update one coin. Returns True when the coin needs no other scan in this 4h candle."""
        rows = clean(await self.fetch(session, symbol, "4h"), BAR)
        current = now_ms - now_ms % BAR
        if len(rows) <= LOOKBACK + 1 or rows[-1][0] != current:
            return False
        closed, forming, widths = rows[:-1], rows[-1], atr_series(rows[:-1])
        if pos:
            known = [b for b in closed if b[0] == pos["last_ms"]]
            if closed[0][0] > pos["last_ms"] + BAR:
                await self.db("UPDATE htf_paper SET status='void', closed_ms=? WHERE id=?", (now_ms, pos["id"]))
                return False
            # A fallback exchange may quote the coin in other units.
            if known and pos["last_close"] and abs(known[0][4] / pos["last_close"] - 1) > .05:
                LOGGER.warning("Paper %s: price source does not match, skipped", symbol)
                return False
            done = advance(pos, closed, widths, forming)
            if not done:
                last = [b[4] for b in closed if b[0] == pos["last_ms"]]
                await self.db("UPDATE htf_paper SET stop=?, best=?, last_ms=?, last_close=? WHERE id=?",
                              (pos["stop"], pos["best"], pos["last_ms"], last[0] if last else pos["last_close"], pos["id"]))
                return True
            gross, net = result(pos, *done)
            await self.db("UPDATE htf_paper SET status='closed', stop=?, best=?, last_ms=?, closed_ms=?, exit_price=?, "
                          "gross_r=?, net_r=? WHERE id=? AND status='open'",
                          (pos["stop"], pos["best"], pos["last_ms"], done[1], done[0], gross, net, pos["id"]))
            await self.send(close_text(pos, done[0], net))
            if done[1] == current:
                return True  # stopped inside the open candle: the next entry needs a later close
        if now_ms - current > FRESH:
            return True
        days = clean(await self.fetch(session, symbol, "1d"), DAY)
        today = now_ms - now_ms % DAY
        if not days or days[-1][0] != today:
            return False
        risk = breakout(closed, [d[4] for d in days[:-1]], widths[-1])
        if risk:
            entry = forming[4]
            new = {"id": f"{symbol}-{current}", "symbol": symbol, "opened_ms": current, "entry": entry, "risk": risk,
                   "stop": entry - risk, "best": entry, "last_ms": closed[-1][0], "last_close": closed[-1][4]}
            await self.db(f"INSERT OR IGNORE INTO htf_paper ({', '.join(self.FIELDS)}, status) "
                          f"VALUES ({', '.join('?' * len(self.FIELDS))}, 'open')", tuple(new[f] for f in self.FIELDS))
            await self.send(open_text(new))
        return True

    async def cycle(self, session, now_ms):
        current, held = now_ms - now_ms % BAR, await self.positions()
        for coin in COINS:
            symbol = coin + "USDT"
            pos = held.get(symbol)
            if not pos and self.scanned.get(symbol) == current:
                continue
            try:
                if await self.step(session, symbol, pos, now_ms):
                    self.scanned[symbol] = current
            except Exception as e:
                LOGGER.error("Paper %s: %s", symbol, type(e).__name__)
            await asyncio.sleep(.1)

    async def report(self):
        held = await self.positions()
        rows = await self.db("SELECT net_r FROM htf_paper WHERE status='closed' ORDER BY closed_ms")
        return summary([(p["symbol"], p["entry"], p["stop"], p["risk"]) for p in held.values()],
                       [r[0] for r in rows or []])

    async def loop(self):
        import aiohttp
        async with aiohttp.ClientSession() as session:
            while True:
                try:
                    now = int(time.time() * 1000)
                    if now % BAR > 30_000:  # let the exchanges finish the last candle
                        await self.cycle(session, now)
                except Exception as e:
                    LOGGER.error("Paper loop: %s", type(e).__name__)
                await asyncio.sleep(CHECK_SECONDS if now % BAR > 30_000 else 35)
