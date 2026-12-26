"""The live paper trades must equal the backtest rules on the same candles."""
import asyncio
import math
import random
import sqlite3
import unittest

import paper_htf as p
import research_htf as r

START = 1577836800000


def walk(seed, n=3000, drift=.0004):
    rnd, price, out = random.Random(seed), 100.0, []
    for i in range(n):
        path = [price]
        for _ in range(8):
            path.append(path[-1] * math.exp(rnd.gauss(drift, .0045)))
        price = path[-1]
        out.append((START + i * p.BAR, path[0], max(path), min(path), price))
    return out


class Exchange:
    """Shows only what is known one minute after a 4h candle opened."""
    def __init__(self, bars):
        self.bars, self.i = bars, 0
        self.days = [(d[0], d[1], d[2], d[3], d[4]) for d in r.daily(bars)[0]]

    async def fetch(self, session, symbol, interval):
        o = self.bars[self.i][1]
        if symbol != "BTCUSDT":
            return None
        if interval == "4h":
            return self.bars[max(0, self.i - 700):self.i] + [(self.bars[self.i][0], o, o, o, o)]
        today = self.bars[self.i][0] // p.DAY * p.DAY
        return [d for d in self.days if d[0] < today][-700:] + [(today, o, o, o, o)]


class PaperTest(unittest.TestCase):
    def play(self, bars, restart=False):
        con, sent = sqlite3.connect(":memory:"), []

        async def db(q, a=()):
            rows = con.execute(q, a).fetchall()
            con.commit()
            return rows

        async def send(text):
            sent.append(text)

        async def go():
            ex = Exchange(bars)
            book = p.PaperHTF(db, ex.fetch, send)
            await book.setup()
            for i in range(700, len(bars)):
                ex.i = i
                if restart and i % 7 == 0:
                    book = p.PaperHTF(db, ex.fetch, send)
                now = bars[i][0] + 60_000
                pos = (await book.positions()).get("BTCUSDT")
                await book.step(None, "BTCUSDT", pos, now)
            return await book.report()
        text = asyncio.run(go())
        return con.execute("SELECT opened_ms, gross_r FROM htf_paper WHERE status='closed' ORDER BY opened_ms").fetchall(), sent, text

    def test_same_trades_as_backtest(self):
        compared = 0
        for seed in range(4):
            bars = walk(seed)
            live, sent, text = self.play(bars, restart=seed % 2 == 1)
            want = [x for x in r.run(bars, [], ("breakout", 120, 5), (1,), 0) if x[0] >= bars[700][0]]
            # a backtest position already open at bar 700 delays its next entry, so align on the first common trade
            times = {x[0] for x in want}
            first = next(k for k, x in enumerate(live) if x[0] in times)
            live = live[first:]
            want = [x for x in want if x[0] >= live[0][0]][:len(live)]
            self.assertEqual([x[0] for x in live], [x[0] for x in want])
            for a, b in zip(live, want):
                self.assertAlmostEqual(a[1], b[2], delta=.02)
            compared += len(live)
            self.assertIn("بسته‌شده", text)
            self.assertTrue(all(t.count("*") % 2 == 0 and t.count("`") % 2 == 0 for t in sent + [text]))
        self.assertGreater(compared, 25)

    def test_stop_inside_open_candle(self):
        pos = dict(opened_ms=0, last_ms=p.BAR, stop=95.0, best=100.0)
        self.assertEqual(p.advance(pos, [], [], (2 * p.BAR, 97, 98, 94, 96)), (95.0, 2 * p.BAR))
        self.assertEqual(p.advance(pos, [], [], (2 * p.BAR, 93, 98, 92, 96)), (93, 2 * p.BAR))
        self.assertIsNone(p.advance(pos, [], [], (2 * p.BAR, 97, 98, 95.1, 96)))

    def test_bad_candles(self):
        self.assertEqual(p.clean([(8 * 3600000, 1, 1, 1, 1)], p.DAY), [])
        self.assertEqual(p.clean([(0, 1, 1, 1, 1), (2 * p.BAR, 1, 1, 1, 1)], p.BAR), [])
        self.assertEqual(p.clean(None, p.BAR), [])

    def test_costs(self):
        gross, net = p.result(dict(entry=100, risk=10, opened_ms=0), 110, 3 * 28_800_000)
        self.assertEqual(gross, 1)
        self.assertAlmostEqual(net, 1 - (.0014 + .0003) * 10)


if __name__ == "__main__":
    unittest.main()
