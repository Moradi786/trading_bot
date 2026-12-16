import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch
import trendline_book as tl


def engine(path="trading_bot.py"):
    # Load pure functions only, without starting Telegram or loading API keys.
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = {"calc_rsi","calc_atr","calc_dmi","calc_ema","_swing_high","_swing_low",
             "find_pivots","dow_trend","analyze_signal","_pivot_points"}
    ns = dict(os=os, tl=tl)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node],type_ignores=[]),path,"exec"),ns)
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            key = node.targets[0].id
            if key.startswith(("S1_","S2_","S3_","MTF_","RANGE_ADX","MIN_SIGNAL_SCORE","MAX_SLIPPAGE","MAX_BREAKOUT")):
                exec(compile(ast.Module([node],type_ignores=[]),path,"exec"),ns)
    return ns["analyze_signal"]


@patch.dict(os.environ,{},clear=True)
class BookTest(unittest.TestCase):
    def test_patterns(self):
        for name,candle in dict(Doji=(9,10,8,9),Engulf=(8,12,7,11),
                Piercing=(8,10,7,9.5),Harami=(8.5,10,8,9),
                Hammer=(9,10,5,10),Spin=(8,11,6,9),Rail=(8,11,7,10)).items():
            self.assertIn(name,tl.patterns([(9,10,8,9)]*10+[(10,10,8,8),candle]))

    def test_kinds(self):
        rows=[(11,12,10.6,11)]*12+[(10,11,10,10.5)]
        def kind(mixed=False,d=1):
            return tl.classify(rows,0,4,10,0,1,mixed,d)
        self.assertEqual(kind(),"Bounce")
        self.assertEqual([kind(True,d) for d in (1,-1)],["V1","V2"])
        rows[7]=(10,10,9,9)
        self.assertEqual([kind(False,d) for d in (1,-1)],["V3","V4"])
        rows[-2]=(11,11,9,9)
        rows[-1]=(10,11,10,10)
        self.assertEqual(kind(),"Fake")
        rows[:]=[(10,10.5,10,10.1)]*12+[(10.4,11,10.3,10.9)]
        self.assertEqual(kind(),"Breakout")

    def test_tracking(self):
        p=tl.Paper()
        p.record("BTC",dict(direction="LONG",entry_price=100,stop_loss=99,tp1=101,tp2=102,tp3=104),0)
        os.environ["TL_ADD"]="1"
        self.assertFalse(p.permits("BTC","LONG",101))
        bars=[[1,100,101,99.5,101]]
        self.assertEqual(len(p.update("BTC",bars)),2)
        self.assertTrue(p.permits("BTC","LONG",101))
        self.assertFalse(p.update("BTC",bars))
        self.assertIn("SL",p.update("BTC",bars+[[2,101,105,98,104]])[0])

    def test_engine(self):
        analyze=engine()
        bars=[[i,102,102.2,101.8,102,100] for i in range(100)]
        bars[70][3]=99
        bars[85][3]=100
        bars[97]=[97,101.8,102,101.2,101.3,100]
        bars[98]=[98,101.3,101.5,100.87,101.4,100]
        bars[99]=[99,101.4,101.7,101.3,101.6,100]
        bars.append([100,101.6,120,80,101.6,100])
        def check(data,bias):
            return analyze(data,"BTC","15m",[],[],bias,bias)
        sig=check(bars,"BULLISH")
        self.assertIn("Bounce",sig["strategy"])
        self.assertAlmostEqual(sig["tp3"]-101.6,4*(101.6-sig["stop_loss"]))
        mirror=[[t,200-o,200-l,200-h,200-c,v] for t,o,h,l,c,v in bars]
        self.assertAlmostEqual(check(mirror,"BEARISH")["tp3"],200-sig["tp3"])
        self.assertIsNone(check(bars,"NEUTRAL"))
        os.environ["TL_ENABLED"]="0"
        self.assertIsNone(check(bars,"BULLISH"))

if __name__=="__main__":
    unittest.main()
