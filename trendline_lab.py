"""Offline strategy 4 experiment. No bot startup, Telegram, trading or DB access.

python trendline_lab.py BTCUSDT-15m-2026-02.csv BTCUSDT-15m-2026-03.csv
Example inputs: https://github.com/grayson8geraldo/triq/tree/main (BTCUSDT 15m).
One instrument per run. Use chronological CSVs with open_time (ms), open,
high, low, close and volume. First 199 bars warm up the live detector.
Prices here are simulated. Independent alerts can overlap; R is not account ROI.
"""
import argparse
import ast
import csv
import math
import os
from pathlib import Path
from datetime import datetime, timezone
import trendline_book as tl


def detector():
    # Use the checked-out functions without importing production services.
    path = Path(__file__).with_name("trading_bot.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"calc_atr", "calc_dmi", "calc_rsi", "calc_ema", "find_pivots",
             "dow_trend", "_swing_high", "_swing_low", "analyze_signal"}
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    env = dict(tl=tl, S1_DI_CROSS_LOOKBACK=3, S2_SHADOW_BIG=2, S2_SHADOW_SMALL=.25,
               RANGE_ADX_THRESHOLD=20, S3_BREAKOUT_ATR_BUFFER=.10, S3_MIN_BODY_RATIO=.55,
               MAX_BREAKOUT_EXTENSION_ATR=1.5, S1_SCORE=30, S2_SCORE=25, S3_SCORE=30,
               MTF_4H_SCORE=20, MTF_1H_SCORE=15, MIN_SIGNAL_SCORE=70, MAX_SLIPPAGE=.5)
    exec(compile(tree, str(path), "exec"), env)
    return env["analyze_signal"]


def read(paths):
    bars = []
    for path in paths:
        with open(path, encoding="utf-8-sig") as src:
            for r in csv.DictReader(src):
                t = int(r["open_time"])
                o,h,l,c,v = [float(r[k]) for k in ("open","high","low","close","volume")]
                if not (all(map(math.isfinite, (o,h,l,c,v))) and v >= 0 and
                        0 < l <= min(o,c) <= max(o,c) <= h and t % 900000 == 0):
                    raise ValueError(f"Bad candle at {t}")
                if bars and t - bars[-1][0] != 900000:
                    raise ValueError(f"Gap or duplicate at {t}")
                bars.append((t,o,h,l,c,v))
    if len(bars)<296:
        raise ValueError("Need at least 296 candles")
    return bars


def settle(signal, future, cost):
    d = 1 if signal["direction"] == "LONG" else -1
    entry = future[0][1]
    stop, target = signal["stop_loss"], signal["tp1"]
    risk = d*(entry-stop)
    if risk <= 0 or d*(target-entry) <= 0:
        return None
    exit_price, reason = future[-1][4], "timeout"
    for _,o,h,l,_,_ in future:
        adverse, favorable = (l,h) if d==1 else (h,l)
        if d*(o-stop) <= 0:
            exit_price, reason = o, "stop"
        elif d*(o-target) >= 0:
            exit_price, reason = target, "tp"
        elif d*(adverse-stop) <= 0:
            exit_price = stop
            reason = "both" if d*(favorable-target) >= 0 else "stop"
        elif d*(favorable-target) >= 0:
            exit_price, reason = target, "tp"
        else:
            continue
        break
    return reason, (d*(exit_price-entry)-cost*(entry+exit_price))/risk


def experiment(bars, cost):
    analyze = detector()
    last, results = {}, []
    for i in range(198, len(bars)-96):
        t,o,h,l,c,v = bars[i]
        # Live function discards the last candle; dummy contains no future data.
        signal = analyze(bars[i-198:i+1]+[(t+900000,c,c,c,c,0)], "BTCUSDT","15m",[],[],book_mode="only")
        if not signal:
            continue
        side = signal["direction"]
        direction = 1 if side=="LONG" else -1
        strong = h > l and direction*(c-o) >= .55*(h-l)
        for name, delay, strength in (("original",0,False),("cooldown",4,False),
                                      ("body55",0,True),("combined",4,True)):
            key = name, side
            if (strength and not strong) or i-last.get(key,-999)<delay:
                continue
            last[key] = i
            outcome = settle(signal,bars[i+1:i+97],cost)
            if outcome:
                results.append((datetime.fromtimestamp((t+900000)/1000,timezone.utc).isoformat(),
                                name, side, signal["strategy"], *outcome))
    return results


def report(rows):
    for month in ["all"]+sorted({r[0][:7] for r in rows}):
        for name in ("original","cooldown","body55","combined"):
            for side in (("all","LONG","SHORT") if month=="all" else ("all",)):
                group = [r for r in rows if r[1]==name and (side=="all" or r[2]==side)
                         and (month=="all" or r[0].startswith(month))]
                if group:
                    n=len(group)
                    print(month,name,side,n,"TP1",sum(r[4]=="tp" for r in group),
                          "both",sum(r[4]=="both" for r in group),"timeout",sum(r[4]=="timeout" for r in group),
                          "mean R",round(sum(r[5] for r in group)/n,3))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("files",nargs="+")
    p.add_argument("--cost-bps",type=float,default=5,help="fee + slippage per side in basis points")
    p.add_argument("--output",default="tl_experiment.csv")
    args=p.parse_args()
    if not 0 <= args.cost_bps < 10000:
        p.error("Invalid cost")
    if any(k.startswith("TL_") for k in os.environ):
        print("Using TL environment overrides")
    rows=experiment(read(args.files),args.cost_bps/10000)
    report(rows)
    with open(args.output,"x",newline="",encoding="utf-8") as out:
        writer=csv.writer(out)
        writer.writerow(["entry_utc","variant","direction","pattern","exit","net_R"])
        writer.writerows(rows)
