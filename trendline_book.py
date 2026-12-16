"""Signal-only trendline rules. All inputs are completed candles, oldest first."""
import os
from itertools import combinations


def enabled(name, default="0"):
    return os.getenv("TL_" + name, default).lower() in {"1", "yes", "true", "on"}


def patterns(rows):
    # Signed prices turn a short into the same geometry as a long.
    (a, _, _, z), (o, h, l, c) = rows[-2:]
    body, prev = abs(c-o), abs(z-a)
    upper, lower = h-max(o,c), min(o,c)-l
    size = h-l
    if size <= 0:
        return []
    avg = sum(abs(x[3]-x[0]) for x in rows[-12:-2]) / 10
    reversal = a > z and c > o
    rules = {
        "Doji": body <= .1*size,
        "Engulf": reversal and o <= z and c >= a,
        "Piercing": reversal and prev > avg and o <= z and (a+z)/2 < c < a,
        "Harami": reversal and prev > avg and z <= o < c <= a and body < .6*prev,
        "Hammer": lower >= max(2*body, .55*size) and upper <= .2*size,
        "Spin": body <= .3*size and min(upper,lower) > body,
        "Rail": reversal and min(body,prev) > avg and abs(body-prev) <= .25*prev,
    }
    return [key for key, ok in rules.items() if ok]


def classify(rows, i, j, y, slope, atr, mixed, d):
    t = len(rows)-1
    line = lambda k: y + slope*(k-i)
    level = line(t)
    near = .25*atr
    o,h,l,c = rows[t]
    if c < level-.45*atr or h-l > 2.5*atr:
        return None
    breaks = [k for k in range(j+1,t) if rows[k][3] < line(k)-.45*atr]
    if l <= level+near and h >= level-near:
        if breaks and t-breaks[-1] <= 2 and c >= level and patterns(rows):
            return "Fake"
        if rows[t-1][2] > line(t-1)+near:
            if mixed and not breaks:
                return "V1" if d == 1 else "V2"
            if not mixed:
                if breaks:
                    return "V3" if d == 1 else "V4"
                return "Bounce"
    cap = max(x[1] for x in rows[-7:-1])
    if not mixed and not breaks and level <= cap <= level+atr and c > cap:
        return "Breakout"


def setup(rows, atr, d, highs, lows, select):
    t = len(rows)-1
    # Only use pivots already confirmed before the setup bar.
    lows = [(i,y) for i,y in lows if i+3 < t][-6:]
    highs = [(i,y) for i,y in highs if i+3 < t][-6:]
    pats = patterns(rows)
    if select == "flex":
        o,h,l,c = rows[-1]
        # Mirrored shorts: bearish close in lower half. Fake still needs patterns().
        if not pats and c > o and c >= (h+l)/2:
            pats = ["Directional"]
        select = "any"
    if select != "off" and not any(select in ("any",p.lower()) for p in pats):
        return
    o,h,l,c = rows[-1]
    weak = rows[-3][3] < rows[-3][0] and abs(rows[-2][3]-rows[-2][0]) < rows[-3][0]-rows[-3][3]
    if enabled("MOMENTUM") and not weak:
        return
    allow = os.getenv("TL_SETUPS","Bounce,V1,V2,V3,V4,Fake,Breakout").split(",")
    pairs = [(a,b,False) for a,b in combinations(lows,2)]
    pairs += [(a,b,True) for a in highs for b in lows if a[0]<b[0]]
    for (i,y),(j,z),mixed in sorted(pairs,key=lambda x:x[1][0],reverse=True):
        slope = (z-y)/(j-i)
        if not 0 < slope <= .35*atr:
            continue
        if not mixed and any(rows[k][2] < y+slope*(k-i)-1e-10*atr for k in range(i+1,j)):
            continue
        kind = classify(rows,i,j,y,slope,atr,mixed,d)
        if kind not in allow:
            continue
        peak = max((v for k,v in highs if k>j),default=z)
        fib = next((f for f in (.618,.5,.382) if peak>z and abs(peak-f*(peak-z)-l)<=.25*atr),None)
        if enabled("FIB") and not fib:
            continue
        stop = min(x[2] for x in rows[-7:]) if kind=="Breakout" and enabled("WIDE","1") else l
        return dict(kind=kind, anchor=i, stop=stop-.2*atr, line=y+slope*(t-i), slope=slope,
                    peak=peak, base=z, fib=fib, weak=weak, pats=pats)


def detect(O,H,L,C,ph,pl,atr,d,levels,max_sl):
    select = os.getenv("TL_CANDLE", "flex").lower()
    # Keep existing patterns and their stops ahead of additional setups.
    args = (O,H,L,C,ph,pl,atr,d,levels,max_sl)
    if select == "flex":
        return _detect(*args, "any") or _detect(*args, "flex")
    return _detect(*args, select)


def _detect(O,H,L,C,ph,pl,atr,d,levels,max_sl,select):
    if not enabled("ENABLED","1") or atr<=0 or len(C)<25:
        return
    rows = list(zip(O,H,L,C)) if d==1 else [(-o,-l,-h,-c) for o,h,l,c in zip(O,H,L,C)]
    highs,lows = (ph,pl) if d==1 else ([(i,-v) for i,v in pl],[(i,-v) for i,v in ph])
    fast = enabled("AGGRESSIVE")
    # Replay an unfilled trigger for up to four bars. Never alert on a stale fill.
    for age in ([0] if fast else range(5)):
        end = len(rows)-age
        sample = rows[:end]
        a = sum(max(h-l,abs(h-rows[k-1][3]),abs(l-rows[k-1][3]))
                for k,(_,h,l,_) in enumerate(sample[-14:],end-14))/14
        if a<=0:
            continue
        s = setup(sample,a,d,highs,lows,select)
        if not s:
            continue
        direct = fast or s["kind"]=="Breakout"
        if direct != (age==0):
            continue
        trigger = sample[-1][1]+.03*a
        stop = s["stop"]
        for k,(_,h,l,c) in enumerate(rows[end:-1],1):
            if h>=trigger or c<s["line"]+k*s["slope"]-.45*a:
                break
            trigger = min(trigger,h+.03*a)
            stop = min(stop,l-.2*a)
        else:
            entry = rows[-1][3]
            if not direct and (entry<trigger or rows[-1][2]<=stop):
                continue
            risk = entry-stop
            if not 0<risk<=abs(entry)*max_sl/100:
                continue
            obstacles = [d*v for v in levels if d*v>entry]
            obstacles += [v for _,v in highs if v>entry]
            if enabled("ROOM") and obstacles and min(obstacles)<entry+3*risk:
                continue
            goal = os.getenv("TL_TARGET","4R")
            if goal=="swing":
                final = min(obstacles,default=entry)
            elif goal in ("161.8","261.8"):
                final = s["base"]+float(goal)/100*(s["peak"]-s["base"])
            else:
                final = entry+(3 if goal=="3R" else 4)*risk
            if final < entry+3*risk or d*final<=0 or d*stop<=0:
                continue
            label = "TL "+s["kind"]+(" Fast" if fast else " Close" if direct else " Confirm")
            if s["pats"]:
                label += " "+"/".join(s["pats"])
            if s["fib"]:
                label += " Fib"+str(s["fib"])
            if s["weak"]:
                label += " Weak"
            return dict(name=label, line=d*(s["line"]+age*s["slope"]), stop=d*stop,
                        slope=d*s["slope"], length=len(rows)-s["anchor"],
                        targets=[d*(entry+risk*m) for m in (1,2)]+[d*final])


class Paper:
    """Track only sent book signals, in memory. SL checked before TP."""
    def __init__(self):
        self.open = {}

    def permits(self, symbol, direction, price):
        legs = self.open.get(symbol, [])
        d = 1 if direction=="LONG" else -1
        return not legs or (enabled("ADD") and len(legs)<3 and all(
            x["d"]==d and d*(x["sl"]-x["entry"])>=0 and d*(price-x["entry"])>0 for x in legs))

    def record(self, symbol, signal, ts):
        self.open.setdefault(symbol,[]).append(dict(d=1 if signal["direction"]=="LONG" else -1,
            entry=signal["entry_price"], sl=signal["stop_loss"], last=ts, start=ts,
            goals=[signal[k] for k in ("tp1","tp2","tp3")], stage=0))

    def update(self, symbol, bars):
        notes = []
        for x in list(self.open.get(symbol,[])):
            d = x["d"]
            for i,bar in enumerate(bars):
                ts = int(bar[0])
                if ts<=x["last"]:
                    continue
                x["last"]=ts
                h,l,c = map(float,bar[2:5])
                best,worst = (h,l) if d==1 else (l,h)
                prefix = f"{symbol} TL {x['start']} "
                if d*(worst-x["sl"])<=0:
                    notes.append(prefix+"SL "+str(x["sl"]))
                    self.open[symbol].remove(x)
                    break
                while x["stage"]<3 and d*(best-x["goals"][x["stage"]])>=0:
                    x["stage"]+=1
                    notes.append(prefix+"TP"+str(x["stage"])+(" | 50% partial" if x["stage"]==1 else ""))
                if x["stage"]==3:
                    self.open[symbol].remove(x)
                    break
                if x["stage"]:
                    new = x["entry"]
                    if i>=6 and enabled("TRAIL","1") and int(bars[i-3][0])>x["start"]:
                        vals=[d*float(b[3 if d==1 else 2]) for b in bars[i-6:i+1]]
                        if vals[3]==min(vals) and d*new<vals[3]<d*c:
                            new=d*vals[3]
                    if d*(new-x["sl"])>0:
                        x["sl"]=new
                        notes.append(prefix+"New SL "+str(new))
        return notes


def summary(signal):
    entry = signal["entry_price"]
    sl = signal["stop_loss"]
    msg = ("\n📐 TL {:.9g} | SL {:.9g}\nTP1 {:.9g} | TP2 {:.9g} | TP3 {:.9g}"
           "\nPaper | 50% at TP1, then BE").format(
               signal["book"]["line"], sl, signal["tp1"], signal["tp2"], signal["tp3"])
    try:
        equity = float(os.getenv("TL_EQUITY","0"))
        pct = float(os.getenv("TL_RISK","1"))
    except ValueError:
        return msg
    if 0 < equity < float("inf") and 0 < pct <= 2 and entry != sl:
        qty = min(equity / entry, equity*pct/100/abs(entry-sl))
        msg += f"\nPaper qty {qty:.7g} | risk cap {pct:g}% before costs"
    return msg
