"""Estimate censoring survival using delayed-entry risk sets."""
from .membership import at_risk
def censor_curve(rows):
    last={}
    for r in rows:
        if r.subject not in last or r.stop>last[r.subject].stop: last[r.subject]=r
    counts={}
    for r in last.values():
        if not r.event: counts[r.stop]=counts.get(r.stop,0)+1
    product=1.0; result=[]
    for time,n in sorted(counts.items()):
        product*=1-n/len(at_risk(rows,time)); result.append((time,product))
    return tuple(result)

