"""Estimate a stratum-specific cumulative baseline in log scale."""
from math import exp,log,fsum
from .events import failures
from .risk import predictors,risk_moments
from .strata import centered
from .ties import denominators
def log_increments(rows,beta,method):
    rows=centered(rows)
    scores=predictors(rows,beta); result=[]
    for t,tied in failures(rows):
        offset,risk,event=risk_moments(rows,tied,t,scores)
        result.append((t,log(fsum(1/m.mass for m in denominators(risk,event,len(tied),method)))-offset))
    return tuple(result)

