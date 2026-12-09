"""Compute linear predictors and shared scaling per event risk set."""
from .algebra import dot
from .moments import collect
from .membership import at_risk
def predictors(rows,beta): return {row:dot(row.features,beta) for row in rows}
def risk_moments(rows,tied,time,scores):
    risk=at_risk(rows,time)
    scale=max(scores[r] for r in risk)
    return scale,collect(risk,scores,scale),collect(tied,scores,scale)

