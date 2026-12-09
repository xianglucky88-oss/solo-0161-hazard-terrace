"""Evaluate one failure group and observed information."""
from dataclasses import dataclass
from math import fsum,log
from .risk import risk_moments
from .ties import denominators
@dataclass(frozen=True)
class Terms:
    loss: float
    gradient: tuple
    information: tuple

def event_terms(rows,tied,time,scores,method):
    offset,risk,event=risk_moments(rows,tied,time,scores)
    n=len(tied[0].features); loss=-fsum(scores[r]-offset for r in tied)
    grad=[-fsum(r.features[j] for r in tied) for j in range(n)]; info=[[0.0]*n for _ in range(n)]
    for m in denominators(risk,event,len(tied),method):
        loss+=log(m.mass); mean=[x/m.mass for x in m.first]
        for i in range(n):
            grad[i]+=mean[i]
            for j in range(n): info[i][j]+=m.second[i][j]/m.mass-mean[i]*mean[j]
    return Terms(loss,tuple(grad),tuple(map(tuple,info)))

