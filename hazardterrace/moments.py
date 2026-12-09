"""Accumulate scaled zeroth, first and second risk moments."""
from math import exp,fsum
from dataclasses import dataclass
@dataclass(frozen=True)
class Moments:
    mass: float
    first: tuple
    second: tuple
    def minus(self,other,fraction):
        return Moments(self.mass-fraction*other.mass,tuple(a-fraction*b for a,b in zip(self.first,other.first)),tuple(tuple(a-fraction*b for a,b in zip(x,y)) for x,y in zip(self.second,other.second)))
def collect(rows,scores,offset):
    if not rows: raise ValueError('empty moment set')
    weights=[exp(scores[r]-offset) for r in rows]; n=len(rows[0].features)
    return Moments(fsum(weights),tuple(fsum(w*r.features[i] for w,r in zip(weights,rows)) for i in range(n)),tuple(tuple(fsum(w*r.features[i]*r.features[j] for w,r in zip(weights,rows)) for j in range(n)) for i in range(n)))

