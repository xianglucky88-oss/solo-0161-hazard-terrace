"""Preserve caller identity when scoring a mixed-stratum batch."""
from dataclasses import dataclass
@dataclass(frozen=True)
class Query:
    key: str
    stratum: str
    features: tuple
    entry: float
    times: tuple

def predict(model,queries):
    if len({q.key for q in queries})!=len(queries): raise ValueError('duplicate query')
    return {q.key:tuple(model.survival(q.stratum,q.features,q.entry,t) for t in q.times) for q in queries}

