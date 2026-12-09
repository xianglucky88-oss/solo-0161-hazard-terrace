"""Iterate accepted likelihood steps and report convergence."""
from dataclasses import dataclass
from math import isfinite
from .objective import evaluate
from .step import direction
from .line_search import search
@dataclass(frozen=True)
class Fit:
    coefficients: tuple
    objective: float
    iterations: int
    converged: bool
    history: tuple
    method: str

def fit(cohort,initial=None,method='efron',ridge=0.1,max_iter=60,tolerance=1e-8):
    if not isinstance(max_iter, int) or max_iter < 0 or not isfinite(tolerance) or tolerance <= 0: raise ValueError('invalid iteration controls')
    beta=tuple(initial if initial is not None else [0.0]*cohort.dimension)
    terms=evaluate(cohort,beta,method,ridge); trace=[terms.loss]
    for _ in range(max_iter):
        if max(map(abs,terms.gradient))<=tolerance: break
        accepted=search(cohort,beta,terms,direction(terms),method,ridge)
        if accepted is None: break
        beta,terms,alpha=accepted; trace.append(terms.loss)
    return Fit(beta,terms.loss,len(trace)-1,max(map(abs,terms.gradient))<=tolerance,tuple(trace),method)

