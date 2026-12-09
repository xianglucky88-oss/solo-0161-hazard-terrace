"""Reduce stratum-specific contributions and a shared ridge penalty."""
from math import fsum, isfinite
from .strata import groups,centered
from .events import failures
from .risk import predictors
from .contribution import Terms,event_terms

def evaluate(cohort,beta,method='efron',ridge=0.0):
    n=cohort.dimension
    if len(beta) != n or not all(map(isfinite, beta)) or not isfinite(ridge) or ridge < 0:
        raise ValueError('invalid parameters')
    if method not in ('efron', 'breslow'):
        raise ValueError('unknown tie rule')
    terms=[]
    for rows in groups(cohort).values():
        rows=centered(rows)
        scores=predictors(rows,beta)
        terms.extend(event_terms(rows,tied,t,scores,method) for t,tied in failures(rows))
    return Terms(fsum(t.loss for t in terms)+0.5*ridge*fsum(x*x for x in beta),tuple(fsum(t.gradient[i] for t in terms)+ridge*beta[i] for i in range(n)),tuple(tuple(fsum(t.information[i][j] for t in terms)+(ridge if i==j else 0) for j in range(n)) for i in range(n)))

