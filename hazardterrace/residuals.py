"""Compute event-group Schoenfeld residuals for fitted coefficients."""
from .strata import groups
from .events import failures
from .risk import predictors,risk_moments
from .ties import denominators
from .time_trend import TimeTrendResult,time_trend_score
from math import fsum
def residuals(cohort,beta,method='efron'):
    result=[]
    for key,rows in groups(cohort).items():
        scores=predictors(rows,beta)
        for t,tied in failures(rows):
            _,risk,event=risk_moments(rows,tied,t,scores)
            moments=list(denominators(risk,event,len(tied),method))
            values=tuple(fsum(r.features[i] for r in tied)-fsum(m.first[i]/m.mass for m in moments) for i in range(cohort.dimension))
            result.append((key,t,values))
    return tuple(result)

