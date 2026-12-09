"""Bind shared coefficients to the exact per-stratum fitted baseline."""
from dataclasses import dataclass
from .strata import groups,reference
from .baseline import log_increments
from .survival import conditional_survival
@dataclass(frozen=True)
class Model:
    coefficients: tuple
    method: str
    baselines: tuple
    origins: tuple = ()
    def survival(self,stratum,features,entry,time):
        table=dict(self.baselines)
        if stratum not in table: raise ValueError('unknown stratum')
        origin=dict(self.origins).get(stratum)
        if origin is not None:
            if len(features)!=len(origin): raise ValueError('feature dimension differs from stratum origin')
            features=tuple(x-o for x,o in zip(features,origin))
        return conditional_survival(table[stratum],self.coefficients,features,entry,time)
def publish(cohort,fit,method=None):
    if method is not None and method != fit.method:
        raise ValueError('publication tie rule differs from fitted objective')
    method = fit.method
    return Model(fit.coefficients,method,tuple((key,log_increments(rows,fit.coefficients,method)) for key,rows in groups(cohort).items()),tuple((key,reference(rows)) for key,rows in groups(cohort).items()))
