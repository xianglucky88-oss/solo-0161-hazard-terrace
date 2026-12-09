"""Bind shared coefficients to the exact per-stratum fitted baseline."""
from dataclasses import dataclass
from .strata import groups
from .baseline import log_increments
from .survival import conditional_survival
@dataclass(frozen=True)
class Model:
    coefficients: tuple
    method: str
    baselines: tuple
    def survival(self,stratum,features,entry,time):
        table=dict(self.baselines)
        if stratum not in table: raise ValueError('unknown stratum')
        return conditional_survival(table[stratum],self.coefficients,features,entry,time)
    def increments(self,stratum):
        """Return the published log hazard increments for a stratum."""
        table=dict(self.baselines)
        if stratum not in table: raise ValueError('unknown stratum')
        return table[stratum]
def publish(cohort,fit,method=None):
    if method is not None and method != fit.method:
        raise ValueError('publication tie rule differs from fitted objective')
    method = fit.method
    return Model(fit.coefficients,method,tuple((key,log_increments(rows,fit.coefficients,method)) for key,rows in groups(cohort).items()))

