"""Immutable start-stop cohort observations and validation."""
from dataclasses import dataclass
from math import isfinite
@dataclass(frozen=True)
class Observation:
    subject: str
    stratum: str
    start: float
    stop: float
    event: bool
    features: tuple[float, ...]
    def __post_init__(self):
        object.__setattr__(self, "features", tuple(self.features))
        if not self.subject or not self.stratum or not isfinite(self.start) or not isfinite(self.stop) or self.start >= self.stop:
            raise ValueError('invalid follow-up interval')
        if not self.features or not all(map(isfinite, self.features)):
            raise ValueError('invalid covariates')
        if type(self.event) is not bool: raise ValueError('event must be Boolean')

