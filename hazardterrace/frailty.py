"""Shared multiplicative risk factors with a gamma distribution."""
from dataclasses import dataclass
from math import exp, isfinite, log

@dataclass(frozen=True)
class GammaFrailty:
    """A gamma-distributed hazard multiplier shared by one production batch.

    The distribution is parameterised by shape and rate.  When rate is omitted
    it equals shape, so the multiplier has mean one and variance 1/shape, the
    usual normalised frailty convention.  A multiplier value z scales the
    published hazard of every device in the batch by z.
    """
    shape: float
    rate: float | None = None
    def __post_init__(self):
        rate = self.shape if self.rate is None else self.rate
        if (not isfinite(self.shape) or not isfinite(rate)
                or self.shape <= 0 or rate <= 0):
            raise ValueError('invalid gamma frailty')
        object.__setattr__(self, 'rate', float(rate))
        object.__setattr__(self, 'shape', float(self.shape))
    @property
    def mean(self): return self.shape / self.rate
    @property
    def variance(self): return self.shape / (self.rate * self.rate)
    @property
    def scale(self): return 1.0 / self.rate
    @classmethod
    def from_mean_variance(cls, mean, variance):
        """Build a gamma multiplier with the requested mean and variance."""
        if (not isfinite(mean) or not isfinite(variance)
                or mean <= 0 or variance <= 0):
            raise ValueError('invalid gamma moments')
        return cls(mean * mean / variance, mean / variance)
    def laplace(self, argument):
        """Return E[exp(-argument * Z)] for a prior gamma multiplier Z."""
        if not isfinite(argument) or argument < 0:
            raise ValueError('invalid laplace argument')
        return _power(self.rate, self.rate + argument, self.shape)
    def posterior_laplace(self, past, argument):
        """Return E[exp(-argument * Z)] after observing cumulative hazard past.

        The observation is that all devices in the batch survived an exposure
        whose gamma-scaled cumulative hazard totals ``past``.  The posterior is
        gamma with the same shape and rate increased by ``past``.
        """
        if (not isfinite(past) or not isfinite(argument)
                or past < 0 or argument < 0):
            raise ValueError('invalid frailty exposure')
        return _power(self.rate + past, self.rate + past + argument, self.shape)

def _power(numerator, denominator, exponent):
    """Compute (numerator/denominator)**exponent in log space."""
    if numerator <= 0 or denominator <= 0 or exponent <= 0:
        raise ValueError('invalid gamma power')
    if numerator == denominator:
        return 1.0
    return exp(exponent * (log(numerator) - log(denominator)))

def as_frailty(value):
    """Accept a GammaFrailty, a shape, or a (shape, rate) pair."""
    if isinstance(value, GammaFrailty):
        return value
    if isinstance(value, (int, float)):
        return GammaFrailty(value)
    try:
        fields = tuple(value)
    except TypeError:
        raise ValueError('invalid frailty specification') from None
    if not fields or len(fields) > 2:
        raise ValueError('invalid frailty specification')
    return GammaFrailty(*fields)
