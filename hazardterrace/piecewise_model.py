"""Publish fitted piecewise baseline hazards and predict survival."""
from dataclasses import dataclass
from math import exp
from .algebra import dot
from .piecewise_exposure import layout


@dataclass(frozen=True)
class PiecewiseModel:
    beta: tuple
    bands: tuple  # (stratum, interior cuts)
    hazards: tuple  # (stratum, tuple of constant baseline hazards per band)

    def _table(self, stratum):
        cuts = dict(self.bands)[stratum]
        hazards = dict(self.hazards)[stratum]
        edges = (0.0,) + cuts + (float('inf'),)
        return tuple(zip(edges[:-1], edges[1:], hazards))

    def cumulative_baseline(self, stratum, entry, time):
        if time < entry:
            raise ValueError('query before entry')
        total = 0.0
        for left, right, hazard in self._table(stratum):
            begin = max(entry, left)
            end = min(time, right)
            if begin < end:
                total += hazard * (end - begin)
        return total

    def survival(self, stratum, features, entry, time):
        if stratum not in dict(self.bands):
            raise ValueError('unknown stratum')
        if time < entry:
            raise ValueError('query before entry')
        risk = exp(dot(self.beta, features))
        return exp(-self.cumulative_baseline(stratum, entry, time) * risk)


def publish_piecewise(fit, bands):
    """Bind fitted coefficients and per-band hazards to the band layout."""
    baseline_offset, order = layout(bands)
    hazards = {}
    for stratum, cuts in bands.cuts:
        offset = baseline_offset[stratum]
        hazards[stratum] = tuple(
            exp(fit.alpha[offset + band]) for band in range(len(cuts) + 1))
    return PiecewiseModel(
        tuple(fit.beta),
        bands.cuts,
        tuple(sorted(hazards.items())))
