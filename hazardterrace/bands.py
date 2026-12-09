"""Per-stratum time bands over which the baseline hazard is constant."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PiecewiseBands:
    cuts: tuple  # tuple of (stratum, sorted interior cut points)

    def __post_init__(self):
        cleaned = []
        seen = set()
        for stratum, values in self.cuts:
            if not stratum:
                raise ValueError('missing stratum label')
            if stratum in seen:
                raise ValueError('duplicate stratum bands')
            seen.add(stratum)
            points = tuple(float(x) for x in values)
            if any(not isfinite(x) or x <= 0 for x in points):
                raise ValueError('cut points must be positive and finite')
            if any(a >= b for a, b in zip(points, points[1:])):
                raise ValueError('cut points must be strictly ordered')
            cleaned.append((stratum, points))
        if not cleaned:
            raise ValueError('no bands defined')
        object.__setattr__(self, 'cuts', tuple(sorted(cleaned)))

    @property
    def strata(self):
        return tuple(stratum for stratum, _ in self.cuts)

    def band_count(self, stratum):
        return len(dict(self.cuts)[stratum]) + 1

    @property
    def total_baseline_parameters(self):
        return sum(len(points) + 1 for _, points in self.cuts)

    def edges(self, stratum):
        """Return (left edge, right edge) of every band."""
        points = dict(self.cuts)[stratum]
        bounds = (0.0,) + points + (float('inf'),)
        return tuple(zip(bounds[:-1], bounds[1:]))


def uniform_bands(strata, cuts):
    """Apply the same interior cut points to every stratum."""
    return PiecewiseBands(tuple((stratum, tuple(cuts)) for stratum in strata))
