"""Piecewise-exponential exposure and interval-censoring moments.

Every follow-up segment is clipped against the baseline bands of its
stratum.  On each clipped slice the baseline hazard is constant, so the
cumulative hazard is a sum of ``hazard * length * exp(X beta)`` terms.

Parameter layout used everywhere: baseline log-hazards ``alpha`` first,
ordered by stratum label and band, then the shared coefficients ``beta``.

Linear (fully observed) contributions are additive across centres and
subjects.  An interval-censored terminal segment instead contributes the
log-probability of failing inside the interval, ``f(G) = log(1 - e^-G)``,
whose nonlinear function is applied *after* all centres have summed that
device's cumulative hazard.  Centres therefore exchange raw exposure
moments (:class:`GapMoments`), never individual records.
"""
from dataclasses import dataclass
from math import exp, fsum
from .algebra import dot


def clip(start, stop, edges):
    """Yield ``(band index, left, right)`` overlaps with a segment."""
    for index, (left, right) in enumerate(edges):
        begin = max(start, left)
        end = min(stop, right)
        if begin < end:
            yield index, begin, end


def layout(bands):
    """Map each stratum to its first baseline parameter coordinate."""
    offset = {}
    coordinate = 0
    order = []
    for stratum, points in bands.cuts:
        offset[stratum] = coordinate
        for band in range(len(points) + 1):
            order.append((stratum, band))
            coordinate += 1
    return offset, tuple(order)


def segment_pieces(row, bands, baseline_offset, beta):
    """Materialize ``(alpha coordinate, raw exposure weight)`` slices.

    The raw weight is ``length * exp(X beta)``; the baseline factor
    ``exp(alpha_k)`` is multiplied in when the hazard is evaluated.
    """
    eta = dot(beta, row.features)
    base = baseline_offset[row.stratum]
    pieces = []
    for band, begin, end in clip(row.start, row.stop, bands.edges(row.stratum)):
        pieces.append((base + band, (end - begin) * exp(eta)))
    return tuple(pieces)


@dataclass(frozen=True)
class GapMoments:
    """Exposure-scale cumulative-hazard moments for one failure interval.

    ``g`` is the raw sum ``sum weight`` (the alpha factors are applied at
    evaluation time), ``slices`` records every ``(alpha coordinate, raw
    weight)`` term so the coordinator can rebuild alpha-scaled chain-rule
    quantities, and ``features`` is the covariate vector used by the
    interval-censored segment (constant on that segment by construction).
    """
    g: float
    slices: tuple
    features: tuple


def gap_moments(row, bands, baseline_offset, baseline_size, beta):
    """Build local :class:`GapMoments` for one interval-censored segment."""
    pieces = segment_pieces(row, bands, baseline_offset, beta)
    g = fsum(weight for _, weight in pieces)
    return GapMoments(g, pieces, tuple(row.features))
