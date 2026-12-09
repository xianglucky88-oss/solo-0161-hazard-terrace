"""Stratified piecewise-exponential likelihood, including interval censoring.

The negative log-likelihood (NLL, minimized by Newton iteration) has two
kinds of terms:

* **linear terms**, additive over records and therefore over centres:
  person-time ``+E`` for every observed (censored or exact) segment, plus
  the event term ``-(alpha_k + X beta)`` when a segment ends in a known
  failure instant;
* **gap terms**, one per interval-censored device:
  ``h(G) = -log(1 - e^-G)`` where ``G`` is the cumulative hazard over the
  inspection interval in which the device failed.  A device's survival
  person-time up to its last working inspection is carried by its preceding
  censored segments, so the gap segment itself only adds ``h(G)``.  ``h`` is
  applied after per-centre exposure moments for the same device have been
  summed, which is what allows a device's records to be split across
  centres.

Delayed entry and time-varying covariates enter through segment clipping
in :mod:`hazardterrace.piecewise_exposure`; nothing here assumes entry at
time zero or constant covariates.

Parameter layout: baseline log-hazards ``alpha`` first, ordered by
stratum label and band, then the shared coefficients ``beta``.
"""
from dataclasses import dataclass
from math import fsum, exp, log, log1p, expm1, isfinite
from .algebra import dot
from .piecewise_exposure import layout, segment_pieces, gap_moments, clip


@dataclass(frozen=True)
class CenterSummary:
    """Everything one centre can reveal without exposing its records."""
    loss: float
    gradient: tuple
    information: tuple
    gaps: tuple  # tuple of (subject, GapMoments)


@dataclass(frozen=True)
class PiecewiseTerms:
    loss: float
    gradient: tuple
    information: tuple


def band_at(row, bands):
    """Band index containing an exact failure instant."""
    for band, begin, end in clip(row.start, row.at, bands.edges(row.stratum)):
        if begin < row.at <= end:
            return band
    raise ValueError('failure instant outside declared bands')


def _add_person_time(row, pieces, alpha, baseline_size, loss, gradient, information):
    """Accumulate the linear cumulative-hazard term ``+H = +E`` of a segment.

    Poisson-style negative log-likelihood contribution of observed
    person-time, used for censored and exact segments.  Interval-censored
    segments do not call this helper: their survival person-time up to the
    last working inspection is carried by the same device's preceding
    censored segments, and their failure interval enters only through the
    nonlinear :func:`gap_terms` transform.
    """
    for coordinate, weight in pieces:
        hazard_weight = weight * exp(alpha[coordinate])
        loss += hazard_weight
        gradient[coordinate] += hazard_weight
        information[coordinate][coordinate] += hazard_weight
        for j, feature in enumerate(row.features):
            beta_coordinate = baseline_size + j
            value = hazard_weight * feature
            gradient[beta_coordinate] += value
            information[coordinate][beta_coordinate] += value
            information[beta_coordinate][coordinate] += value
        for i, feature_i in enumerate(row.features):
            for j, feature_j in enumerate(row.features):
                information[baseline_size + i][baseline_size + j] += (
                    hazard_weight * feature_i * feature_j)
    return loss


def center_summary(cohort, bands, beta, alpha, baseline_offset, baseline_size):
    """Linear negative-log-likelihood terms and raw gap moments of a centre.

    Censored and exact segments contribute linear person-time ``+E`` (and an
    event log-hazard for exact failures).  An interval-censored segment
    contributes only the nonlinear interval term ``h(G) = -log(1 - e^-G)``,
    applied after its gap moments are merged; its survival person-time up to
    the last working inspection is carried by the preceding censored
    segments of the same device.
    """
    width = baseline_size + len(beta)
    loss = 0.0
    gradient = [0.0] * width
    information = [[0.0] * width for _ in range(width)]
    gaps = []
    for row in cohort.rows:
        pieces = segment_pieces(row, bands, baseline_offset, beta)
        if row.status == 'gap':
            gaps.append((row.subject,
                         gap_moments(row, bands, baseline_offset, baseline_size, beta)))
            continue
        loss = _add_person_time(row, pieces, alpha, baseline_size,
                                loss, gradient, information)
        if row.status == 'exact':
            coordinate = baseline_offset[row.stratum] + band_at(row, bands)
            eta = dot(beta, row.features)
            loss += -(alpha[coordinate] + eta)
            gradient[coordinate] -= 1.0
            for j, feature in enumerate(row.features):
                gradient[baseline_size + j] -= feature
    return CenterSummary(loss, tuple(gradient),
                         tuple(map(tuple, information)), tuple(gaps))


def merge_gaps(summaries):
    """Sum GapMoments across centres for each interval-censored subject."""
    merged = {}
    for summary in summaries:
        for subject, moments in summary.gaps:
            if subject not in merged:
                merged[subject] = moments
                continue
            current = merged[subject]
            if current.features != moments.features:
                raise ValueError('gap covariates differ across centres')
            slices = list(current.slices)
            for coordinate, weight in moments.slices:
                slices.append((coordinate, weight))
            merged[subject] = type(moments)(
                current.g + moments.g, tuple(slices), current.features)
    return merged


def gap_value(g):
    """NLL interval term ``h(G) = -log(1 - exp(-G))`` with derivatives.

    Returns the value and the first and second scalar derivatives with
    respect to the interval cumulative hazard ``G``.  The device's survival
    person-time up to its last working inspection is a separate linear term,
    so the gap segment contributes only ``h(G)``.
    """
    if g <= 0.0:
        if g > -1e-12:  # transient Newton step at the floating-point floor
            g = 1e-12
        else:
            raise ArithmeticError('non-positive failure-interval cumulative hazard')
    if g < 1e-4:  # -log(1-e^-G) ~ -log(G) + G/2; the -log G pole dominates
        return -log(g) + 0.5 * g, -1.0 / g + 0.5, 1.0 / (g * g)
    if g >= 50.0:  # 1-e^-G ~ 1, so h ~ exp(-G) with matching derivatives
        tiny = exp(-g)
        return -log1p(-tiny) if g < 700.0 else tiny, -tiny, tiny
    value = -log(-expm1(-g))
    e = exp(-g)  # h'(G) = -e/(1-e) < 0; h''(G) = e/(1-e)^2 > 0 (h convex)
    first = -e / (1.0 - e)
    second = e / (1.0 - e) ** 2
    return value, first, second


def gap_terms(merged, alpha, baseline_size, p):
    """Apply the nonlinear interval-censoring transform to every device.

    Each exchanged :class:`GapMoments` carries raw exposure slices
    ``(alpha coordinate, weight)``.  The chain rule multiplies every slice
    by ``exp(alpha_k)`` to recover the true cumulative hazard ``G``, its
    gradient and Hessian, then combines them with the scalar derivatives of
    the interval NLL term ``h(G) = -log(1 - e^-G)``.
    """
    width = baseline_size + p
    loss = 0.0
    gradient = [0.0] * width
    information = [[0.0] * width for _ in range(width)]
    for subject, moments in sorted(merged.items()):
        features = moments.features
        g = fsum(weight * exp(alpha[coordinate])
                 for coordinate, weight in moments.slices)
        value, scalar_first, scalar_second = gap_value(g)
        loss += value
        d_g = [0.0] * width
        d2_g = [[0.0] * width for _ in range(width)]
        for coordinate, weight in moments.slices:
            scaled = weight * exp(alpha[coordinate])
            d_g[coordinate] += scaled
            # d2G/dalpha_k^2 = the slice itself.
            d2_g[coordinate][coordinate] += scaled
            for j, feature in enumerate(features):
                beta_coordinate = baseline_size + j
                d_g[beta_coordinate] += scaled * feature
                # d2G/dalpha_k dbeta_j = dG/dbeta_j on that slice.
                d2_g[coordinate][beta_coordinate] += scaled * feature
                d2_g[beta_coordinate][coordinate] += scaled * feature
            # d2G/dbeta_i dbeta_j accumulates slice by slice (X is constant
            # within one interval-censored segment).
            for i, feature_i in enumerate(features):
                row = baseline_size + i
                for j, feature_j in enumerate(features):
                    d2_g[row][baseline_size + j] += scaled * feature_i * feature_j
        for coordinate, slope in enumerate(d_g):
            gradient[coordinate] += scalar_first * slope
        # NLL Hessian (the observed information, positive at the MLE):
        # h'' dG dG' + h' d2G with h'' > 0 and h' < 0.
        for i, slope_i in enumerate(d_g):
            if not slope_i:
                continue
            for j, slope_j in enumerate(d_g):
                if not slope_j:
                    continue
                information[i][j] += (
                    scalar_second * slope_i * slope_j
                    + scalar_first * d2_g[i][j]
                )
    return loss, tuple(gradient), tuple(map(tuple, information))


def _add_linear(summaries, width):
    loss = fsum(s.loss for s in summaries)
    gradient = tuple(fsum(s.gradient[i] for s in summaries) for i in range(width))
    information = tuple(
        tuple(fsum(s.information[i][j] for s in summaries) for j in range(width))
        for i in range(width))
    return loss, gradient, information


def federated_evaluate(summaries, alpha, beta, ridge=0.0):
    """Combine centre summaries into one penalized PiecewiseTerms object."""
    baseline_size = len(alpha)
    width = baseline_size + len(beta)
    linear_loss, linear_gradient, linear_information = _add_linear(summaries, width)
    merged = merge_gaps(summaries)
    gap_loss, gap_gradient, gap_information = gap_terms(
        merged, alpha, baseline_size, len(beta))
    loss = linear_loss + gap_loss
    gradient = [a + b for a, b in zip(linear_gradient, gap_gradient)]
    information = [
        [a + b for a, b in zip(row_a, row_b)]
        for row_a, row_b in zip(linear_information, gap_information)]
    if ridge:
        loss += 0.5 * ridge * fsum(x * x for x in beta)
        for j, value in enumerate(beta):
            gradient[baseline_size + j] += ridge * value
            information[baseline_size + j][baseline_size + j] += ridge
    return PiecewiseTerms(loss, tuple(gradient), tuple(map(tuple, information)))


def evaluate(cohort, bands, beta, alpha, ridge=0.0, baseline_offset=None):
    """Centralized negative log-likelihood from one assembled cohort."""
    if baseline_offset is None:
        baseline_offset, _ = layout(bands)
    baseline_size = bands.total_baseline_parameters
    if len(alpha) != baseline_size or len(beta) != cohort.dimension:
        raise ValueError('parameter dimension does not match the cohort')
    if not all(map(isfinite, beta)) or not all(map(isfinite, alpha)) or ridge < 0:
        raise ValueError('invalid parameters')
    summary = center_summary(cohort, bands, beta, alpha,
                             baseline_offset, baseline_size)
    return federated_evaluate((summary,), alpha, beta, ridge)
