"""Newton fitting for the piecewise-exponential device cohort.

The same iteration drives both the centralized and the federated fit: the
only difference is whether each round's :class:`PiecewiseTerms` come from
one assembled cohort or from centre summaries merged by the coordinator.
A baseline band whose hazard is not identified by any failure information
(neither an exact event nor an interval-censored slice) is pinned to a
finite value and excluded from the Newton system.
"""
from dataclasses import dataclass
from math import fsum, log, isfinite
from .piecewise_exposure import layout, segment_pieces
from .piecewise_likelihood import (
    band_at, center_summary, federated_evaluate, evaluate)
from .solve import solve


@dataclass(frozen=True)
class PiecewiseFit:
    beta: tuple
    alpha: tuple
    loss: float
    iterations: int
    converged: bool
    history: tuple
    inactive: tuple


def _empty_exposure(size):
    return [0.0] * size, [0.0] * size, [False] * size


def _accumulate_exposure(rows, bands, baseline_offset, dimension):
    """Person-time, exact-event counts and gap coverage for one set of rows."""
    size = bands.total_baseline_parameters
    exposure, events, gap_covered = _empty_exposure(size)
    beta_zero = tuple(0.0 for _ in range(dimension))
    for row in rows:
        if row.status == 'gap':
            for coordinate, _ in segment_pieces(row, bands, baseline_offset, beta_zero):
                gap_covered[coordinate] = True
            continue
        for coordinate, weight in segment_pieces(row, bands, baseline_offset, beta_zero):
            exposure[coordinate] += weight
        if row.status == 'exact':
            coordinate = baseline_offset[row.stratum] + band_at(row, bands)
            events[coordinate] += 1.0
    return exposure, events, gap_covered


def _band_exposure(cohort, bands, baseline_offset):
    """Person-time, exact-event counts and gap coverage per baseline band."""
    return _accumulate_exposure(cohort.rows, bands, baseline_offset, cohort.dimension)


def _alpha_from_exposure(exposure, events, gap_covered):
    size = len(exposure)
    values = [0.0] * size
    inactive = []
    for k in range(size):
        identified = events[k] > 0 or gap_covered[k]
        if not identified:
            values[k] = log(1.0 / (exposure[k] + 1.0)) if exposure[k] > 0 else -10.0
            inactive.append(k)
        elif exposure[k] > 0 and events[k] > 0:
            values[k] = log(events[k] / exposure[k])
        elif exposure[k] > 0:
            values[k] = log(1.0 / (exposure[k] + 1.0))
        else:
            values[k] = -log(max(fsum(exposure), 1.0) + 1.0)
    return tuple(values), tuple(inactive)


def initial_alpha(cohort, bands, baseline_offset):
    """Event-count / person-time starts per band, with a finite fallback.

    A band carrying person-time but no failure information (neither an exact
    event nor an interval-censored slice) has a likelihood that only pushes
    its hazard toward zero, so it is pinned to a finite value and excluded
    from the Newton system rather than allowed to diverge.
    """
    return _alpha_from_exposure(*_band_exposure(cohort, bands, baseline_offset))


def _active_information(terms, inactive):
    keep = [i for i in range(len(terms.gradient)) if i not in inactive]
    matrix = tuple(tuple(terms.information[i][j] for j in keep) for i in keep)
    rhs = tuple(-terms.gradient[i] for i in keep)
    return keep, matrix, rhs


def _newton_step(terms, inactive, damping):
    keep, matrix, rhs = _active_information(terms, inactive)
    if damping:
        matrix = tuple(tuple(value + (damping if i == j else 0.0)
                             for j, value in enumerate(row))
                       for i, row in enumerate(matrix))
    direction = solve(matrix, rhs)
    full = [0.0] * len(terms.gradient)
    for coordinate, value in zip(keep, direction):
        full[coordinate] = value
    return tuple(full)


def _armijo(objective, terms, beta, alpha, step, inactive):
    slope = fsum(g * d for g, d in zip(terms.gradient, step))
    if slope >= 0:
        return None
    scale = 1.0
    for _ in range(40):
        candidate_beta = tuple(x + scale * d for x, d in zip(beta, step[len(alpha):]))
        candidate_alpha = tuple(
            x if k in inactive else x + scale * d
            for k, (x, d) in enumerate(zip(alpha, step)))
        candidate = objective(candidate_beta, candidate_alpha)
        if candidate.loss <= terms.loss + 1e-4 * scale * slope:
            return candidate_beta, candidate_alpha, candidate, scale
        scale *= 0.5
    return None


def fit_piecewise(cohort, bands, ridge=0.1, max_iter=60, tolerance=1e-8):
    """Fit from one assembled device cohort."""
    if not isinstance(max_iter, int) or max_iter < 0 or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError('invalid iteration controls')
    baseline_offset, _ = layout(bands)
    alpha, inactive = initial_alpha(cohort, bands, baseline_offset)
    beta = tuple(0.0 for _ in range(cohort.dimension))
    terms = evaluate(cohort, bands, beta, alpha, ridge, baseline_offset)
    history = [terms.loss]
    return _iterate(
        lambda b, a: evaluate(cohort, bands, b, a, ridge, baseline_offset),
        beta, alpha, terms, inactive, max_iter, tolerance, history)


def fit_federated(shards, bands, ridge=0.1, max_iter=60, tolerance=1e-8):
    """Fit from centre-owned shards; records never leave their centre."""
    if not shards:
        raise ValueError('no centre shards')
    baseline_offset, _ = layout(bands)
    baseline_size = bands.total_baseline_parameters
    exposure, events, gap_covered = _empty_exposure(baseline_size)
    for shard in shards:
        shard_exposure, shard_events, shard_gaps = _accumulate_exposure(
            shard.rows, bands, baseline_offset, shard.dimension)
        for k in range(baseline_size):
            exposure[k] += shard_exposure[k]
            events[k] += shard_events[k]
            gap_covered[k] = gap_covered[k] or shard_gaps[k]
    alpha, inactive = _alpha_from_exposure(exposure, events, gap_covered)
    beta = tuple(0.0 for _ in range(shards[0].dimension))

    def objective(candidate_beta, candidate_alpha):
        summaries = tuple(
            center_summary(shard, bands, candidate_beta, candidate_alpha,
                           baseline_offset, baseline_size)
            for shard in shards)
        return federated_evaluate(summaries, candidate_alpha, candidate_beta, ridge)

    terms = objective(beta, alpha)
    history = [terms.loss]
    return _iterate(objective, beta, alpha, terms, inactive,
                    max_iter, tolerance, history)


def _iterate(objective, beta, alpha, terms, inactive, max_iter, tolerance, history):
    inactive_set = set(inactive)

    def active_gradient(current):
        return max(abs(g) for k, g in enumerate(current.gradient)
                   if k not in inactive_set)

    for _ in range(max_iter):
        if active_gradient(terms) <= tolerance:
            break
        step = None
        for damping in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
            try:
                step = _newton_step(terms, inactive, damping)
            except ArithmeticError:
                continue
            accepted = _armijo(objective, terms, beta, alpha, step, inactive)
            if accepted is not None:
                beta, alpha, terms, _ = accepted
                history.append(terms.loss)
                break
        else:
            break
    converged = active_gradient(terms) <= tolerance
    return PiecewiseFit(beta, alpha, terms.loss, len(history) - 1,
                        converged, tuple(history), inactive)
