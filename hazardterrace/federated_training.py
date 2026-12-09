"""Damped Newton training driven by a :class:`Coordinator` instead of a cohort.

The iteration rule is copied one-to-one from :mod:`hazardterrace.training`
(shared-ridge information, damped direction, Armijo decrease), so the federated
walk visits exactly the same iterates as a pooled fit whenever both start from
the same initial coefficients.
"""
from dataclasses import dataclass
from math import isfinite
from .step import direction
from .algebra import dot, axpy


@dataclass(frozen=True)
class FederatedFit:
    coefficients: tuple
    objective: float
    iterations: int
    converged: bool
    history: tuple
    method: str


def _line_search(coordinator, beta, terms, step):
    slope = dot(terms.gradient, step)
    alpha = 1.0
    if slope >= 0:
        return None
    for _ in range(30):
        candidate = tuple(axpy(beta, step, alpha))
        result, _ = coordinator.evaluate(candidate)
        if result.loss <= terms.loss + 1e-4 * alpha * slope:
            return candidate, result, alpha
        alpha *= 0.5
    return None


def fit_federated(coordinator, initial=None, max_iter=60, tolerance=1e-8):
    if not isinstance(max_iter, int) or max_iter < 0 \
            or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError('invalid iteration controls')
    n = coordinator.dimension
    beta = tuple(initial if initial is not None else [0.0] * n)
    terms, _ = coordinator.evaluate(beta)
    trace = [terms.loss]
    for _ in range(max_iter):
        if max(map(abs, terms.gradient)) <= tolerance:
            break
        accepted = _line_search(coordinator, beta, terms, direction(terms))
        if accepted is None:
            break
        beta, terms, _alpha = accepted
        trace.append(terms.loss)
    return FederatedFit(
        beta, terms.loss, len(trace) - 1,
        max(map(abs, terms.gradient)) <= tolerance,
        tuple(trace), coordinator.method)
