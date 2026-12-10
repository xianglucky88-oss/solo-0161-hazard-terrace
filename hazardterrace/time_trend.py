"""Signed, subject-clustered score test for a marker's time-varying effect.

The reference model is the unpenalized stratified constant-effect Cox model
fitted to the same follow-up batch.  For designated marker ``k`` and a given
time trend ``g(t, row)`` the alternative adds the score covariate

    z(t, row) = feature[k](row) * g(t, row)

to the constant linear predictor.  Risk sets and tied event denominators use
the same stratified Efron convention as the rest of the library.

The returned signed statistic is the trend score divided by a subject-cluster
robust standard error.  The cluster influence for the trend score is projected
through the constant-coefficient information matrix, so estimation of all
constant coefficients from this batch is accounted for.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import erfc, exp, fsum, isfinite, log, log1p, sqrt
import inspect
from typing import Any, Callable

from .cohort import Cohort
from .events import failures
from .membership import at_risk
from .records import Observation
from .risk import predictors, risk_moments
from .solve import solve
from .ties import denominators
from .training import fit

__all__ = (
    "TimeTrendResult",
    "time_trend_score",
    "time_trend_statistic",
    "time_trend_test",
    "time_trend_diagnostic",
    "signed_time_trend_statistic",
    "sharded_time_trend_score",
    "as_cohort",
)

TimeTrend = Callable[..., float]


@dataclass(frozen=True)
class TimeTrendResult:
    """Result of a signed time-trend score diagnostic.

    ``statistic`` is the standardized signed score.  It is ``None`` when the
    batch does not contain enough independent information to estimate it.
    """

    estimable: bool
    statistic: float | None
    score: float | None
    adjusted_score: float | None
    robust_variance: float | None
    robust_standard_error: float | None
    model_efficient_information: float | None
    projection: tuple[float, ...] | None
    cluster_count: int
    event_group_count: int
    event_count: int
    marker: int
    method: str
    trend: str
    reason: str | None = None
    beta: tuple[float, ...] | None = None
    cluster_adjusted_scores: tuple[tuple[str, float], ...] = ()
    p_value_two_sided: float | None = None


def _iter_observations(data: Any) -> tuple[Observation, ...]:
    """Return observations from a cohort, one observation, or center shards."""
    if isinstance(data, Cohort):
        return data.rows
    if isinstance(data, Observation):
        return (data,)
    if isinstance(data, Mapping):
        rows: list[Observation] = []
        for shard in data.values():
            rows.extend(_iter_observations(shard))
        return tuple(rows)
    if isinstance(data, (str, bytes, bytearray)):
        raise TypeError("cohort must be a Cohort, Observation, or center shard collection")
    if isinstance(data, Iterable):
        rows = []
        for shard in data:
            rows.extend(_iter_observations(shard))
        return tuple(rows)
    raise TypeError("cohort must be a Cohort, Observation, or center shard collection")


def as_cohort(data: Any) -> Cohort:
    """Normalize centralized or center-sharded follow-up into one cohort."""
    rows = _iter_observations(data)
    if not rows:
        raise ValueError("empty follow-up batch")
    return Cohort(rows)


def _event_times(rows: Sequence[Observation]) -> list[float]:
    by_stratum: dict[str, list[Observation]] = {}
    for row in rows:
        by_stratum.setdefault(row.stratum, []).append(row)
    times = {
        time
        for stratum_rows in by_stratum.values()
        for time, _tied in failures(tuple(stratum_rows))
    }
    return sorted(times)


def _resolve_trend(
    trend: TimeTrend | str | Mapping[Any, float] | Sequence[Any],
    event_times: Sequence[float],
) -> tuple[Callable[[float, Observation], float], str]:
    """Resolve a trend specification to ``g(event_time, observation)``."""
    if trend is None:
        trend = "linear"

    if callable(trend):
        try:
            signature = inspect.signature(trend)
            parameters = [
                parameter
                for parameter in signature.parameters.values()
                if parameter.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            arity = len(parameters)
        except (TypeError, ValueError):
            arity = 1

        name = getattr(trend, "__name__", "callable")
        if arity >= 2:
            def trend_value(time: float, row: Observation, _fn: TimeTrend = trend) -> float:
                return float(_fn(time, row))
        else:
            def trend_value(time: float, row: Observation, _fn: TimeTrend = trend) -> float:
                return float(_fn(time))
        return trend_value, str(name)

    if isinstance(trend, str):
        key = trend.strip().lower().replace("-", "_")
        if key in ("linear", "time", "t", "absolute_time"):
            return (lambda time, row: float(time)), "linear"
        if key in ("log", "log_time"):
            return (lambda time, row: log(time)), "log"
        if key in ("log1p", "log_plus_one"):
            return (lambda time, row: log1p(time)), "log1p"
        if key in ("elapsed", "since_entry", "duration", "follow_up_time"):
            return (lambda time, row: time - row.start), "elapsed"
        if key == "rank":
            ranks = {time: index + 1 for index, time in enumerate(event_times)}
            return (lambda time, row, _ranks=ranks: float(_ranks[time])), "rank"
        raise ValueError(f"unknown time trend: {trend!r}")

    if isinstance(trend, Mapping):
        mapping = {float(key): float(value) for key, value in trend.items()}

        def mapped_trend(time: float, row: Observation, _mapping: Mapping[float, float] = mapping) -> float:
            try:
                return _mapping[float(time)]
            except KeyError as exc:
                raise ValueError(f"trend has no value for event time {time!r}") from exc

        return mapped_trend, "mapping"

    if isinstance(trend, Sequence):
        values = tuple(trend)
        if len(values) == len(event_times) and all(isinstance(value, (int, float)) for value in values):
            mapping = dict(zip(event_times, (float(value) for value in values)))
            return (
                lambda time, row, _mapping=mapping: _mapping[time],
                "sequence",
            )
        pairs = []
        for item in values:
            if isinstance(item, Sequence) and not isinstance(item, str) and len(item) == 2:
                pairs.append((float(item[0]), float(item[1])))
            else:
                raise ValueError("trend sequence must be numeric values aligned with event times or (time, value) pairs")
        mapping = dict(pairs)
        return (
            lambda time, row, _mapping=mapping: _mapping[float(time)],
            "pairs",
        )

    raise TypeError("trend must be a callable, preset name, mapping, or sequence")


@dataclass
class _Accumulation:
    subjects: tuple[str, ...]
    beta_scores: dict[str, list[float]]
    trend_scores: dict[str, float]
    information: list[list[float]]
    cross_information: list[float]
    theta_information: float
    total_beta_score: tuple[float, ...]
    total_trend_score: float
    event_group_count: int
    event_count: int


def _accumulate(
    rows: Sequence[Observation],
    beta: Sequence[float],
    marker: int,
    trend_value: Callable[[float, Observation], float],
    method: str,
) -> _Accumulation:
    """Accumulate Efron score, information, and subject-cluster scores."""
    dimension = len(beta)
    by_stratum: dict[str, list[Observation]] = {}
    for row in rows:
        by_stratum.setdefault(row.stratum, []).append(row)

    subjects = tuple(sorted({row.subject for row in rows}))
    beta_scores = {subject: [0.0] * dimension for subject in subjects}
    trend_scores = {subject: 0.0 for subject in subjects}
    information = [[0.0] * dimension for _ in range(dimension)]
    cross_information = [0.0] * dimension
    theta_information = 0.0
    event_group_count = 0
    event_count = 0

    for stratum in sorted(by_stratum):
        stratum_rows = tuple(
            sorted(by_stratum[stratum], key=lambda row: (row.stop, row.start, row.subject))
        )
        scores = predictors(stratum_rows, beta)

        for time, tied in failures(stratum_rows):
            event_group_count += 1
            event_count += len(tied)
            tied_count = len(tied)
            offset, risk_moment, event_moment = risk_moments(
                stratum_rows, tied, time, scores
            )
            failed = set(tied)
            active = at_risk(stratum_rows, time)

            # Event contributions to the log-likelihood score.
            for row in tied:
                z = row.features[marker] * trend_value(time, row)
                subject_beta = beta_scores[row.subject]
                for coordinate, value in enumerate(row.features):
                    subject_beta[coordinate] += value
                trend_scores[row.subject] += z

            for denominator_step, moments in enumerate(
                denominators(risk_moment, event_moment, tied_count, method)
            ):
                mean = [value / moments.mass for value in moments.first]
                efron_fraction = (
                    denominator_step / tied_count if method == "efron" else 0.0
                )

                z_weighted_sum = 0.0
                z_covariate_sum = [0.0] * dimension
                z_square_sum = 0.0

                for row in active:
                    weight = exp(scores[row] - offset)
                    if row in failed:
                        weight *= 1.0 - efron_fraction
                    share = weight / moments.mass

                    z = row.features[marker] * trend_value(time, row)
                    z_weighted_sum += weight * z
                    z_square_sum += weight * z * z
                    for coordinate, value in enumerate(row.features):
                        z_covariate_sum[coordinate] += weight * z * value
                        beta_scores[row.subject][coordinate] -= share * value
                    trend_scores[row.subject] -= share * z

                mean_z = z_weighted_sum / moments.mass
                for i in range(dimension):
                    for j in range(dimension):
                        information[i][j] += (
                            moments.second[i][j] / moments.mass - mean[i] * mean[j]
                        )
                    cross_information[i] += (
                        z_covariate_sum[i] / moments.mass - mean_z * mean[i]
                    )
                theta_information += (
                    z_square_sum / moments.mass - mean_z * mean_z
                )

    total_beta_score = tuple(
        fsum(beta_scores[subject][coordinate] for subject in subjects)
        for coordinate in range(dimension)
    )
    total_trend_score = fsum(trend_scores[subject] for subject in subjects)

    return _Accumulation(
        subjects=subjects,
        beta_scores=beta_scores,
        trend_scores=trend_scores,
        information=information,
        cross_information=cross_information,
        theta_information=theta_information,
        total_beta_score=total_beta_score,
        total_trend_score=total_trend_score,
        event_group_count=event_group_count,
        event_count=event_count,
    )


def _not_estimable(
    *,
    reason: str,
    marker: int,
    method: str,
    trend: str,
    cluster_count: int,
    event_group_count: int,
    event_count: int,
    beta: tuple[float, ...] | None,
) -> TimeTrendResult:
    return TimeTrendResult(
        estimable=False,
        statistic=None,
        score=None,
        adjusted_score=None,
        robust_variance=None,
        robust_standard_error=None,
        model_efficient_information=None,
        projection=None,
        cluster_count=cluster_count,
        event_group_count=event_group_count,
        event_count=event_count,
        marker=marker,
        method=method,
        trend=trend,
        reason=reason,
        beta=beta,
    )


def _build_result(
    accumulation: _Accumulation,
    *,
    marker: int,
    method: str,
    trend_name: str,
    beta: tuple[float, ...],
    minimum_clusters: int,
    finite_sample_correction: bool,
) -> TimeTrendResult:
    cluster_count = len(accumulation.subjects)
    base_kwargs = dict(
        marker=marker,
        method=method,
        trend=trend_name,
        cluster_count=cluster_count,
        event_group_count=accumulation.event_group_count,
        event_count=accumulation.event_count,
        beta=beta,
    )

    if accumulation.event_group_count == 0:
        return _not_estimable(reason="no_event_times", **base_kwargs)

    if cluster_count < minimum_clusters:
        return _not_estimable(
            reason=f"fewer_than_{minimum_clusters}_subject_clusters", **base_kwargs
        )

    try:
        projection = tuple(
            solve(accumulation.information, accumulation.cross_information)
        )
    except ArithmeticError:
        return _not_estimable(
            reason="constant_coefficient_information_singular", **base_kwargs
        )

    efficient_information = accumulation.theta_information - fsum(
        cross * coefficient
        for cross, coefficient in zip(accumulation.cross_information, projection)
    )
    information_scale = max(
        1.0,
        abs(accumulation.theta_information),
        fsum(
            abs(cross) * abs(coefficient)
            for cross, coefficient in zip(
                accumulation.cross_information, projection
            )
        ),
    )

    adjusted_scores: list[float] = []
    for subject in accumulation.subjects:
        beta_score = accumulation.beta_scores[subject]
        projected_nuisance_score = fsum(
            coefficient * value
            for coefficient, value in zip(projection, beta_score)
        )
        adjusted_scores.append(
            accumulation.trend_scores[subject] - projected_nuisance_score
        )

    robust_variance = fsum(value * value for value in adjusted_scores)
    if finite_sample_correction and cluster_count > 1:
        robust_variance *= cluster_count / (cluster_count - 1)

    # A constant trend is exactly the designated marker column already in
    # the null model.  Tiny negative/positive Schur complements from floating
    # point arithmetic must not turn that rank deficiency into a large z.
    if (
        not isfinite(efficient_information)
        or efficient_information <= 1e-12 * information_scale
    ):
        return _not_estimable(
            reason="trend_not_identifiable_after_constant_coefficients",
            **base_kwargs,
        )

    if not isfinite(robust_variance) or robust_variance <= 0.0:
        return _not_estimable(
            reason="zero_subject_robust_variance", **base_kwargs
        )

    robust_standard_error = sqrt(robust_variance)
    adjusted_score = fsum(adjusted_scores)
    # At the unpenalized null MLE the total constant-coefficient score is
    # zero, so this equals the ordinary trend score up to round-off.
    statistic = accumulation.total_trend_score / robust_standard_error
    p_value = erfc(abs(statistic) / sqrt(2.0))
    return TimeTrendResult(
        estimable=True,
        statistic=statistic,
        score=accumulation.total_trend_score,
        adjusted_score=adjusted_score,
        robust_variance=robust_variance,
        robust_standard_error=robust_standard_error,
        model_efficient_information=efficient_information,
        projection=projection,
        cluster_count=cluster_count,
        event_group_count=accumulation.event_group_count,
        event_count=accumulation.event_count,
        marker=marker,
        method=method,
        trend=trend_name,
        reason=None,
        beta=beta,
        cluster_adjusted_scores=tuple(
            zip(accumulation.subjects, (float(value) for value in adjusted_scores))
        ),
        p_value_two_sided=p_value,
    )


def time_trend_score(
    data: Any,
    marker: int = 0,
    trend: TimeTrend | str | Mapping[Any, float] | Sequence[Any] = "linear",
    *,
    method: str = "efron",
    beta: Sequence[float] | None = None,
    fit_tolerance: float = 1e-12,
    max_iterations: int = 200,
    minimum_clusters: int = 1,
    finite_sample_correction: bool = False,
) -> TimeTrendResult:
    """Compute the signed subject-robust time-trend score statistic.

    Parameters
    ----------
    data:
        A :class:`Cohort`, an iterable of :class:`Observation`, a mapping from
        center names to center cohorts/rows, or a sequence of center shards.
        Subject IDs are pooled across centers for cluster-robust variance.
    marker:
        Integer coordinate of the specified marker in ``Observation.features``.
    trend:
        ``"linear"`` (event time), ``"log"``, ``"log1p"``, ``"elapsed"``
        (event time minus interval start), a callable ``f(time)`` or
        ``f(time, row)``, a mapping of event times to values, or numeric
        values aligned with the sorted unique event times.
    method:
        Tie convention.  The requested diagnostic uses Efron by default.
    beta:
        Optional constant-model coefficients.  When omitted, an unpenalized
        constant-effect model is fitted to this same batch.
    """
    cohort = as_cohort(data)
    if type(marker) is not int:
        raise TypeError("marker must be an integer feature coordinate")
    if not 0 <= marker < cohort.dimension:
        raise ValueError("marker coordinate outside feature dimension")
    if method not in ("efron", "breslow"):
        raise ValueError("unknown tie convention")
    if not isinstance(minimum_clusters, int) or minimum_clusters < 1:
        raise ValueError("minimum_clusters must be a positive integer")

    event_times = _event_times(cohort.rows)
    trend_value, trend_name = _resolve_trend(trend, event_times)

    if beta is None:
        fitted = fit(
            cohort,
            method=method,
            ridge=0.0,
            max_iter=max_iterations,
            tolerance=fit_tolerance,
        )
        if not fitted.converged:
            return _not_estimable(
                reason="unpenalized_constant_model_not_converged",
                marker=marker,
                method=method,
                trend=trend_name,
                cluster_count=len({row.subject for row in cohort.rows}),
                event_group_count=len(event_times),
                event_count=sum(1 for row in cohort.rows if row.event),
                beta=tuple(fitted.coefficients),
            )
        beta_tuple = tuple(fitted.coefficients)
    else:
        beta_tuple = tuple(beta)
        if len(beta_tuple) != cohort.dimension or not all(
            isfinite(value) for value in beta_tuple
        ):
            raise ValueError("invalid reference coefficients")

    accumulation = _accumulate(
        cohort.rows, beta_tuple, marker, trend_value, method
    )
    return _build_result(
        accumulation,
        marker=marker,
        method=method,
        trend_name=trend_name,
        beta=beta_tuple,
        minimum_clusters=minimum_clusters,
        finite_sample_correction=finite_sample_correction,
    )


# Descriptive aliases for callers that prefer the statistic-centric name.
time_trend_statistic = time_trend_score
time_trend_test = time_trend_score
time_trend_diagnostic = time_trend_score


def signed_time_trend_statistic(
    data: Any,
    marker: int = 0,
    trend: Any = "linear",
    **kwargs: Any,
) -> float | None:
    """Return only the signed standardized statistic, or ``None`` if unavailable."""
    return time_trend_score(data, marker, trend, **kwargs).statistic


def sharded_time_trend_score(
    center_shards: Mapping[Any, Any] | Sequence[Any],
    marker: int = 0,
    trend: Any = "linear",
    **kwargs: Any,
) -> TimeTrendResult:
    """Accept center-owned shards and return the centralized-equivalent result."""
    return time_trend_score(center_shards, marker, trend, **kwargs)
