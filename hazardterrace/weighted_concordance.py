"""Censoring-corrected stratified ranking proportion.

This module extends :mod:`hazardterrace.concordance` (the unweighted proportion
of correctly ordered comparable pairs) with the censoring correction requested
for the multi-center validation follow-up.

Estimator (the contract implemented here, exactly as specified)
---------------------------------------------------------------
For every event row ``a`` with event time ``t = a.stop`` inside the requested
horizon ``tau`` (``t <= tau``):

* comparators are the other rows ``b`` in the same stratum whose follow-up
  interval *strictly* crosses the event instant,
  ``b.start < t < b.stop`` (delayed-entry aware; the library's risk-set
  convention is ``start < time <= stop``, while the ranking rule uses the
  strict crossing from ``concordance.concordance``);
* the risk score at that instant is the published model's linear predictor
  ``beta . features`` of the interval that is active at ``t`` (the row that
  crosses); the event row carries its own terminal-interval features;
* the event is correctly ranked when its score is strictly larger than the
  comparator's score; equal scores count as one half correct comparison;
* every comparison attached to event ``a`` receives the weight

      w_a = 1 / G_s(t-) ** 2

  where ``G_s`` is the stratum-specific probability of remaining uncensored
  (the censoring Kaplan-Meier curve) estimated from the at-risk records
  pooled/summed across all centers, and ``G_s(t-)`` only uses censoring
  steps strictly before ``t`` ("event-pre" probability);
* the reported proportion is

      C_w(tau) = sum_{eligible pairs (a,b)} w_a * credit(a,b)
                 -------------------------------------------------
                 sum_{eligible pairs (a,b)} w_a

  with ``credit in {1, 0.5, 0}``.

Two engines are provided:

* :func:`pairwise_weighted_concordance` is the literal O(P^2) reference that
  enumerates every pair (used as the oracle in the test suite);
* :func:`weighted_concordance` runs an exact sweep line with a Fenwick tree
  over compressed scores, O(N log N), and accumulates the same per-event
  rank counts without enumerating pairs.  The two agree to floating point
  tolerance on randomized cohorts, including sharded/multi-center input.

When the follow-up cannot support the proportion (no event in the horizon,
no eligible comparison, or a required pre-event censoring probability is
zero/non-finite so the weight is undefined), the high-level function returns
``None`` and :func:`evaluate` reports ``estimable=False`` together with a
machine-readable ``reason``.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from math import fsum, isfinite

from .algebra import dot

__all__ = [
    "CensorStep",
    "CensorCurve",
    "StratumReport",
    "Report",
    "RankProportion",
    "censor_table",
    "censor_curve",
    "censor_table_from_summary",
    "g_pre_event",
    "g_at_time",
    "inverse_square_weight",
    "center_censor_summary",
    "merge_censor_tables",
    "pairwise_weighted_concordance",
    "evaluate",
    "weighted_concordance",
    "weighted_concordance_shards",
    "correct_ranking_proportion",
    "censored_concordance",
    "censoring_adjusted_concordance",
    "ipcw_concordance",
    "weighted_c_index",
    "coerce_beta",
]

# Machine-readable non-estimability reasons.
NO_EVENT_IN_HORIZON = "no_event_within_horizon"
NO_COMPARABLE_PAIRS = "no_comparable_pairs"
CENSORING_SUPPORT_LOST = "censoring_curve_nonpositive"
INVALID_BETA = "invalid_coefficients"


@dataclass(frozen=True)
class CensorStep:
    """One censoring Kaplan-Meier step for a stratum.

    ``time`` is a censoring stop time, ``censored`` the number of terminal
    subjects censored then, ``at_risk`` the delayed-entry risk-set size at
    that instant, ``factor`` the KM multiplier and ``product`` the cumulative
    censoring-survival value *after* the step.
    """

    time: float
    censored: int
    at_risk: int
    factor: float
    product: float


@dataclass(frozen=True)
class StratumReport:
    stratum: str
    value: float | None
    numerator: float
    denominator: float
    pairs: int
    events: int
    supported: bool
    reason: str | None = None


@dataclass(frozen=True)
class Report:
    """Full result of the censoring-corrected ranking calculation."""

    value: float | None
    estimable: bool
    reason: str | None
    horizon: float | None
    events: int
    pairs: int
    numerator: float
    denominator: float
    strata: tuple[StratumReport, ...] = field(default_factory=tuple)
    centers: tuple[str, ...] = ()
    method: str = "fast"
    g_eval: str = "before"

    def to_dict(self) -> dict:
        return {
            "estimable": self.estimable,
            "value": self.value,
            "reason": self.reason,
            "horizon": self.horizon,
            "events": self.events,
            "pair_count": self.pairs,
            "weighted_numerator": self.numerator,
            "weighted_denominator": self.denominator,
            "method": self.method,
            "g_evaluation": self.g_eval,
            "centers": list(self.centers),
            "by_stratum": [
                {
                    "stratum": s.stratum,
                    "value": s.value,
                    "estimable": s.supported and s.value is not None,
                    "reason": s.reason,
                    "events": s.events,
                    "pair_count": s.pairs,
                    "weighted_numerator": s.numerator,
                    "weighted_denominator": s.denominator,
                }
                for s in self.strata
            ],
        }


class RankProportion(float):
    """A ``float`` proportion carrying the full :class:`Report` diagnostics.

    It behaves exactly like the numeric ratio (so callers can compare it with
    a reference float), while ``.report`` exposes counts and strata.  When the
    proportion is not estimable the public function returns plain ``None``,
    mirroring :func:`hazardterrace.concordance.concordance`.
    """

    __slots__ = ("report",)

    def __new__(cls, value: float, report: Report):
        obj = float.__new__(cls, value)
        obj.report = report
        return obj


def coerce_beta(model_or_beta) -> tuple[float, ...]:
    """Accept a ``Model``, a serialized-model dict, or a coefficient sequence."""
    if hasattr(model_or_beta, "coefficients"):
        beta = tuple(model_or_beta.coefficients)
    elif isinstance(model_or_beta, dict):
        raw = model_or_beta.get("coefficients", model_or_beta.get("beta"))
        if raw is None:
            raise ValueError("published model has no coefficients")
        beta = tuple(float(x) for x in raw)
    else:
        beta = tuple(float(x) for x in model_or_beta)
    if not beta or not all(isfinite(x) for x in beta):
        raise ValueError("invalid coefficients")
    return beta


def _rows_of(cohort) -> tuple:
    if cohort is None:
        raise ValueError("cohort is required")
    rows = getattr(cohort, "rows", cohort)
    rows = tuple(rows)
    if not rows:
        raise ValueError("empty cohort")
    return rows


def _group_strata(rows) -> dict[str, list]:
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(r.stratum, []).append(r)
    return dict(sorted(groups.items()))


@dataclass(frozen=True)
class CensorCurve:
    """Cached censoring KM step table with O(log K) ``G(t-)`` lookups."""

    steps: tuple[CensorStep, ...]
    times: tuple[float, ...]
    products: tuple[float, ...]

    def g_before(self, time: float) -> float:
        """``G(time-)``: product of steps strictly before ``time``."""
        k = bisect_left(self.times, time)
        return self.products[k - 1] if k > 0 else 1.0

    def g_at(self, time: float) -> float:
        """``G(time)``: product including steps at ``time``."""
        k = bisect_right(self.times, time)
        return self.products[k - 1] if k > 0 else 1.0


def _risk_set_size(starts_sorted, stops_sorted, n_records, time) -> int:
    """Count records with ``start < time <= stop`` from sorted endpoints.

    Because every record satisfies ``start < stop``, ``{stop < t}`` is a
    subset of ``{start < t}``, so the delayed-entry risk set is
    ``#{start < t} - #{stop < t}`` (equivalent to ``at_risk(rows, t)``).
    """
    return bisect_left(starts_sorted, time) - bisect_left(stops_sorted, time)


def censor_curve(rows) -> CensorCurve:
    """Stratum censoring KM curve from pooled (all-center) at-risk records.

    Censoring events are the last interval of each subject when it is not a
    failure (same convention as :func:`hazardterrace.censor_curve`).  The
    risk-set denominator uses delayed-entry membership
    ``start < time <= stop`` over every record, evaluated from sorted
    endpoints in O(log N) per step.  ``rows`` must already be restricted to
    one stratum and may combine several center shards.
    """
    rows = tuple(rows)
    last: dict[str, object] = {}
    for r in rows:
        cur = last.get(r.subject)
        if cur is None or r.stop > cur.stop:
            last[r.subject] = r
    counts: dict[float, int] = {}
    for r in last.values():
        if not r.event:
            counts[r.stop] = counts.get(r.stop, 0) + 1
    starts = sorted(r.start for r in rows)
    stops = sorted(r.stop for r in rows)
    steps: list[CensorStep] = []
    product = 1.0
    for time in sorted(counts):
        censored = counts[time]
        at_risk_n = _risk_set_size(starts, stops, len(rows), time)
        if at_risk_n <= 0:  # pragma: no cover - the censored record itself is at risk
            raise ValueError("empty censoring risk set")
        factor = 1.0 - censored / at_risk_n
        product *= factor
        steps.append(CensorStep(time, censored, at_risk_n, factor, product))
    step_tuple = tuple(steps)
    return CensorCurve(
        step_tuple,
        tuple(s.time for s in step_tuple),
        tuple(s.product for s in step_tuple),
    )


def censor_table(rows) -> tuple[CensorStep, ...]:
    """Backward-compatible step tuple view of :func:`censor_curve`."""
    return censor_curve(rows).steps


def g_pre_event(steps, time: float) -> float:
    """``G(time-)``: cumulative censoring survival from steps strictly before ``time``."""
    times = [s.time for s in steps]
    k = bisect_left(times, time)
    return steps[k - 1].product if k > 0 else 1.0


def g_at_time(steps, time: float) -> float:
    """``G(time)``: cumulative value including censoring steps at ``time``."""
    times = [s.time for s in steps]
    k = bisect_right(times, time)
    return steps[k - 1].product if k > 0 else 1.0


def inverse_square_weight(g: float) -> float | None:
    """``1 / g**2``; ``None`` when the censoring probability does not support weighting."""
    if not isfinite(g) or g <= 0.0:
        return None
    return 1.0 / (g * g)


def center_censor_summary(center: str, rows) -> dict:
    """Additive per-center summary needed to rebuild the pooled censoring curve.

    The summary keeps only counts/endpoints -- no covariate or follow-up
    detail -- so each center can emit it locally and the summaries can be
    summed to obtain exactly the same :func:`censor_table` as pooling the
    records centrally.
    """
    rows = tuple(rows)
    summary: dict[str, dict] = {}
    for stratum, srows in _group_strata(rows).items():
        last: dict[str, object] = {}
        for r in srows:
            cur = last.get(r.subject)
            if cur is None or r.stop > cur.stop:
                last[r.subject] = r
        censored: dict[float, int] = {}
        for r in last.values():
            if not r.event:
                censored[r.stop] = censored.get(r.stop, 0) + 1
        summary[stratum] = {
            "center": center,
            "censoring": tuple(sorted(censored.items())),
            "starts": tuple(sorted(r.start for r in srows)),
            "stops": tuple(sorted(r.stop for r in srows)),
            "n_records": len(srows),
        }
    return summary


def censor_table_from_summary(stratum: str, summaries) -> tuple[CensorStep, ...]:
    """Rebuild one stratum's pooled censoring table from center summaries."""
    censored: dict[float, int] = {}
    starts: list[float] = []
    stops: list[float] = []
    for summary in summaries:
        part = summary.get(stratum) if isinstance(summary, dict) else None
        if part is None:
            continue
        for time, n in part["censoring"]:
            censored[time] = censored.get(time, 0) + n
        starts.extend(part["starts"])
        stops.extend(part["stops"])
    starts.sort()
    stops.sort()
    steps: list[CensorStep] = []
    product = 1.0
    for time in sorted(censored):
        # at_risk(rows, time) == #{start < time} - #{stop < time}, because
        # every interval has start < stop (the stop<t set is nested in start<t).
        at_risk_n = _risk_set_size(starts, stops, len(starts), time)
        if at_risk_n <= 0:
            raise ValueError("empty censoring risk set")
        factor = 1.0 - censored[time] / at_risk_n
        product *= factor
        steps.append(CensorStep(time, censored[time], at_risk_n, factor, product))
    return tuple(steps)


def merge_censor_tables(summaries) -> dict[str, tuple[CensorStep, ...]]:
    """Merge per-center :func:`center_censor_summary` outputs by stratum."""
    strata = set()
    for summary in summaries:
        strata.update(summary.keys())
    return {s: censor_table_from_summary(s, summaries) for s in sorted(strata)}


def _event_rows(rows, horizon):
    return [r for r in rows if r.event and (horizon is None or r.stop <= horizon)]


def _weight_for(curve: CensorCurve, t, g_eval):
    g = curve.g_at(t) if g_eval == "at" else curve.g_before(t)
    return inverse_square_weight(g)


def pairwise_weighted_concordance(cohort, beta, horizon=None, *, g_eval="before",
                                 tau=None) -> Report:
    """Literal O(P^2) weighted concordance; the oracle reference implementation."""
    beta = coerce_beta(beta)
    rows = _rows_of(cohort)
    if any(len(r.features) != len(beta) for r in rows):
        raise ValueError("coefficient dimension differs from features")
    if g_eval not in ("before", "at"):
        raise ValueError("unknown g evaluation convention")

    horizon_value = float(horizon) if horizon is not None else (float(tau) if tau is not None else None)
    stratum_reports: list[StratumReport] = []
    total_events = total_pairs = 0
    total_num = total_den = 0.0
    failure_reason = None

    for stratum, srows in _group_strata(rows).items():
        curve = censor_curve(srows)
        events = _event_rows(srows, horizon_value)
        d_num = d_den = 0.0
        pairs = 0
        supported = True
        reason = None
        for a in events:
            weight = _weight_for(curve, a.stop, g_eval)
            if weight is None:
                # The weight is only needed when this event has comparators;
                # scan pairs first so a weightless isolated event is harmless.
                pass
            credit_sum = 0.0
            event_pairs = 0
            sa = dot(beta, a.features)
            for b in srows:
                if b.subject == a.subject:
                    continue
                if not (b.start < a.stop < b.stop):
                    continue
                event_pairs += 1
                delta = sa - dot(beta, b.features)
                credit_sum += 1.0 if delta > 0 else 0.5 if delta == 0 else 0.0
            if event_pairs == 0:
                continue
            if weight is None:
                supported = False
                reason = CENSORING_SUPPORT_LOST
                failure_reason = failure_reason or reason
                continue
            pairs += event_pairs
            d_den += weight * event_pairs
            d_num += weight * credit_sum
        total_events += len(events)
        total_pairs += pairs
        total_num += d_num
        total_den += d_den
        s_value = d_num / d_den if supported and d_den > 0 else None
        if not supported and failure_reason is None:
            failure_reason = reason
        stratum_reports.append(
            StratumReport(stratum, s_value, d_num, d_den, pairs, len(events), supported, reason)
        )

    if failure_reason is not None:
        return Report(None, False, failure_reason, horizon_value, total_events,
                      total_pairs, total_num, total_den, tuple(stratum_reports))
    if total_events == 0:
        return Report(None, False, NO_EVENT_IN_HORIZON, horizon_value, total_events,
                      total_pairs, total_num, total_den, tuple(stratum_reports))
    if total_den <= 0.0:
        return Report(None, False, NO_COMPARABLE_PAIRS, horizon_value, total_events,
                      total_pairs, total_num, total_den, tuple(stratum_reports))
    value = total_num / total_den
    return Report(value, True, None, horizon_value, total_events, total_pairs,
                  total_num, total_den, tuple(stratum_reports))


class _Fenwick:
    __slots__ = ("n", "tree")

    def __init__(self, n):
        self.n = n
        self.tree = [0] * (n + 1)

    def add(self, index, delta):
        tree = self.tree
        n = self.n
        while index <= n:
            tree[index] += delta
            index += index & -index

    def prefix(self, index):
        total = 0
        tree = self.tree
        while index > 0:
            total += tree[index]
            index -= index & -index
        return total


def _fast_stratum(rows, beta, horizon_value, g_eval):
    """Sweep-line + Fenwick rank aggregation for one stratum.

    Returns ``(StratumReport-ish accumulators, unsupported_reason)``.
    """
    scores = {id(r): dot(beta, r.features) for r in rows}
    values = sorted(set(scores.values()))
    rank = {v: i + 1 for i, v in enumerate(values)}
    bit = _Fenwick(len(values))

    removals: dict[float, list] = {}
    additions: dict[float, list] = {}
    queries: dict[float, list] = {}
    times: set[float] = set()
    for r in rows:
        times.add(r.start)
        times.add(r.stop)
        removals.setdefault(r.stop, []).append(r)
        additions.setdefault(r.start, []).append(r)
        if r.event and (horizon_value is None or r.stop <= horizon_value):
            queries.setdefault(r.stop, []).append(r)

    active_count = 0
    active_subject_scores: dict[str, list[float]] = {}
    d_num_parts: list[float] = []
    d_den_parts: list[float] = []
    pairs = 0
    event_count = len(_event_rows(rows, horizon_value))
    unsupported = None

    curve = censor_curve(rows)

    for t in sorted(times):
        # 1) Exit at t: intervals closed at t no longer strictly cross t.
        for r in removals.get(t, ()):
            bit.add(rank[scores[id(r)]], -1)
            active_count -= 1
            lst = active_subject_scores.get(r.subject)
            if lst is not None:
                try:
                    lst.remove(scores[id(r)])
                except ValueError:  # pragma: no cover - defensive
                    pass
        # 2) Event queries at t against the strict-crossing active set.
        for a in queries.get(t, ()):  # noqa: SIM118
            sa = scores[id(a)]
            ra = rank[sa]
            n_le = bit.prefix(ra)
            n_lt = bit.prefix(ra - 1)
            n_eq = n_le - n_lt
            self_scores = active_subject_scores.get(a.subject, ())
            self_count = len(self_scores)
            self_credit = fsum(
                1.0 if sa > x else 0.5 if sa == x else 0.0 for x in self_scores
            )
            event_pairs = active_count - self_count
            if event_pairs == 0:
                continue
            weight = _weight_for(curve, t, g_eval)
            if weight is None:
                unsupported = CENSORING_SUPPORT_LOST
                continue
            credit_sum = n_lt + 0.5 * n_eq - self_credit
            pairs += event_pairs
            d_den_parts.append(weight * event_pairs)
            d_num_parts.append(weight * credit_sum)
        # 3) Entry at t becomes active only for later instants (strict start < t).
        for r in additions.get(t, ()):
            bit.add(rank[scores[id(r)]], 1)
            active_count += 1
            active_subject_scores.setdefault(r.subject, []).append(scores[id(r)])

    d_num = fsum(d_num_parts)
    d_den = fsum(d_den_parts)
    supported = unsupported is None
    report = StratumReport(
        stratum=rows[0].stratum,
        value=(d_num / d_den if supported and d_den > 0 else None),
        numerator=d_num,
        denominator=d_den,
        pairs=pairs,
        events=event_count,
        supported=supported,
        reason=unsupported,
    )
    return report, unsupported


def evaluate(cohort, beta, horizon=None, *, method="fast", g_eval="before",
             centers=(), tau=None) -> Report:
    """Compute the censoring-corrected ranking proportion as a full report.

    ``method='fast'`` uses the exact O(N log N) sweep/Fenwick engine;
    ``method='pairwise'`` enumerates every eligible pair.  Both implement the
    same definition and must agree.  ``tau`` is an alias for ``horizon``.
    """
    beta = coerce_beta(beta)
    rows = _rows_of(cohort)
    if any(len(r.features) != len(beta) for r in rows):
        raise ValueError("coefficient dimension differs from features")
    if method not in ("fast", "pairwise"):
        raise ValueError("unknown method")
    if g_eval not in ("before", "at"):
        raise ValueError("unknown g evaluation convention")
    horizon_value = float(horizon) if horizon is not None else (float(tau) if tau is not None else None)

    if method == "pairwise":
        report = pairwise_weighted_concordance(
            rows, beta, horizon_value, g_eval=g_eval
        )
        return Report(report.value, report.estimable, report.reason,
                      horizon_value, report.events, report.pairs,
                      report.numerator, report.denominator, report.strata,
                      tuple(centers), method, g_eval)

    stratum_reports = []
    failure_reason = None
    total_events = total_pairs = 0
    total_num_parts: list[float] = []
    total_den_parts: list[float] = []
    for stratum, srows in _group_strata(rows).items():
        sr, unsupported = _fast_stratum(srows, beta, horizon_value, g_eval)
        stratum_reports.append(sr)
        total_events += sr.events
        total_pairs += sr.pairs
        total_num_parts.append(sr.numerator)
        total_den_parts.append(sr.denominator)
        if unsupported is not None and failure_reason is None:
            failure_reason = unsupported

    total_num = fsum(total_num_parts)
    total_den = fsum(total_den_parts)

    if failure_reason is not None:
        return Report(None, False, failure_reason, horizon_value, total_events,
                      total_pairs, total_num, total_den,
                      tuple(stratum_reports), tuple(centers), method, g_eval)
    if total_events == 0:
        return Report(None, False, NO_EVENT_IN_HORIZON, horizon_value,
                      total_events, total_pairs, total_num, total_den,
                      tuple(stratum_reports), tuple(centers), method, g_eval)
    if total_den <= 0.0:
        return Report(None, False, NO_COMPARABLE_PAIRS, horizon_value,
                      total_events, total_pairs, total_num, total_den,
                      tuple(stratum_reports), tuple(centers), method, g_eval)
    return Report(total_num / total_den, True, None, horizon_value,
                  total_events, total_pairs, total_num, total_den,
                  tuple(stratum_reports), tuple(centers), method, g_eval)


def weighted_concordance(cohort, beta, horizon=None, *, method="fast",
                         g_eval="before", tau=None) -> RankProportion | None:
    """Censoring-corrected correct-ranking proportion (the requested metric).

    Returns a :class:`RankProportion` float-like value when estimable, or
    ``None`` when follow-up is insufficient / no comparison exists.  The
    returned object carries the full :class:`Report` as ``.report``.
    ``tau`` is an alias for ``horizon``.
    """
    report = evaluate(cohort, beta, horizon, method=method, g_eval=g_eval, tau=tau)
    if not report.estimable or report.value is None:
        return None
    return RankProportion(report.value, report)


# Descriptive aliases matching the task vocabulary / common IPCW naming.
correct_ranking_proportion = weighted_concordance
censored_concordance = weighted_concordance
censoring_adjusted_concordance = weighted_concordance
ipcw_concordance = weighted_concordance
weighted_c_index = weighted_concordance


def weighted_concordance_shards(shards, beta, horizon=None, *, method="fast",
                                g_eval="before", tau=None) -> RankProportion | None:
    """Run the metric over separately owned center cohorts.

    Each shard is either a :class:`~hazardterrace.cohort.Cohort` / row tuple
    or a ``(center_name, cohort_or_rows)`` pair.  All center records are
    pooled for both the stratum censoring curves (at-risk records summed
    across centers) and the within-stratum comparisons, so the result is
    identical to centralized calculation while each center only hands over
    its own shard.  Use :func:`center_censor_summary` /
    :func:`merge_censor_tables` for the aggregate-only censoring part.
    ``tau`` is an alias for ``horizon``.
    """
    all_rows: list = []
    centers: list[str] = []
    for index, shard in enumerate(shards, start=1):
        if isinstance(shard, tuple) and len(shard) == 2 and isinstance(shard[0], str):
            center_name, payload = shard
        else:
            center_name, payload = f"center-{index}", shard
        rows = getattr(payload, "rows", payload)
        all_rows.extend(tuple(rows))
        centers.append(center_name)
    report = evaluate(all_rows, beta, horizon, method=method, g_eval=g_eval,
                      centers=tuple(centers), tau=tau)
    if not report.estimable or report.value is None:
        return None
    return RankProportion(report.value, report)
