"""Inverse-probability-of-censoring-weighted (IPCW) Brier scores by horizon.

Landmark validation of a *published* stratified Cox model
(:class:`hazardterrace.model.Model`).

The evaluation protocol implemented here follows the task contract:

1. A single prediction landmark ``t0`` is fixed. Only persons who have already
   enrolled at ``t0`` and are still under follow-up at ``t0`` enter the
   evaluation cohort. Predictions use the covariate vector known at ``t0``
   (the latest snapshot with ``feature_time <= t0``).
2. Follow-up detail is owned by centers (sharded files). Two segments held at
   different centers may describe the same global person; segments are linked
   by the global person identifier before person-level outcome classification,
   so a transfer between centers never creates a second evaluation unit and a
   center-local "lost" record is not mistaken for the terminal outcome.
3. A person whose outcome is unknown at a horizon because follow-up ended
   (loss to follow-up / censoring) before the horizon is **never** counted as
   surviving. The IPCW Brier estimator handles that group through censoring
   weights.
4. Censoring survival is estimated separately per center with a delayed-entry
   Kaplan-Meier curve on that center's *pooled evaluation population* (the
   persons eligible at the landmark who have a segment at the center).
5. Scores produced from the per-center sharded assembly are identical to the
   centralized linked calculation (same weighting core; see
   :func:`reconcile`).
6. A horizon that the available follow-up cannot support is reported with
   ``estimable=False`` and ``brier=None`` (the Chinese marker
   ``不可估计`` is emitted by the CLI/report layer).

Time axis: every time (segment starts/stops, landmark, horizons) lives on one
common axis. A horizon ``h`` targets ``T = t0 + h``; the published model is
asked for conditional survival from the landmark,
``Model.survival(stratum, x(t0), entry=t0, time=T)``, i.e. the predicted
probability of an event in ``(t0, T]`` conditional on being event-free at
``t0``.
"""
from dataclasses import dataclass, field
from math import fsum, inf, isfinite

__all__ = [
    "Segment", "PersonHistory", "EvaluationPerson", "HorizonScore",
    "BrierReport", "link_persons", "select_evaluation",
    "km_censor_curve", "curve_at", "center_censor_curves",
    "center_censor_curve_for", "center_terminal_rows",
    "brier_at_horizon", "score_horizons", "compute_report",
    "brier_scores", "reconcile", "center_contribution_totals",
    "not_estimable_marker",
]

NOT_ESTIMABLE = "不可估计"
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Segment:
    """One center-owned follow-up interval ``(start, stop]`` for a person.

    ``event=True`` marks the terminal failure at ``stop``; ``event=False``
    means the interval ends in censoring / loss / administrative follow-up.
    ``features`` is the covariate vector in the published model's coefficient
    order. ``feature_time`` optionally records when those covariates were
    measured; only snapshots no later than the landmark are used.
    """

    person: str
    center: str
    stratum: str
    start: float
    stop: float
    event: bool
    features: tuple
    feature_time: float | None = None
    source: str = ""

    def __post_init__(self):
        if not self.person or not self.center or not self.stratum:
            raise ValueError("segment requires person, center and stratum")
        for name, value in (("start", self.start), ("stop", self.stop)):
            if not isfinite(value):
                raise ValueError(f"segment {name} must be finite")
        if self.start >= self.stop:
            raise ValueError("segment requires start < stop")
        if type(self.event) is not bool:
            raise ValueError("event must be a Boolean")
        if not self.features or not all(isfinite(float(x)) for x in self.features):
            raise ValueError("segment requires finite covariates")
        object.__setattr__(self, "features", tuple(float(x) for x in self.features))
        if self.feature_time is not None and not isfinite(self.feature_time):
            raise ValueError("feature_time must be finite")


@dataclass(frozen=True)
class PersonHistory:
    """All center segments linked for one global person."""

    person: str
    segments: tuple
    enroll: float
    event_time: float | None
    last_contact: float
    centers: tuple


@dataclass(frozen=True)
class EvaluationPerson:
    """One person in the landmark evaluation cohort."""

    person: str
    center: str          # center of the segment active at the landmark (weight stratum)
    stratum: str         # model stratum of that landmark segment
    features: tuple      # covariates known at the landmark, in model order
    enroll: float
    event_time: float | None
    last_contact: float
    coverage_end: float  # end of the merged observation component containing t0


@dataclass(frozen=True)
class HorizonScore:
    horizon: float
    target: float
    estimable: bool
    brier: float | None
    reason: str | None
    n: int
    n_event: int = 0
    n_survived: int = 0
    n_censored_unknown: int = 0
    weighted_numerator: float | None = None
    center_support: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BrierReport:
    landmark: float
    horizons: tuple
    n_evaluation: int
    scores: tuple
    center_curves: dict
    center_support: dict
    reconciliation: dict
    boundary: str = "risk_set"
    support_scope: str = "pooled"
    center_counts: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "task": "ipcw_brier",
            "landmark": self.landmark,
            "boundary": self.boundary,
            "support_scope": self.support_scope,
            "time_axis": "common (horizon offset added to landmark)",
            "horizons": list(self.horizons),
            "n_evaluation": self.n_evaluation,
            "centers": {
                c: {
                    "n_evaluation": self.center_counts.get(c, 0),
                    "support": self.center_support.get(c),
                    "censor_curve": [[t, g] for t, g in self.center_curves.get(c, ())],
                }
                for c in sorted(set(self.center_curves) | set(self.center_support)
                                | set(self.center_counts))
            },
            "scores": [
                {
                    "horizon": s.horizon,
                    "target": s.target,
                    "estimable": s.estimable,
                    "brier": s.brier,
                    "marker": None if s.estimable else NOT_ESTIMABLE,
                    "reason": s.reason,
                    "n": s.n,
                    "n_event": s.n_event,
                    "n_survived": s.n_survived,
                    "n_censored_unknown": s.n_censored_unknown,
                }
                for s in self.scores
            ],
            "reconciliation": self.reconciliation,
        }


def not_estimable_marker():
    return NOT_ESTIMABLE


# ---------------------------------------------------------------------------
# Person linkage and landmark cohort
# ---------------------------------------------------------------------------

def link_persons(segments):
    """Link segments carrying the same global person id across centers."""
    by_person = {}
    for seg in segments:
        by_person.setdefault(seg.person, []).append(seg)
    histories = {}
    for person, rows in by_person.items():
        ordered = tuple(sorted(rows, key=lambda s: (s.start, s.stop, s.center, s.source)))
        event_times = [s.stop for s in ordered if s.event]
        histories[person] = PersonHistory(
            person=person,
            segments=ordered,
            enroll=min(s.start for s in ordered),
            event_time=min(event_times) if event_times else None,
            last_contact=max(s.stop for s in ordered),
            centers=tuple(sorted({s.center for s in ordered})),
        )
    return {p: histories[p] for p in sorted(histories)}


def _covers(seg, t0, boundary):
    if boundary == "risk_set":
        return seg.start < t0 <= seg.stop          # library membership convention
    if boundary == "inclusive":
        return seg.start <= t0 <= seg.stop
    raise ValueError("boundary must be 'risk_set' or 'inclusive'")


def _landmark_features(person, history, covering, t0):
    """Pick the latest covariate snapshot known at the landmark."""
    known = [s for s in history.segments
             if s.feature_time is None or s.feature_time <= t0 + _EPS]
    dated = [s for s in known if s.feature_time is not None]
    if dated:
        latest_time = max(s.feature_time for s in dated)
        candidates = [s for s in dated if abs(s.feature_time - latest_time) <= _EPS]
        # prefer a segment active at the landmark, then the latest start
        active = [s for s in candidates if _covers(s, t0, "inclusive")]
        pool = active or candidates
        chosen = sorted(pool, key=lambda s: (s.start, s.center))[-1]
        return chosen.features, chosen.stratum
    active = [s for s in known if s in covering]
    pool = active or list(covering)
    chosen = sorted(pool, key=lambda s: (s.start, s.center))[-1]
    return chosen.features, chosen.stratum


def _merged_component_end(history, t0, boundary):
    """End of the merged interval component containing the landmark.

    Segments are merged when they overlap or are adjacent (transfer between
    centers); a real gap ends the observed component. Returns the component
    end time, or None if no segment covers ``t0``.
    """
    intervals = sorted(
        ((s.start, s.stop) for s in history.segments),
        key=lambda ab: (ab[0], ab[1]),
    )
    merged = []
    for lo, hi in intervals:
        if not merged or lo > merged[-1][1] + _EPS:
            merged.append([lo, hi])
        else:
            merged[-1][1] = max(merged[-1][1], hi)
    for lo, hi in merged:
        if boundary == "risk_set":
            covers = lo < t0 <= hi
        else:
            covers = lo <= t0 <= hi
        if covers:
            return hi
    return None


def select_evaluation(segments, t0, boundary="risk_set", model=None):
    """Build the landmark evaluation cohort from linked segments.

    Eligibility: enrolled by the landmark, covered by follow-up at the
    landmark, and not having failed at or before the landmark. When ``model``
    is given, feature dimensions and strata are validated against it.
    """
    histories = link_persons(segments)
    model_strata = set(dict(model.baselines)) if model is not None else None
    dim = len(model.coefficients) if model is not None else None
    cohort = []
    for person, hist in histories.items():
        covering = [s for s in hist.segments if _covers(s, t0, boundary)]
        if not covering:
            continue
        if hist.event_time is not None and hist.event_time <= t0 + _EPS:
            continue  # already failed at/before the prediction timepoint
        features, stratum = _landmark_features(person, hist, covering, t0)
        if model_strata is not None and stratum not in model_strata:
            raise ValueError(f"person {person}: unknown model stratum {stratum!r}")
        if dim is not None and len(features) != dim:
            raise ValueError(
                f"person {person}: {len(features)} covariates but published model has {dim}"
            )
        coverage_end = _merged_component_end(hist, t0, boundary)
        if coverage_end is None:  # pragma: no cover - guarded by covering
            continue
        landmark_center = sorted(covering, key=lambda s: (s.start, s.center))[-1].center
        cohort.append(EvaluationPerson(
            person=person, center=landmark_center, stratum=stratum,
            features=features, enroll=hist.enroll, event_time=hist.event_time,
            last_contact=hist.last_contact, coverage_end=coverage_end,
        ))
    return tuple(sorted(cohort, key=lambda p: p.person))


# ---------------------------------------------------------------------------
# Center-stratified censoring survival (IPCW denominator curves)
# ---------------------------------------------------------------------------

def km_censor_curve(rows):
    """Delayed-entry Kaplan-Meier curve for the censoring distribution.

    Parameters
    ----------
    rows: iterable of ``(start, stop, censored)`` where ``censored=True``
    denotes a loss-to-follow-up / censoring jump at ``stop``; a primary
    failure (``censored=False``) removes the subject from the censoring risk
    set without creating a jump.

    Returns a tuple of ``(time, G_after)`` step points on the common time
    axis, with ``G`` the estimated probability of remaining uncensored.
    """
    material = tuple(rows)
    jumps = {}
    for start, stop, censored in material:
        if censored:
            jumps[stop] = jumps.get(stop, 0) + 1
    curve = []
    g = 1.0
    for t in sorted(jumps):
        risk = sum(1 for start, stop, _ in material if start < t <= stop)
        if risk <= 0:
            g = 0.0
        else:
            g *= 1.0 - jumps[t] / risk
        curve.append((float(t), float(g)))
    return tuple(curve)


def curve_at(curve, time):
    """Evaluate a right-continuous-ish KM step curve at ``time``.

    Returns 1.0 before the first jump and carries the last value beyond the
    final jump (tail support is the caller's estimability responsibility).
    """
    value = 1.0
    for t, g in curve:
        if t <= time + 1e-12 * max(1.0, abs(time)):
            value = g
        else:
            break
    return value


def center_terminal_rows(center, segments, eval_ids):
    """Terminal segment per evaluation person at one center.

    Mirrors the library's last-interval-per-subject censoring estimation:
    for each eligible person with a segment at ``center``, keep the segment
    with the largest ``(stop, start)``. Returns KM input triples
    ``(start, stop, is_censoring)``.
    """
    best = {}
    for seg in segments:
        if seg.center != center or seg.person not in eval_ids:
            continue
        old = best.get(seg.person)
        if old is None or (seg.stop, seg.start) > (old.stop, old.start):
            best[seg.person] = seg
    return [(seg.start, seg.stop, not seg.event) for seg in best.values()]


def center_censor_curve_for(center, segments, eval_ids):
    """Estimate the censoring curve for a single center's pooled eval rows."""
    return tuple(km_censor_curve(center_terminal_rows(center, segments, eval_ids)))


def center_censor_curves(segments, evaluation, t0=None):
    """Estimate one censoring curve per center from its pooled eval rows.

    For each center and each eligible person having a segment at that center,
    the center's terminal segment for that person is used (mirrors the
    library's last-interval-per-subject censoring estimation, with delayed
    entry). The curve is on the segments' common time axis.
    """
    eval_ids = {p.person for p in evaluation}
    centers = {s.center for s in segments if s.person in eval_ids}
    centers.update(p.center for p in evaluation)
    curves = {c: center_censor_curve_for(c, segments, eval_ids) for c in centers}
    return {c: tuple(cv) for c, cv in sorted(curves.items())}


def center_support_times(segments, evaluation):
    """Largest terminal time observed at each center's pooled eval rows."""
    eval_ids = {p.person for p in evaluation}
    support = {}
    for seg in segments:
        if seg.person not in eval_ids:
            continue
        support[seg.center] = max(support.get(seg.center, -inf), seg.stop)
    for p in evaluation:
        support[p.center] = max(support.get(p.center, -inf), p.last_contact)
    return {c: float(v) for c, v in sorted(support.items())}


# ---------------------------------------------------------------------------
# IPCW Brier at one horizon
# ---------------------------------------------------------------------------

def _person_outcome(p, target):
    """Classify the linked person's known outcome at ``target = t0 + h``.

    Returns ``('event', event_time)`` for a failure in ``(t0, target]``,
    ``('survived', None)`` when event-free observation reaches ``target``,
    or ``('unknown', end)`` when follow-up ends before ``target`` without an
    event (loss to follow-up — never treated as survival).
    """
    if p.event_time is not None and p.event_time <= target + _EPS:
        return "event", p.event_time
    if p.coverage_end >= target - _EPS:
        return "survived", None
    return "unknown", p.coverage_end


def _weight_at(curve, time):
    """IPCW denominator ``G(time)``; ``None`` when the weight is undefined."""
    g = curve_at(curve, time)
    if not isfinite(g) or g <= 0.0:
        return None
    return g


def _person_term(p, curves, t0, target, model):
    """One person's IPCW Brier contribution at ``target = t0 + h``.

    Returns ``(term, kind, weight_ok)``; ``term`` is ``0.0`` for a person
    lost before the horizon (their outcome is unknown and they contribute no
    direct loss term). ``weight_ok=False`` means the censoring weight needed
    for an observed term is undefined, so the horizon is not estimable.
    """
    survival = model.survival(p.stratum, p.features, t0, target)
    if not (0.0 <= survival <= 1.0) or not isfinite(survival):
        raise ValueError(f"published model returned invalid survival for {p.person}")
    prob_event = 1.0 - survival
    curve = curves.get(p.center, ())
    kind, when = _person_outcome(p, target)
    if kind == "event":
        g = _weight_at(curve, when)
        if g is None:
            return None, kind, False
        return (1.0 - prob_event) ** 2 / g, kind, True
    if kind == "survived":
        g = _weight_at(curve, target)
        if g is None:
            return None, kind, False
        return prob_event ** 2 / g, kind, True
    return 0.0, "unknown", True


def brier_at_horizon(evaluation, curves, t0, horizon, model,
                     min_subjects=1, support_scope="pooled",
                     center_support=None):
    """Compute the IPCW Brier score for one horizon.

    Estimator (Graf-type IPCW Brier), with ``p_i(h)`` the published model's
    predicted event probability in ``(t0, t0+h]``::

        BS(h) = 1/N * sum_i [
            I(event in (t0,T]) (1-p_i)^2 / G_{c(i)}(e_i)
          + I(known event-free through T) p_i^2 / G_{c(i)}(T) ]

    Persons lost before ``T`` contribute no direct term; their censoring is
    represented by the center-stratified KM weights.
    """
    if not isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be a positive finite number")
    target = t0 + horizon
    n = len(evaluation)
    reasons = []
    if n < min_subjects:
        reasons.append(f"evaluation cohort has {n} persons < min_subjects={min_subjects}")

    pooled_support = max((p.coverage_end for p in evaluation), default=-inf)
    if target > pooled_support + 1e-9 * max(1.0, abs(target)):
        reasons.append(
            f"horizon {horizon:g} targets time {target:g} but pooled follow-up "
            f"support ends at {pooled_support:g}"
        )

    if support_scope == "center" and center_support is not None:
        for center in sorted({p.center for p in evaluation}):
            sup = center_support.get(center, -inf)
            if target > sup + 1e-9 * max(1.0, abs(target)):
                reasons.append(
                    f"center {center!r} follow-up support {sup:g} < target {target:g}"
                )
    elif support_scope not in ("pooled",):
        raise ValueError("support_scope must be 'pooled' or 'center'")

    if reasons:
        return HorizonScore(
            horizon=float(horizon), target=float(target), estimable=False,
            brier=None, reason="; ".join(reasons), n=n,
            center_support=dict(center_support or {}),
        )

    terms = []
    n_event = n_survived = n_unknown = 0
    for p in evaluation:
        term, kind, weight_ok = _person_term(p, curves, t0, target, model)
        if kind == "event":
            n_event += 1
        elif kind == "survived":
            n_survived += 1
        else:
            n_unknown += 1  # lost before the horizon: unknown outcome, not survival
        if not weight_ok:
            when = _person_outcome(p, target)[1]
            where = f"event time {when:g}" if kind == "event" else f"target {target:g}"
            return HorizonScore(
                horizon=float(horizon), target=float(target), estimable=False,
                brier=None,
                reason=f"center {p.center!r} censoring weight undefined at {where}",
                n=n, n_event=n_event, n_survived=n_survived,
                n_censored_unknown=n_unknown,
                center_support=dict(center_support or {}),
            )
        if term:
            terms.append(term)

    numerator = fsum(terms)
    brier = numerator / n if n else None
    return HorizonScore(
        horizon=float(horizon), target=float(target), estimable=True,
        brier=brier, reason=None, n=n,
        n_event=n_event, n_survived=n_survived, n_censored_unknown=n_unknown,
        weighted_numerator=numerator,
        center_support=dict(center_support or {}),
    )


def score_horizons(segments, model, landmark, horizons, boundary="risk_set",
                   min_subjects=1, support_scope="pooled", evaluation=None):
    """Run the full centralized linked calculation for all horizons."""
    if evaluation is None:
        evaluation = select_evaluation(segments, landmark, boundary, model)
    curves = center_censor_curves(segments, evaluation, landmark)
    support = center_support_times(segments, evaluation)
    scores = tuple(
        brier_at_horizon(
            evaluation, curves, landmark, h, model,
            min_subjects=min_subjects, support_scope=support_scope,
            center_support=support,
        )
        for h in horizons
    )
    return evaluation, curves, support, scores


# ---------------------------------------------------------------------------
# Sharded / centralized reconciliation
# ---------------------------------------------------------------------------

def center_contribution_totals(evaluation, curves, t0, horizon, model):
    """Per-center weighted loss numerators for one horizon.

    This is the center-local aggregation primitive: a center only needs the
    evaluation persons assigned to it and its own censoring curve. The sum of
    the per-center numerators divided by the global N is exactly the pooled
    IPCW Brier (same per-person terms as :func:`brier_at_horizon`).

    Returns ``(totals, invalid_person_ids)``; ``invalid`` lists persons whose
    required censoring weight was non-finite/zero.
    """
    target = t0 + horizon
    totals = {}
    invalid = []
    for p in evaluation:
        center_tot = totals.setdefault(p.center, {"numerator": 0.0, "n": 0,
                                                 "event": 0, "survived": 0,
                                                 "unknown": 0, "invalid": 0})
        center_tot["n"] += 1
        term, kind, weight_ok = _person_term(p, curves, t0, target, model)
        if kind == "event":
            center_tot["event"] += 1
        elif kind == "survived":
            center_tot["survived"] += 1
        else:
            center_tot["unknown"] += 1
        if not weight_ok:
            center_tot["invalid"] += 1
            invalid.append(p.person)
        elif term:
            center_tot["numerator"] += term
    return totals, invalid


def reconcile(segments_by_center, model, landmark, horizons, boundary="risk_set",
              min_subjects=1, support_scope="pooled"):
    """Compare the sharded center assembly with the centralized calculation.

    ``segments_by_center`` maps center id -> its owned segments (the on-disk
    shard layout). The centralized route concatenates every shard and links
    globally; the sharded route estimates curves per center from its own shard
    and aggregates per-center contribution totals. Returns a report plus a
    per-center contribution map.
    """
    all_segments = tuple(
        seg for center in sorted(segments_by_center) for seg in segments_by_center[center]
    )
    evaluation = select_evaluation(all_segments, landmark, boundary, model)
    curves = center_censor_curves(all_segments, evaluation, landmark)
    support = center_support_times(all_segments, evaluation)
    central = {}
    for h in horizons:
        central[float(h)] = brier_at_horizon(
            evaluation, curves, landmark, h, model,
            min_subjects, support_scope, support,
        )

    # Sharded route: each center builds its own censoring curve from its own
    # shard using the same terminal-row rule as the centralized route.
    eval_ids = {p.person for p in evaluation}
    shard_curves = {
        center: center_censor_curve_for(center, segs, eval_ids)
        for center, segs in segments_by_center.items()
    }

    sharded_scores = {}
    per_center = {}
    max_diff = 0.0
    n_global = len(evaluation)
    for h in horizons:
        hf = float(h)
        totals, invalid = center_contribution_totals(
            evaluation, shard_curves, landmark, hf, model)
        per_center[hf] = totals
        central_score = central[hf]
        if central_score.estimable and n_global and not invalid:
            numerator = fsum(t["numerator"] for t in totals.values())
            sharded_brier = numerator / n_global
            sharded_scores[hf] = sharded_brier
            max_diff = max(max_diff, abs(sharded_brier - central_score.brier))
        else:
            sharded_scores[hf] = None
    consistent = max_diff <= 1e-10
    reconciliation = {
        "method": "sharded_center_aggregation_vs_central_linked",
        "max_abs_brier_diff": max_diff,
        "consistent": consistent,
        "per_horizon_sharded_brier": {str(h): v for h, v in sharded_scores.items()},
    }
    scores = tuple(central[float(h)] for h in horizons)
    center_counts = {}
    for p in evaluation:
        center_counts[p.center] = center_counts.get(p.center, 0) + 1
    report = BrierReport(
        landmark=float(landmark), horizons=tuple(float(h) for h in horizons),
        n_evaluation=len(evaluation), scores=scores, center_curves=curves,
        center_support=support, reconciliation=reconciliation,
        boundary=boundary, support_scope=support_scope,
        center_counts=center_counts,
    )
    return report, per_center


def compute_report(segments, model, landmark, horizons, boundary="risk_set",
                   min_subjects=1, support_scope="pooled",
                   segments_by_center=None):
    """Convenience entry point producing a :class:`BrierReport`.

    If ``segments_by_center`` is supplied, the sharded-vs-central
    reconciliation is attached; otherwise the reconciliation block reports
    the single centralized route.
    """
    if segments_by_center is not None:
        report, _ = reconcile(segments_by_center, model, landmark, horizons,
                               boundary, min_subjects, support_scope)
        return report
    evaluation, curves, support, scores = score_horizons(
        segments, model, landmark, horizons, boundary, min_subjects, support_scope
    )
    center_counts = {}
    for p in evaluation:
        center_counts[p.center] = center_counts.get(p.center, 0) + 1
    return BrierReport(
        landmark=float(landmark), horizons=tuple(float(h) for h in horizons),
        n_evaluation=len(evaluation), scores=scores, center_curves=curves,
        center_support=support,
        reconciliation={"method": "centralized_linked", "consistent": True,
                         "max_abs_brier_diff": 0.0},
        boundary=boundary, support_scope=support_scope,
        center_counts=center_counts,
    )


def brier_scores(segments, model, landmark, horizons, **kwargs):
    """High-level entry point for the IPCW Brier validation.

    Equivalent to :func:`compute_report`; returns a :class:`BrierReport` whose
    ``scores`` tuple holds one :class:`HorizonScore` per requested horizon
    (unsupported horizons carry ``estimable=False`` and ``brier=None``).
    """
    return compute_report(segments, model, landmark, horizons, **kwargs)
