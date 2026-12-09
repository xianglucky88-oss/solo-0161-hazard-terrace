"""Fit one shared stratified Cox model without moving follow-up detail off site.

Each :class:`LocalSite` owns a private :class:`~hazardterrace.cohort.Cohort`.
A subject may contribute adjacent intervals held by different sites; only
scalars and additive risk moments ever leave a site, never the rows.

The aggregation performed by :class:`Coordinator` is the exact counting-process
Efron/Breslow partial likelihood used by :mod:`hazardterrace.objective`:

* risk sets use open-entry / closed-exit membership (``start < t <= stop``),
  so late entrants contribute only while they are actually at risk;
* event instants are the union of the sites' failure times within a stratum,
  so ties recorded at different centres enter the same Efron denominator;
* every Newton iteration exchanges aggregate moments and, once at the
  solution, per-subject score totals for the sandwich variance.

Two-round protocol per Newton evaluation
----------------------------------------
1. Sites return one scalar per event instant: their local maximum linear
   predictor. The coordinator takes the maximum to obtain the *global* offset
   of the pooled risk set.
2. Sites build every moment and score-residual weight at that shared global
   offset (weights ``exp(eta - offset)``), identical to the numerical path of
   :func:`~hazardterrace.risk.risk_moments` on pooled data. The coordinator
   only adds moments sharing the offset, so the result matches the centralised
   objective up to floating-point summation order. Building moments at a local
   offset and re-basing them afterwards is deliberately avoided: a weight small
   relative to the local maximum would underflow before it could ever be
   merged into the wider pooled risk set.
"""
from dataclasses import dataclass
from math import fsum, exp, log, isfinite, sqrt
from .cohort import Cohort
from .strata import groups
from .events import failures
from .membership import at_risk
from .risk import predictors
from .moments import Moments
from .ties import denominators
from .contribution import Terms
from .solve import solve


# ---------------------------------------------------------------------------
# Messages exchanged between sites and the coordinator (aggregates only).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScalarMessage:
    """Round one: per-instant local maximum linear predictor."""
    stratum: str
    points: tuple                     # (time, max score or None)


@dataclass(frozen=True)
class EventPoint:
    """One local failure instant: moments at the global offset plus totals."""
    time: float
    count: int
    moment: Moments
    score_sum: float                  # sum of linear predictors of failures
    feature_sums: tuple               # sum of covariates over failures


@dataclass(frozen=True)
class EventMessage:
    stratum: str
    points: tuple                     # tuple[EventPoint]


@dataclass(frozen=True)
class RiskPoint:
    time: float
    moment: Moments                   # None when the site has nobody at risk


@dataclass(frozen=True)
class RiskMessage:
    stratum: str
    points: tuple                     # tuple[RiskPoint]


@dataclass(frozen=True)
class SubjectScores:
    values: dict                      # subject -> tuple of p coordinates


def _collect(rows, scores, offset):
    """Zeroth/first/second moments with weights ``exp(score - offset)``."""
    weights = [exp(scores[r] - offset) for r in rows]
    n = len(rows[0].features)
    return Moments(
        fsum(weights),
        tuple(fsum(w * r.features[i] for w, r in zip(weights, rows))
              for i in range(n)),
        tuple(tuple(fsum(w * r.features[i] * r.features[j]
                         for w, r in zip(weights, rows))
                    for j in range(n)) for i in range(n)))


def _add_moments(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return Moments(
        a.mass + b.mass,
        tuple(x + y for x, y in zip(a.first, b.first)),
        tuple(tuple(x + y for x, y in zip(ra, rb))
              for ra, rb in zip(a.second, b.second)),
    )


# ---------------------------------------------------------------------------
# Local site: every method runs on the private cohort only.
# ---------------------------------------------------------------------------

class LocalSite:
    """A centre that keeps its follow-up intervals private."""

    def __init__(self, name, cohort):
        if not isinstance(cohort, Cohort):
            raise ValueError('site must own a validated Cohort')
        self.name = name
        self.cohort = cohort
        self._groups = groups(cohort)
        self.event_grid = {
            key: tuple(t for t, _ in failures(rows))
            for key, rows in self._groups.items()
        }

    @property
    def dimension(self):
        return self.cohort.dimension

    def scalar_message(self, beta, grid):
        """Round one: local maximum linear predictor at each shared instant."""
        messages = []
        for key, times in grid.items():
            rows = self._groups.get(key)
            points = []
            if rows is not None:
                scores = predictors(rows, beta)
                for time in times:
                    active = at_risk(rows, time)
                    points.append((time,
                                   max(scores[r] for r in active)
                                   if active else None))
            else:
                points.extend((time, None) for time in times)
            messages.append(ScalarMessage(key, tuple(points)))
        return tuple(messages)

    def moment_messages(self, beta, offsets):
        """Round two: risk and event moments built at the global offsets."""
        risk_messages, event_messages = [], []
        for key, times in offsets.items():
            rows = self._groups.get(key)
            risk_points, event_points = [], []
            if rows is not None:
                scores = predictors(rows, beta)
                local_failures = dict(failures(rows))
                for time in times:
                    offset = offsets[key][time]
                    active = at_risk(rows, time)
                    risk_points.append(RiskPoint(
                        time,
                        _collect(active, scores, offset) if active else None))
                    if time in local_failures:
                        tied = local_failures[time]
                        event_points.append(EventPoint(
                            time, len(tied),
                            _collect(tied, scores, offset),
                            fsum(scores[r] for r in tied),
                            tuple(fsum(r.features[j] for r in tied)
                                  for j in range(self.dimension))))
            else:
                risk_points.extend(RiskPoint(t, None) for t in times)
            risk_messages.append(RiskMessage(key, tuple(risk_points)))
            event_messages.append(EventMessage(key, tuple(event_points)))
        return tuple(risk_messages), tuple(event_messages)

    def subject_scores(self, beta, plan):
        """Score residual totals per subject using the shared global offsets.

        The pooled score residual at event instant ``t`` is

            sum of local failure covariates
            - sum_k (local weighted first moment at step k) / D_k,

        where ``D_k`` are the *pooled* Efron (or Breslow) denominator moments.
        Crucially every site visits *every* shared event instant, not just its
        own failures: rows at risk in a centre that recorded no failure at ``t``
        still belong to the pooled risk set and must carry the expected-term
        deduction. Only the observed-failure increment is restricted to the
        site that owns the tied rows. Summing site totals reproduces the
        pooled residual while each subject's interval identity stays local.
        """
        method = plan['__method__']
        totals = {row.subject: [0.0] * self.dimension
                  for row in self.cohort.rows}
        for key, rows in self._groups.items():
            scores = predictors(rows, beta)
            local_failures = dict(failures(rows))
            for time in plan[key]:
                offset, risk, event, count = plan[key][time]
                tied = local_failures.get(time, ())
                for row in tied:
                    for j, value in enumerate(row.features):
                        totals[row.subject][j] += value
                failed = set(tied)
                active = at_risk(rows, time)
                for step, moment in enumerate(
                        denominators(risk, event, count, method)):
                    fraction = step / count if method == 'efron' else 0.0
                    for row in active:
                        weight = exp(scores[row] - offset)
                        if row in failed:
                            weight *= 1.0 - fraction
                        for j, value in enumerate(row.features):
                            totals[row.subject][j] -= \
                                weight * value / moment.mass
        return SubjectScores({s: tuple(v) for s, v in totals.items()})


# ---------------------------------------------------------------------------
# Coordinator: sees only aggregate messages.
# ---------------------------------------------------------------------------

class Coordinator:
    """Aggregates site messages into the common stratified partial likelihood."""

    def __init__(self, sites, method='efron', ridge=0.0):
        if not sites:
            raise ValueError('at least one site is required')
        if method not in ('efron', 'breslow'):
            raise ValueError('unknown tie rule')
        if not isfinite(ridge) or ridge < 0:
            raise ValueError('invalid ridge')
        dims = {s.dimension for s in sites}
        if len(dims) != 1:
            raise ValueError('sites report mixed covariate dimensions')
        self.sites = tuple(sites)
        self.method = method
        self.ridge = ridge
        self.dimension = dims.pop()
        merged_grid = {}
        for site in self.sites:
            for key, times in site.event_grid.items():
                merged_grid.setdefault(key, set()).update(times)
        self.grid = {key: tuple(sorted(times))
                     for key, times in merged_grid.items()}

    def _global_offsets(self, beta):
        maxima = {key: {t: [] for t in times}
                  for key, times in self.grid.items()}
        for site in self.sites:
            for message in site.scalar_message(beta, self.grid):
                for time, value in message.points:
                    if value is not None:
                        maxima[message.stratum][time].append(value)
        return {key: {t: max(values) for t, values in points.items()}
                for key, points in maxima.items()}

    def _aggregate(self, beta):
        """Global offsets first, then additive moments at those offsets."""
        offsets = self._global_offsets(beta)
        risk_parts = {key: {t: [] for t in times}
                      for key, times in self.grid.items()}
        event_parts = {key: {t: [] for t in times}
                       for key, times in self.grid.items()}
        for site in self.sites:
            risk_messages, event_messages = site.moment_messages(beta, offsets)
            for message in risk_messages:
                for point in message.points:
                    if point.moment is not None:
                        risk_parts[message.stratum][point.time].append(point)
            for message in event_messages:
                for point in message.points:
                    event_parts[message.stratum][point.time].append(point)

        plan = {}
        for key, times in self.grid.items():
            plan[key] = {}
            for time in times:
                offset = offsets[key][time]
                risk_moment = None
                for point in risk_parts[key][time]:
                    risk_moment = _add_moments(risk_moment, point.moment)
                event_moment = None
                ep = event_parts[key][time]
                for point in ep:
                    event_moment = _add_moments(event_moment, point.moment)
                count = sum(point.count for point in ep)
                score_sum = fsum(point.score_sum for point in ep)
                feature_sums = tuple(
                    fsum(point.feature_sums[j] for point in ep)
                    for j in range(self.dimension))
                plan[key][time] = (offset, risk_moment, event_moment,
                                   count, score_sum, feature_sums)
        return plan

    def evaluate(self, beta):
        """Terms identical in construction to objective.evaluate on pooled data."""
        if len(beta) != self.dimension or not all(map(isfinite, beta)):
            raise ValueError('invalid parameters')
        aggregated = self._aggregate(beta)
        n = self.dimension
        loss_terms, grad_terms, info_terms = [], [], []
        residual_plan = {'__method__': self.method}
        for key, times in self.grid.items():
            residual_plan[key] = {}
            for time in times:
                offset, risk_moment, event_moment, count, score_sum, \
                    feature_sums = aggregated[key][time]
                loss = -(score_sum - count * offset)
                grad = [-feature_sums[j] for j in range(n)]
                info = [[0.0] * n for _ in range(n)]
                for moment in denominators(
                        risk_moment, event_moment, count, self.method):
                    loss += log(moment.mass)
                    mean = [x / moment.mass for x in moment.first]
                    for i in range(n):
                        grad[i] += mean[i]
                        for j in range(n):
                            info[i][j] += (moment.second[i][j] / moment.mass
                                           - mean[i] * mean[j])
                loss_terms.append(loss)
                grad_terms.append(grad)
                info_terms.append(info)
                residual_plan[key][time] = (offset, risk_moment,
                                            event_moment, count)
        penalty = 0.5 * self.ridge * fsum(x * x for x in beta)
        loss = fsum(loss_terms) + penalty
        gradient = tuple(fsum(g[i] for g in grad_terms) + self.ridge * beta[i]
                         for i in range(n))
        information = tuple(
            tuple(fsum(m[i][j] for m in info_terms)
                  + (self.ridge if i == j else 0.0)
                  for j in range(n))
            for i in range(n))
        return Terms(loss, gradient, information), residual_plan

    def robust_covariance(self, beta):
        """Subject-clustered sandwich; split subjects are reassembled by id."""
        terms, plan = self.evaluate(beta)
        n = self.dimension
        bread = tuple(
            solve(terms.information,
                  tuple(1.0 if i == j else 0.0 for i in range(n)))
            for j in range(n))
        subject = {}
        for site in self.sites:
            for sid, score in site.subject_scores(beta, plan).values.items():
                if sid not in subject:
                    subject[sid] = [0.0] * n
                for j in range(n):
                    subject[sid][j] += score[j]
        projected = [
            tuple(fsum(a * b for a, b in zip(row, score)) for row in bread)
            for score in subject.values()
        ]
        meat = tuple(
            tuple(fsum(row[i] * row[j] for row in projected)
                  for j in range(n))
            for i in range(n))
        return bread, meat, tuple(sorted(subject))

    def robust_standard_errors(self, beta):
        _bread, meat, _ = self.robust_covariance(beta)
        return tuple(sqrt(meat[i][i]) for i in range(self.dimension))
