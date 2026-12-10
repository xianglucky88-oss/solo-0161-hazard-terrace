"""Signed robust score statistics for time-varying effects.

For each indicator group a time-trend covariate z_i(t)=g(t)*x_i is added to
the reference constant-effect Cox model.  At the fitted unpenalized
coefficients the efficient score of the trend coefficient and its
cluster-robust (subject-level) variance give a signed score statistic.  The
same stratified risk sets and Efron (or Breslow) tied-event convention as the
reference fit are used, and the uncertainty of the fitted reference
coefficients is propagated through the joint observed information.
"""
from dataclasses import dataclass
from math import exp, fsum, log
from .strata import groups
from .events import failures
from .membership import at_risk
from .risk import predictors
from .objective import evaluate
from .cholesky import factor


def trend_value(kind, time, ranks):
    """Evaluate a deterministic, center-independent time transform g(t)."""
    if kind == 'linear':
        return float(time)
    if kind == 'log':
        if time <= 0:
            raise ValueError('log transform needs positive event times')
        return log(time)
    if kind == 'rank':
        if time not in ranks:
            raise KeyError('event time missing from global rank table')
        return float(ranks[time])
    raise ValueError('unknown time trend')


def event_ranks(cohort):
    """Scaled rank (index divided by the number of distinct failure instants).

    Only distinct failure instants are ranked, so tied failures share one
    rank entry and every center builds the same mapping from shared times.
    """
    times = sorted({row.stop for row in cohort.rows if row.event})
    count = len(times)
    return {time: (index + 1.0) / count for index, time in enumerate(times)}


def _trend_feature(row, indices, kind, time, ranks):
    value = trend_value(kind, time, ranks)
    return tuple(value * row.features[index] for index in indices)


def _collect(rows, z_values, scores, offset, width):
    """Zeroth, first (z) and second (z outer z) weighted moments."""
    weights = [exp(scores[row] - offset) for row in rows]
    mass = fsum(weights)
    first = tuple(fsum(w * z_values[row][k] for w, row in zip(weights, rows))
                  for k in range(width))
    second = tuple(tuple(fsum(w * z_values[row][k] * z_values[row][j]
                              for w, row in zip(weights, rows))
                         for j in range(width)) for k in range(width))
    return mass, first, second


@dataclass(frozen=True)
class TrendSpec:
    """A group of reference-model indicators paired with one time trend."""
    name: str
    indices: tuple
    kind: str

    def __post_init__(self):
        object.__setattr__(self, "indices", tuple(self.indices))
        if not self.name:
            raise ValueError('trend needs a name')
        if not self.indices or len(set(self.indices)) != len(self.indices):
            raise ValueError('trend needs distinct indicator positions')
        if any(not isinstance(index, int) for index in self.indices):
            raise ValueError('indicator positions must be integers')
        if self.kind not in ('linear', 'log', 'rank'):
            raise ValueError('unknown time trend')


@dataclass(frozen=True)
class TrendSummary:
    """Everything one center can share without exposing follow-up rows."""
    spec: TrendSpec
    subject_scores: dict
    width: int
    info_xx: tuple
    info_xz: tuple
    info_zz: tuple


def local_summary(cohort, beta, spec, method='efron', ranks=None):
    """Accumulate subject score residuals and joint information locally.

    The returned summary contains per-subject aggregate score vectors and
    information matrices only; no follow-up interval leaves the center.
    """
    evaluate(cohort, beta, method, 0.0)
    dimension = cohort.dimension
    indices = spec.indices
    if min(indices) < 0 or max(indices) >= dimension:
        raise ValueError('trend indicator outside model dimension')
    width = len(indices)
    if ranks is None:
        ranks = event_ranks(cohort)
    score_x = {row.subject: [0.0] * dimension for row in cohort.rows}
    score_z = {row.subject: [0.0] * width for row in cohort.rows}
    info_xx = [[0.0] * dimension for _ in range(dimension)]
    info_xz = [[0.0] * width for _ in range(dimension)]
    info_zz = [[0.0] * width for _ in range(width)]
    for rows in groups(cohort).values():
        scores = predictors(rows, beta)
        for time, tied in failures(rows):
            active = at_risk(rows, time)
            failed = set(tied)
            z_risk = {row: _trend_feature(row, indices, spec.kind, time, ranks)
                      for row in active}
            z_event = {row: z_risk[row] for row in tied}
            scale = max(scores[row] for row in active)
            risk_mass, risk_first, risk_second = _collect(active, z_risk, scores, scale, width)
            event_mass, event_first, event_second = _collect(tied, z_event, scores, scale, width)
            count = len(tied)
            for row in tied:
                subject = row.subject
                for coordinate, value in enumerate(row.features):
                    score_x[subject][coordinate] += value
                for coordinate, value in enumerate(z_event[row]):
                    score_z[subject][coordinate] += value
            for step in range(count):
                fraction = step / count if method == 'efron' else 0.0
                mass = risk_mass - fraction * event_mass
                first_z = tuple(risk_first[k] - fraction * event_first[k]
                                for k in range(width))
                second_z = tuple(tuple(risk_second[k][j] - fraction * event_second[k][j]
                                       for j in range(width)) for k in range(width))
                mean_z = [first_z[k] / mass for k in range(width)]
                mean_x = [0.0] * dimension
                cross = [[0.0] * width for _ in range(dimension)]
                weighted_xx = [[0.0] * dimension for _ in range(dimension)]
                for row in active:
                    weight = exp(scores[row] - scale)
                    if row in failed:
                        weight *= 1.0 - fraction
                    share = weight / mass
                    subject = row.subject
                    for coordinate, value in enumerate(row.features):
                        score_x[subject][coordinate] -= share * value
                        mean_x[coordinate] += share * value
                    for coordinate, value in enumerate(z_risk[row]):
                        score_z[subject][coordinate] -= share * value
                    for i, x_value in enumerate(row.features):
                        for coordinate, z_value in enumerate(z_risk[row]):
                            cross[i][coordinate] += share * x_value * z_value
                        for j in range(dimension):
                            weighted_xx[i][j] += share * x_value * row.features[j]
                for i in range(dimension):
                    for j in range(dimension):
                        info_xx[i][j] += weighted_xx[i][j] - mean_x[i] * mean_x[j]
                    for k in range(width):
                        info_xz[i][k] += cross[i][k] - mean_x[i] * mean_z[k]
                for k in range(width):
                    for j in range(width):
                        info_zz[k][j] += second_z[k][j] / mass - mean_z[k] * mean_z[j]
    return TrendSummary(
        spec,
        {subject: (tuple(score_x[subject]), tuple(score_z[subject]))
         for subject in score_x},
        width,
        tuple(tuple(row) for row in info_xx),
        tuple(tuple(row) for row in info_xz),
        tuple(tuple(row) for row in info_zz),
    )


def _inverse(matrix):
    n = len(matrix)
    lower = factor(matrix)
    columns = []
    for target in range(n):
        rhs = tuple(1.0 if index == target else 0.0 for index in range(n))
        y = [0.0] * n
        for i in range(n):
            y[i] = (rhs[i] - fsum(lower[i][j] * y[j] for j in range(i))) / lower[i][i]
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - fsum(lower[j][i] * x[j] for j in range(i + 1, n))) / lower[i][i]
        columns.append(tuple(x))
    return tuple(tuple(columns[j][i] for j in range(n)) for i in range(n))


@dataclass(frozen=True)
class TrendResult:
    name: str
    kind: str
    indices: tuple
    statistic: object
    score: object
    robust_variance: object
    model_variance: object
    estimable: bool
    reason: str


def _robust_statistics(summary, subject_scores):
    """Adjust subject fluctuations for fitted beta and build robust scores."""
    info_xx = summary.info_xx
    info_xz = summary.info_xz
    info_zz = summary.info_zz
    dimension = len(info_xx)
    width = summary.width
    try:
        inv_xx = _inverse(info_xx)
    except ArithmeticError:
        return None, 'reference information not positive definite'
    # Efficient-information Schur complement: I_zz - I_zx I_xx^-1 I_xz.
    schur = [[info_zz[k][j]
              - fsum(info_xz[i][k] * fsum(inv_xx[i][h] * info_xz[h][j]
                                          for h in range(dimension))
                     for i in range(dimension))
              for j in range(width)] for k in range(width)]
    try:
        factor(schur)
    except ArithmeticError:
        return None, 'trend not distinguishable from constant effect'
    # b_i = U_zi - I_zx I_xx^-1 U_xi, the beta-corrected subject fluctuation.
    adjusted = {}
    for subject, (u_x, u_z) in subject_scores.items():
        projected = tuple(fsum(inv_xx[i][h] * u_x[h] for h in range(dimension))
                          for i in range(dimension))
        adjusted[subject] = tuple(
            u_z[k] - fsum(info_xz[i][k] * projected[i] for i in range(dimension))
            for k in range(width))
    meat = [[fsum(adjusted[subject][k] * adjusted[subject][j]
                  for subject in adjusted)
             for j in range(width)] for k in range(width)]
    total_score = tuple(fsum(adjusted[subject][k] for subject in adjusted)
                        for k in range(width))
    return {
        'score': total_score,
        'meat': tuple(tuple(row) for row in meat),
        'schur': tuple(tuple(row) for row in schur),
        'adjusted': adjusted,
    }, ''


def diagnose(summary, tolerance=1e-10):
    """Signed robust score statistic from one merged local summary."""
    computed, reason = _robust_statistics(summary, summary.subject_scores)
    if computed is None:
        return TrendResult(summary.spec.name, summary.spec.kind, summary.spec.indices,
                           None, None, None, None, False, reason)
    width = summary.width
    statistic, robust_variance = [], []
    for k in range(width):
        variance = computed['meat'][k][k]
        if variance <= tolerance:
            statistic.append(None)
            robust_variance.append(None)
        else:
            robust_variance.append(variance)
            statistic.append(computed['score'][k] / variance ** 0.5)
    model_variance = tuple(computed['schur'][k][k] for k in range(width))
    estimable = all(value is not None for value in statistic)
    if not estimable:
        reason = 'corrected subject-level robust fluctuation is zero'
    return TrendResult(
        summary.spec.name, summary.spec.kind, summary.spec.indices,
        tuple(statistic), tuple(computed['score']),
        tuple(robust_variance), model_variance, estimable, reason,
    )


def cohort_diagnosis(cohort, beta, specs, method='efron'):
    """Convenience entry point that reproduces the centralized calculation."""
    from .federated import merge_summaries
    ranks = event_ranks(cohort)
    summaries = [local_summary(cohort, beta, spec, method, ranks) for spec in specs]
    return tuple(diagnose(merge_summaries([summary])) for summary in summaries)
