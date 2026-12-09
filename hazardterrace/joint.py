"""Joint fleet failure probabilities under shared gamma batch frailties."""
from dataclasses import dataclass
from itertools import combinations
from math import exp, expm1, fsum, isfinite, log
from .frailty import as_frailty
from .survival import cumulative_hazard

@dataclass(frozen=True)
class FleetMember:
    """A device present at the prediction time.

    ``key`` identifies the device across sites; ``batch`` names the production
    batch whose devices share one gamma-distributed hazard multiplier; and
    ``features`` are the covariates supplied by the prediction query, used for
    the forecast interval.
    """
    key: str
    batch: str
    features: tuple
    def __post_init__(self):
        object.__setattr__(self, 'features', tuple(self.features))
        if not self.key or not self.batch or not self.features:
            raise ValueError('invalid fleet member')
        if not all(map(isfinite, self.features)):
            raise ValueError('invalid covariates')

@dataclass(frozen=True)
class BatchPrediction:
    batch: str
    devices: tuple
    probability: float
    no_failure_probability: float
    one_failure_probability: float

@dataclass(frozen=True)
class FleetPrediction:
    probability: float
    no_failure_probability: float
    one_failure_probability: float
    batches: tuple
    device_probabilities: tuple

def _history(cohort):
    by_subject = {}
    for row in cohort.rows:
        by_subject.setdefault(row.subject, []).append(row)
    return {subject: tuple(sorted(rows, key=lambda r: (r.start, r.stop)))
            for subject, rows in by_subject.items()}

def _increments(model):
    return {key: model.increments(key) for key, _ in model.baselines}

def _past_exposure(model, increments, rows, now):
    """Exposure from actual entry through the prediction time.

    Follow-up must be unbroken up to ``now``; a failure at or before the
    prediction time contradicts the conditioning event.  Each follow-up
    segment contributes its own recorded covariates, so the exposure reflects
    the detail kept at each site.
    """
    strata = {row.stratum for row in rows}
    if len(strata) != 1:
        raise ValueError('inconsistent subject history')
    stratum = strata.pop()
    if stratum not in increments:
        raise ValueError('unknown stratum')
    entry = rows[0].start
    if now < entry:
        raise ValueError('prediction time before entry')
    total = 0.0
    covered = entry
    started = False
    for row in rows:
        if row.start > now:
            break
        if started and row.start > covered:
            raise ValueError('follow-up gap before prediction time')
        if row.event and row.stop <= now:
            raise ValueError('device failed before prediction time')
        high = min(row.stop, now)
        if high > row.start:
            total += cumulative_hazard(increments[stratum], model.coefficients,
                                       row.features, row.start, high)
        covered = max(covered, high)
        started = True
        if covered >= now:
            break
    if covered < now:
        raise ValueError('follow-up does not reach prediction time')
    return stratum, total

def _future_exposure(model, increments, stratum, features, now, horizon):
    if stratum not in increments:
        raise ValueError('unknown stratum')
    return cumulative_hazard(increments[stratum], model.coefficients,
                             features, now, horizon)

def _plan(model, cohort, members, now, horizon):
    if not members:
        raise ValueError('empty fleet')
    if not isfinite(now) or not isfinite(horizon) or horizon <= now:
        raise ValueError('invalid prediction window')
    keys = [member.key for member in members]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate fleet member')
    histories = _history(cohort)
    increments = _increments(model)
    batches = {}
    for member in members:
        rows = histories.get(member.key)
        if rows is None:
            raise ValueError('unknown fleet member')
        stratum, past = _past_exposure(model, increments, rows, now)
        future = _future_exposure(model, increments, stratum, member.features,
                                  now, horizon)
        batches.setdefault(member.batch, []).append((member.key, past, future))
    return {batch: tuple(entries) for batch, entries in sorted(batches.items())}

def _log_laplace(gamma, past, argument):
    """log E[exp(-argument * Z)] under the posterior gamma multiplier."""
    if not isfinite(past) or past < 0:
        raise ValueError('invalid posterior exposure')
    remaining = gamma.rate + past
    if not isfinite(argument) or argument < 0:
        raise ValueError('invalid laplace argument')
    return gamma.shape * (log(remaining) - log(remaining + argument))

def _logsumexp(values):
    finite = [value for value in values if value != float('-inf')]
    if not finite:
        return float('-inf')
    high = max(finite)
    if high == float('inf'):
        return high
    return high + log(fsum(exp(value - high) for value in finite))

def _batch_terms(gamma, past, future):
    """Return log P(no failure) and log P(exactly one failure) in this batch.

    Given the shared multiplier the devices are independent.  With L the
    posterior Laplace transform of the multiplier, P0 = L(B) and
    P1 = sum_i (L(B-F_i) - L(B)), so both follow from aggregate hazard sums
    without enumerating which devices fail.  Each term is ratioed against P0
    as delta_i = -shape * log(1 - F_i/(rate + B + total)), which is evaluated
    with a difference of logs to avoid cancellation near one.
    """
    infinite = sum(1 for value in future if value == float('inf'))
    if infinite >= 2:
        return float('-inf'), float('-inf')
    finite_total = fsum(value for value in future if value != float('inf'))
    log_none = _log_laplace(gamma, past, finite_total) if infinite == 0 else float('-inf')
    if infinite == 1:
        return log_none, _log_laplace(gamma, past, finite_total)
    total = finite_total
    log_terms = []
    if total > 0:
        denominator = gamma.rate + past + total
        for value in future:
            if value <= 0:
                continue
            remainder = denominator - value
            if remainder <= 0:
                continue
            delta = gamma.shape * (log(denominator) - log(remainder))
            if delta <= 0:
                continue
            log_terms.append(delta + log(-expm1(-delta)))
    log_one = log_none + _logsumexp(log_terms) if log_terms else float('-inf')
    return log_none, log_one

def _clamp(value):
    return 0.0 if value < 0 else 1.0 if value > 1 else value

def joint_probability(model, cohort, members, now, horizon, frailty, details=True):
    """Probability that at least two fleet devices fail in (now, horizon].

    Every device is conditioned to have survived from its actual entry time
    through ``now``.  The published baseline and coefficients supply the
    hazard; forecasting covariates come from the query.  Each production batch
    has one gamma-distributed hazard multiplier, independent across batches
    and independent across devices once that multiplier is fixed.  The query
    needs only per-batch hazard sums, so a fleet too large to enumerate
    failure sets can still be answered in time linear in the fleet size.

    Set ``details`` to false to skip the per-batch and per-device breakdowns;
    this keeps memory bounded when the fleet is very large.
    """
    return _query(model, _plan(model, cohort, members, now, horizon), frailty,
                  details)

def joint_probability_shards(model, shards, members, now, horizon, frailty, details=True):
    """Query a fleet whose follow-up detail is still stored at each site.

    ``shards`` are per-site cohorts.  They are combined by subject so a device
    recorded at several sites is treated as one unit, exactly as in the
    centralised query.
    """
    from .shards import combine
    return joint_probability(model, combine(shards), members, now, horizon,
                             frailty, details)

def _query(model, plan, frailty, details=True):
    """Evaluate a planned fleet: closed form over per-batch hazard sums."""
    gamma = as_frailty(frailty)
    log_none_batch, log_one_batch = [], []
    batch_results, device_probabilities = [], []
    for batch, entries in plan.items():
        past = fsum(entry[1] for entry in entries)
        future = [entry[2] for entry in entries]
        log_none, log_one = _batch_terms(gamma, past, future)
        log_none_batch.append(log_none)
        log_one_batch.append(log_one)
        if details:
            none = exp(log_none) if log_none != float('-inf') else 0.0
            one = exp(log_one) if log_one != float('-inf') else 0.0
            at_least_two = _clamp(-expm1(log_none) - one)
            batch_results.append(BatchPrediction(batch,
                                                 tuple(entry[0] for entry in entries),
                                                 at_least_two, none, one))
            for key, _, value in entries:
                log_survival = _log_laplace(gamma, past, value)
                device_probabilities.append((key, _clamp(-expm1(log_survival))))
    log_none_total, log_one_total = _total_logs(log_none_batch, log_one_batch)
    none = exp(log_none_total) if log_none_total != float('-inf') else 0.0
    one = exp(log_one_total) if log_one_total != float('-inf') else 0.0
    probability = _clamp(-expm1(log_none_total) - one)
    return FleetPrediction(probability, none, one, tuple(batch_results),
                           tuple(device_probabilities))

def _total_logs(log_none_batch, log_one_batch):
    """Combine independent batches: total P0 and P(exactly one failure).

    The exact-one event picks one batch to have one failure; the other batches
    contribute their no-failure mass.  Prefix/suffix sums keep this linear in
    the number of batches.
    """
    prefix = [0.0]
    for value in log_none_batch:
        prefix.append(prefix[-1] + value)
    suffix = [0.0]
    for value in reversed(log_none_batch):
        suffix.append(suffix[-1] + value)
    suffix.reverse()
    log_none = prefix[-1]
    log_one = _logsumexp(log_one_batch[i] + prefix[i] + suffix[i + 1]
                         for i in range(len(log_one_batch)))
    return log_none, log_one

def _enumerated_batch(gamma, past, future, limit):
    """Enumerate every failure subset in one batch and return its distribution."""
    n = len(future)
    if n > limit:
        raise ValueError('batch too large for failure-set enumeration')
    if any(value == float('inf') for value in future):
        raise ValueError('unbounded hazard cannot be enumerated')
    distribution = [0.0] * (n + 1)
    for size in range(n + 1):
        for failed in combinations(range(n), size):
            outside = fsum(value for index, value in enumerate(future)
                           if index not in failed)
            weight = 0.0
            for count in range(size + 1):
                for shared in combinations(failed, count):
                    argument = outside + fsum(future[index] for index in shared)
                    term = gamma.posterior_laplace(past, argument)
                    weight += term if count % 2 == 0 else -term
            distribution[size] += weight
    return distribution

def enumerated_probability(model, cohort, members, now, horizon, frailty,
                           least=2, max_batch=10):
    """Centralised check: explicitly enumerate each batch's failure subsets.

    This is the brute-force accounting of the same joint model and is only
    practical for small batches.  The production query is
    :func:`joint_probability`.
    """
    if least < 1:
        raise ValueError('invalid failure count')
    gamma = as_frailty(frailty)
    plan = _plan(model, cohort, members, now, horizon)
    distribution = [1.0]
    for entries in plan.values():
        past = fsum(entry[1] for entry in entries)
        future = [entry[2] for entry in entries]
        local = _enumerated_batch(gamma, past, future, max_batch)
        merged = [0.0] * (len(distribution) + len(local) - 1)
        for i, left in enumerate(distribution):
            for j, right in enumerate(local):
                merged[i + j] += left * right
        distribution = merged
    return _clamp(1.0 - fsum(distribution[:least]))
