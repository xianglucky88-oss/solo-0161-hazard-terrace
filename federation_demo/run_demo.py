"""End-to-end check: distributed stratified Cox must equal the pooled fit.

Scenario encoded here mirrors the operational constraints in the brief:

* three centres each keep their own follow-up detail (LocalSite cohorts);
* one subject's adjacent intervals can be owned by different centres;
* delayed-entry intervals (start > 0) only enter risk sets while active;
* failure times are rounded onto a coarse grid, so the same event instant
  carries failures recorded at different centres and must share one Efron
  denominator.

Run from the repository root:

    python3 -B federation_demo/run_demo.py
"""
import os
import random
import sys
from math import fsum, isclose, exp, log, sqrt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hazardterrace.records import Observation
from hazardterrace.cohort import Cohort
from hazardterrace.shards import combine
from hazardterrace.training import fit
from hazardterrace.objective import evaluate
from hazardterrace.uncertainty import covariance, standard_errors
from hazardterrace.sandwich import sandwich
from hazardterrace.federation import Coordinator, LocalSite
from hazardterrace.federated_training import fit_federated

CENTERS = ('north', 'south', 'east')
STRATA = ('mill', 'yard')
TRUE_BETA = (0.8, -0.6)


def build_records(rng, n_subjects=360):
    """Build (start, stop, event) counting-process rows with late entry."""
    records = []
    for sid in range(n_subjects):
        subject = f's{sid:04d}'
        stratum = STRATA[sid % len(STRATA)]
        x1 = rng.gauss(0.0, 1.0)
        x2 = rng.gauss(0.0, 1.0)
        features = (x1, x2)
        entry = rng.choice((0.0, 0.0, 1.0, 2.0))      # frequent delayed entry
        scale = exp(TRUE_BETA[0] * x1 + TRUE_BETA[1] * x2)
        raw_stop = entry + rng.expovariate(0.35 * scale)
        stop = min(12.0, round(raw_stop))             # coarse grid -> ties
        if stop <= entry:
            stop = entry + 1.0
        event = stop < 12.0 and rng.random() < 0.75
        cuts = {entry, stop}
        if rng.random() < 0.6:                         # split into two intervals
            cut = entry + rng.randint(1, max(1, int(stop - entry)))
            if entry < cut < stop:
                cuts.add(cut)
        grid = sorted(cuts)
        for a, b in zip(grid, grid[1:]):
            terminal = (b == stop)
            records.append(Observation(
                subject, stratum, float(a), float(b),
                terminal and event, features))
    return records


def partition(records, rng):
    """Assign every interval independently; a subject may span centres."""
    buckets = {c: [] for c in CENTERS}
    for row in records:
        buckets[rng.choice(CENTERS)].append(row)
    return {name: Cohort(tuple(rows)) for name, rows in buckets.items() if rows}


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def main():
    rng = random.Random(20261209)
    records = build_records(rng)
    shards = partition(records, rng)
    pooled = combine(tuple(shards.values()))

    split_subjects = {
        row.subject for row in records
        if len({owner for owner, rows in shards.items()
                if any(r.subject == row.subject for r in rows.rows)}) > 1
    }
    event_times = {}
    for row in records:
        if row.event:
            event_times.setdefault(row.stratum, {}).setdefault(row.stop, 0)
            event_times[row.stratum][row.stop] += 1
    cross_center_ties = []
    for stratum, times in event_times.items():
        for t, d in times.items():
            owners = {owner for owner, rows in shards.items()
                      if any(r.event and r.stratum == stratum and r.stop == t
                             for r in rows.rows)}
            if d > 1 and len(owners) > 1:
                cross_center_ties.append((stratum, t, d, sorted(owners)))

    print('== cohort geometry ==')
    print('subjects            :', len({r.subject for r in records}))
    print('intervals           :', len(records))
    print('events              :', sum(r.event for r in records))
    print('late-entry intervals:', sum(r.start > 0.0 for r in records))
    print('subjects split across centres:', len(split_subjects))
    print('cross-centre tied instants  :', len(cross_center_ties))
    print('  example:', cross_center_ties[:3])
    print('per-centre rows     :',
          {name: len(cohort.rows) for name, cohort in shards.items()})

    # ---- central reference -------------------------------------------------
    central = fit(pooled, method='efron', ridge=0.1)
    assert central.converged
    central_se_naive = standard_errors(covariance(pooled, central.coefficients))
    central_robust = sandwich(pooled, central.coefficients, ridge=0.1)
    central_se_robust = standard_errors(central_robust)

    # ---- federated fit -----------------------------------------------------
    sites = [LocalSite(name, cohort) for name, cohort in shards.items()]
    coordinator = Coordinator(sites, method='efron', ridge=0.1)
    fed = fit_federated(coordinator)
    assert fed.converged
    fed_terms, _ = coordinator.evaluate(fed.coefficients)
    pooled_terms = evaluate(pooled, fed.coefficients, method='efron', ridge=0.1)
    bread, meat, fed_subjects = coordinator.robust_covariance(fed.coefficients)
    fed_se_robust = tuple(sqrt(meat[i][i]) for i in range(coordinator.dimension))
    fed_se_naive = tuple(sqrt(bread[i][i]) for i in range(coordinator.dimension))

    print()
    print('== convergence ==')
    print('central iterations :', central.iterations)
    print('federated iterations:', fed.iterations)
    print('trace max |diff|    :',
          max(abs(a - b) for a, b in zip(central.history, fed.history)))

    print()
    print('== shared coefficients (Efron stratified Cox) ==')
    header = f"{'coef':>6} {'central':>14} {'federated':>14} {'|diff|':>12}"
    print(header)
    for j, (a, b) in enumerate(zip(central.coefficients, fed.coefficients)):
        print(f"beta{j:>2} {a:>14.10f} {b:>14.10f} {abs(a-b):>12.2e}")

    print()
    print('== subject-clustered robust uncertainty ==')
    print(header.replace('coef', 'name').replace('central', 'central SE')
          .replace('federated', 'federated SE'))
    for j, (a, b) in enumerate(zip(central_se_robust, fed_se_robust)):
        print(f"rSE{j:>2} {a:>14.10f} {b:>14.10f} {abs(a-b):>12.2e}")
    print('model-based SE (information inverse)')
    for j, (a, b) in enumerate(zip(central_se_naive, fed_se_naive)):
        print(f"mSE{j:>2} {a:>14.10f} {b:>14.10f} {abs(a-b):>12.2e}")

    # ---- hard assertions ---------------------------------------------------
    print()
    print('== assertions ==')
    checks = {
        'coefficients match pooled fit':
            max_abs(central.coefficients, fed.coefficients) < 1e-12,
        'objective value matches at beta':
            isclose(fed_terms.loss, pooled_terms.loss, abs_tol=1e-12),
        'gradient matches pooled objective':
            max_abs(fed_terms.gradient, pooled_terms.gradient) < 1e-12,
        'information matches pooled objective':
            max(max(abs(a-b) for a, b in zip(r1, r2))
                for r1, r2 in zip(fed_terms.information,
                                  pooled_terms.information)) < 1e-12,
        'robust SE matches pooled sandwich':
            max_abs(central_se_robust, fed_se_robust) < 1e-12,
        'naive SE matches pooled information inverse':
            max_abs(central_se_naive, fed_se_naive) < 1e-12,
        'all subjects reassembled for clustering':
            set(fed_subjects) == {r.subject for r in records},
        'federated iteration trace matches to tolerance':
            len(central.history) == len(fed.history)
            and all(isclose(a, b, rel_tol=1e-12, abs_tol=1e-10)
                    for a, b in zip(central.history, fed.history)),
    }
    # Score closure: summed subject scores equal the unpenalised pooled score.
    _, closure_plan = coordinator.evaluate(fed.coefficients)
    summed = [0.0] * coordinator.dimension
    for site in sites:
        for score in site.subject_scores(fed.coefficients,
                                         closure_plan).values.values():
            for j in range(coordinator.dimension):
                summed[j] += score[j]
    pooled_unpen = evaluate(pooled, fed.coefficients, method='efron', ridge=0.0)
    checks['subject scores close to unpenalised pooled score'] = all(
        isclose(summed[j], -pooled_unpen.gradient[j], abs_tol=1e-10)
        for j in range(coordinator.dimension))

    ok = True
    for label, passed in checks.items():
        print(('PASS' if passed else 'FAIL'), '-', label)
        ok = ok and passed
    if not ok:
        raise SystemExit(1)

    # Breslow path gets the same equality guarantee as a secondary check.
    b_central = fit(pooled, method='breslow', ridge=0.1)
    b_coord = Coordinator([LocalSite(name, cohort) for name, cohort in
                           shards.items()], method='breslow', ridge=0.1)
    b_fed = fit_federated(b_coord)
    assert max_abs(b_central.coefficients, b_fed.coefficients) < 1e-12
    print('PASS - breslow coefficients match pooled fit')


if __name__ == '__main__':
    main()
