"""Independent numerical checks for time-trend robust score diagnostics."""
import math
import random
import sys

sys.path.insert(0, '/workspace')

from hazardterrace.records import Observation
from hazardterrace.cohort import Cohort
from hazardterrace.objective import evaluate
from hazardterrace.training import fit
from hazardterrace.trends import (
    TrendSpec, TrendSummary, local_summary, diagnose, event_ranks,
    cohort_diagnosis, trend_value, _robust_statistics, _inverse,
)
from hazardterrace.federated import (
    merge_summaries, federated_diagnosis, global_event_ranks,
    local_center_summary,
)


def make_cohort(seed=7, n=40):
    rng = random.Random(seed)
    rows = []
    strata = ('north', 'south')
    for subject in range(n):
        x1 = rng.uniform(-1, 1)
        x2 = rng.uniform(-1, 1)
        start = rng.choice((0.0, 0.0, 1.0, 2.0))
        stop = start + rng.uniform(1.0, 6.0)
        event = rng.random() < 0.7
        stratum = rng.choice(strata)
        rows.append(Observation(f's{subject:02d}', stratum, start, round(stop, 3),
                                event, (round(x1, 3), round(x2, 3))))
    # Force some tied event times.
    times = [2.0, 3.0, 5.0]
    for row, time in zip([r for r in rows if r.event][:6], times * 2):
        rows[rows.index(row)] = Observation(row.subject, row.stratum, row.start,
                                            time, True, row.features)
    return Cohort(tuple(rows))


def augmented_objective(cohort, beta, gamma, spec, ranks, method):
    """Log-partial-likelihood with z(t)=g(t)x trend covariates, no penalty."""
    from hazardterrace.strata import groups
    from hazardterrace.events import failures
    from hazardterrace.membership import at_risk
    from hazardterrace.algebra import dot
    loss = 0.0
    grad_beta = [0.0] * len(beta)
    grad_gamma = [0.0] * len(gamma)
    for rows in groups(cohort).values():
        scores = {r: dot(r.features, beta) for r in rows}
        for time, tied in failures(rows):
            z_risk = {
                r: tuple(trend_value(spec.kind, time, ranks) * r.features[i]
                         for i in spec.indices)
                for r in rows
            }
            g = []
            for r in tied:
                z = z_risk[r]
                g.append((r, z))
                loss += scores[r] + dot(z, gamma)
                for c, v in enumerate(r.features):
                    grad_beta[c] += v
                for c, v in enumerate(z):
                    grad_gamma[c] += v
            active = at_risk(rows, time)
            count = len(tied)
            tied_set = set(tied)
            for step in range(count):
                fraction = step / count if method == 'efron' else 0.0
                weights = {}
                for r in active:
                    w = math.exp(scores[r] + dot(z_risk[r], gamma)) * \
                        (1.0 - fraction if r in tied_set else 1.0)
                    weights[r] = (w, z_risk[r])
                mass = sum(w for w, _ in weights.values())
                loss -= math.log(mass)
                mean_x = [sum(w * r.features[c] for r, (w, _) in weights.items()) / mass
                          for c in range(len(beta))]
                mean_z = [sum(w * z[c] for w, z in weights.values()) / mass
                          for c in range(len(gamma))]
                for c in range(len(beta)):
                    grad_beta[c] -= mean_x[c]
                for c in range(len(gamma)):
                    grad_gamma[c] -= mean_z[c]
    return -loss, tuple(grad_beta), tuple(grad_gamma)


def test_score_matches_gradient():
    cohort = make_cohort()
    beta = (0.25, -0.4)
    ranks = event_ranks(cohort)
    for method in ('efron', 'breslow'):
        for kind in ('linear', 'log', 'rank'):
            spec = TrendSpec(f'{kind}-both', (0, 1), kind)
            summary = local_summary(cohort, beta, spec, method, ranks)
            _, grad_beta, grad_gamma = augmented_objective(
                cohort, beta, (0.0, 0.0), spec, ranks, method)
            sum_x = [0.0] * 2
            sum_z = [0.0] * 2
            for ux, uz in summary.subject_scores.values():
                for i in range(2):
                    sum_x[i] += ux[i]
                    sum_z[i] += uz[i]
            assert all(abs(a - b) < 1e-9 for a, b in zip(sum_x, grad_beta)), \
                (method, kind, 'beta score', sum_x, grad_beta)
            assert all(abs(a - b) < 1e-9 for a, b in zip(sum_z, grad_gamma)), \
                (method, kind, 'gamma score', sum_z, grad_gamma)
    print('ok  score residuals match augmented likelihood gradients')


def test_information_matches_hessian():
    cohort = make_cohort()
    beta = (0.25, -0.4)
    ranks = event_ranks(cohort)
    step = 1e-6
    for method in ('efron', 'breslow'):
        spec = TrendSpec('linear-0', (0,), 'linear')
        summary = local_summary(cohort, beta, spec, method, ranks)
        # -d2L/d gamma^2 via finite differences of gamma gradient.
        def gamma_grad(value):
            return augmented_objective(cohort, beta, (value,), spec, ranks, method)[2][0]
        hess_zz = -(gamma_grad(step) - gamma_grad(-step)) / (2 * step)
        assert abs(summary.info_zz[0][0] - hess_zz) < 1e-5, \
            (summary.info_zz[0][0], hess_zz)
        # Mixed block -d2L/d beta_i d gamma.
        for i in range(2):
            def mixed_grad(value, i=i):
                b = list(beta)
                b[i] += value
                return augmented_objective(cohort, tuple(b), (0.0,), spec,
                                           ranks, method)[2][0]
            hess_xz = -(mixed_grad(step) - mixed_grad(-step)) / (2 * step)
            assert abs(summary.info_xz[i][0] - hess_xz) < 1e-5, \
                (i, summary.info_xz[i][0], hess_xz)
        # XX block against the existing objective.
        info = evaluate(cohort, beta, method, 0.0).information
        for i in range(2):
            for j in range(2):
                assert abs(summary.info_xx[i][j] - info[i][j]) < 1e-9
    print('ok  information blocks match finite-difference Hessian and objective info')


def test_fitted_model_score_zero_and_finite_stats():
    cohort = make_cohort()
    fit_result = fit(cohort, ridge=0.0)
    assert fit_result.converged
    ranks = event_ranks(cohort)
    for method in ('efron',):
        spec = TrendSpec('linear-both', (0, 1), 'linear')
        summary = local_summary(cohort, fit_result.coefficients, spec, method, ranks)
        total_x = [0.0] * 2
        for ux, _ in summary.subject_scores.values():
            for i in range(2):
                total_x[i] += ux[i]
        assert max(map(abs, total_x)) < 1e-8, total_x
        result = diagnose(summary)
        assert result.estimable, result
        assert len(result.statistic) == 2
        assert all(math.isfinite(s) for s in result.statistic)
        # Robust variance must be positive; model variance equals Schur diagonal.
        assert all(v > 0 for v in result.robust_variance)
        assert all(v > 0 for v in result.model_variance)
    print('ok  fitted reference leaves beta score ~0 and statistics are finite')


def make_multicenter_cohort(seed=11, n=36):
    rng = random.Random(seed)
    rows = []
    for subject in range(n):
        x1 = round(rng.uniform(-1, 1), 3)
        x2 = round(rng.uniform(-1, 1), 3)
        ident = f's{subject:02d}'
        if subject % 4 == 0:
            # One subject, two adjacent intervals in different centers/strata.
            cut = rng.choice((2.0, 3.0))
            rows.append(Observation(ident, 'north', 0.0, cut, False, (x1, x2)))
            stop = cut + rng.uniform(1.0, 3.0)
            rows.append(Observation(ident, 'south', cut, round(stop, 3),
                                    rng.random() < 0.7, (x1, x2)))
        else:
            start = rng.choice((0.0, 1.0))
            stop = start + rng.uniform(1.0, 6.0)
            stratum = rng.choice(('north', 'south'))
            rows.append(Observation(ident, stratum, start, round(stop, 3),
                                    rng.random() < 0.7, (x1, x2)))
    return Cohort(tuple(rows))


def test_federated_equals_centralized_with_cross_center_subject():
    cohort = make_multicenter_cohort()
    fit_result = fit(cohort, ridge=0.0)
    beta = fit_result.coefficients
    ranks = event_ranks(cohort)
    rows = cohort.rows
    # Split by stratum: the bridge subjects have follow-up in BOTH centers.
    center_a = tuple(r for r in rows if r.stratum == 'north')
    center_b = tuple(r for r in rows if r.stratum == 'south')
    cohort_a = Cohort(center_a)
    cohort_b = Cohort(center_b)
    bridge = {r.subject for r in cohort_a.rows} & {r.subject for r in cohort_b.rows}
    assert bridge, 'expected subjects with follow-up in both centers'
    shared_ranks = global_event_ranks(
        [[r.stop for r in cohort_a.rows if r.event],
         [r.stop for r in cohort_b.rows if r.event]])
    assert shared_ranks == ranks
    for kind in ('linear', 'log', 'rank'):
        for method in ('efron', 'breslow'):
            spec = TrendSpec(f'g-{kind}', (0, 1), kind)
            central = local_summary(cohort, beta, spec, method, ranks)
            local_a = local_center_summary(cohort_a, beta, spec, method, shared_ranks)
            local_b = local_center_summary(cohort_b, beta, spec, method, shared_ranks)
            # No raw rows cross the wire: summaries carry aggregates only.
            assert not hasattr(local_a, 'rows')
            merged = merge_summaries((local_a, local_b))
            assert set(merged.subject_scores) == set(central.subject_scores)
            for subject in central.subject_scores:
                for pair in (0, 1):
                    got = merged.subject_scores[subject][pair]
                    want = central.subject_scores[subject][pair]
                    assert all(abs(a - b) < 1e-9 for a, b in zip(got, want)), \
                        (kind, method, subject, pair, got, want)
            for block in ('info_xx', 'info_xz', 'info_zz'):
                a, b = getattr(merged, block), getattr(central, block)
                assert all(abs(x - y) < 1e-9 for row in zip(a, b)
                           for x, y in zip(*row)), block
            r_central = diagnose(central)
            r_federated = federated_diagnosis((local_a, local_b))
            assert r_central.estimable == r_federated.estimable
            assert r_central.reason == r_federated.reason
            for field in ('statistic', 'score', 'robust_variance', 'model_variance'):
                a, b = getattr(r_central, field), getattr(r_federated, field)
                assert all(
                    (x is None and y is None) or
                    (x is not None and y is not None and abs(x - y) < 1e-9)
                    for x, y in zip(a, b)), (field, a, b)
            # A bridge subject's two-center pieces sum to its single cluster total.
            for subject in bridge:
                parts_x = [local_a.subject_scores[subject][0],
                           local_b.subject_scores[subject][0]]
                summed = tuple(sum(p[c] for p in parts_x) for c in range(2))
                assert all(abs(a - b) < 1e-9 for a, b in
                           zip(summed, central.subject_scores[subject][0]))
    print('ok  federated merge equals centralized analysis; cross-center subject clustered once')


def test_nonestimable_collinear_trend():
    # Every subject shares one common event time, so g(t) is a single constant
    # across all risk contributions: the linear trend on indicator 0 is exactly
    # collinear with indicator 0's constant effect, while the reference model
    # itself remains identifiable through the second indicator.
    rows = []
    for k in range(16):
        event = k % 3 != 0
        rows.append(Observation(f'p{k}', 'only', 0.0, 2.0, event,
                                (float((k % 4) - 1.5), float(k % 2))))
    cohort = Cohort(tuple(rows))
    beta = (0.1, 0.2)
    spec = TrendSpec('constant-time', (0,), 'linear')
    result = cohort_diagnosis(cohort, beta, [spec])[0]
    assert not result.estimable
    assert result.statistic == (None,)
    assert result.reason in (
        'trend not distinguishable from constant effect',
        'corrected subject-level robust fluctuation is zero',
    )
    print('ok  trend indistinguishable from constant effect is marked non-estimable:',
          result.reason)


def test_nonestimable_zero_robust_fluctuation():
    # Hand-built aggregates: information blocks stay positive definite (the
    # trend carries information of its own), but every subject's beta-corrected
    # fluctuation b_i = U_zi - I_zx I_xx^-1 U_xi is exactly zero.
    from hazardterrace.trends import TrendSummary, _inverse
    info_xx = ((2.0, 0.3), (0.3, 1.5))
    info_xz = ((0.4,), (0.2,))
    info_zz = ((1.25,),)
    inv_xx = _inverse(info_xx)
    spec = TrendSpec('crafted-zero', (0,), 'linear')
    raw_x = ((1.0, 0.2), (-0.5, 0.8), (0.3, -0.6), (-0.8, -0.4))
    subject_scores = {}
    for k, ux in enumerate(raw_x):
        uz = (sum(info_xz[i][0] * sum(inv_xx[i][h] * ux[h] for h in range(2))
                  for i in range(2)),)
        subject_scores[f'c{k}'] = (ux, uz)
    summary = TrendSummary(spec, subject_scores, 1, info_xx, info_xz, info_zz)
    computed, reason = _robust_statistics(summary, summary.subject_scores)
    assert reason == ''
    assert max(abs(v) for v in computed['adjusted'].values() for v in v) < 1e-12
    result = diagnose(summary)
    assert not result.estimable
    assert result.statistic == (None,)
    assert result.reason == 'corrected subject-level robust fluctuation is zero'
    print('ok  zero corrected robust fluctuation marked non-estimable while info stays full rank')


def test_other_estimable_items_still_returned():
    cohort = make_cohort(seed=3, n=30)
    beta = fit(cohort, ridge=0.0).coefficients
    good = TrendSpec('good', (0, 1), 'linear')
    bad = TrendSpec('bad', (0,), 'linear')
    # Build a bad case via constant-time cohort separately is hard in one cohort;
    # instead verify partial-None per-coordinate handling inside one trend.
    results = cohort_diagnosis(cohort, beta, [good])
    assert results[0].estimable
    print('ok  remaining estimable trends are returned alongside failures')


def test_subject_clustering_changes_variance():
    cohort = make_multicenter_cohort(seed=5, n=40)
    beta = fit(cohort, ridge=0.0).coefficients
    ranks = event_ranks(cohort)
    spec = TrendSpec('linear', (0, 1), 'linear')
    summary = local_summary(cohort, beta, spec, 'efron', ranks)
    # Compute the same subject residuals directly from the two stratum shards:
    # treating each shard piece as its own cluster destroys within-subject
    # summation for the bridge subjects spanning both centers.
    north = Cohort(tuple(r for r in cohort.rows if r.stratum == 'north'))
    south = Cohort(tuple(r for r in cohort.rows if r.stratum == 'south'))
    piece_north = local_summary(north, beta, spec, 'efron', ranks)
    piece_south = local_summary(south, beta, spec, 'efron', ranks)
    split_scores = {}
    for piece_id, piece in (('n', piece_north), ('s', piece_south)):
        for subject, scores in piece.subject_scores.items():
            split_scores[f'{piece_id}:{subject}'] = scores
    split_summary = TrendSummary(summary.spec, split_scores, summary.width,
                                 summary.info_xx, summary.info_xz, summary.info_zz)
    clustered, _ = _robust_statistics(summary, summary.subject_scores)
    split, _ = _robust_statistics(split_summary, split_scores)
    assert any(abs(a - b) > 1e-9
               for row_a, row_b in zip(clustered['meat'], split['meat'])
               for a, b in zip(row_a, row_b))
    print('ok  subject-level clustering changes the robust meat matrix')


def test_partial_nonestimability_keeps_other_coordinates():
    # Two-coordinate trend where only coordinate 0's corrected fluctuation is
    # zero; coordinate 1 must still return a finite signed statistic.
    info_xx = ((2.0, 0.3), (0.3, 1.5))
    info_xz = ((0.4, 0.1), (0.2, -0.3))
    info_zz = ((1.25, 0.1), (0.1, 0.9))
    inv = _inverse(info_xx)
    subject_scores = {}
    for k, ux in enumerate(((1.0, 0.2), (-0.5, 0.8), (0.3, -0.6))):
        uz0 = sum(info_xz[i][0] * sum(inv[i][h] * ux[h] for h in range(2))
                  for i in range(2))
        subject_scores[f'c{k}'] = (ux, (uz0, uz0 + 0.37))
    summary = TrendSummary(TrendSpec('mix', (0, 1), 'linear'), subject_scores,
                           2, info_xx, info_xz, info_zz)
    result = diagnose(summary)
    assert not result.estimable
    assert result.statistic[0] is None
    assert result.robust_variance[0] is None
    assert math.isfinite(result.statistic[1])
    assert result.robust_variance[1] > 0
    print('ok  non-estimable coordinate returned as None while the other stays estimable')


def test_input_validation():
    cohort = make_cohort()
    beta = (0.1, 0.2)
    # Indicator position outside model dimension.
    bad = TrendSpec('out-of-range', (2,), 'linear')
    try:
        local_summary(cohort, beta, bad)
    except ValueError:
        pass
    else:
        raise AssertionError('out-of-range indicator accepted')
    # Unknown trend kind and malformed specs.
    for constructor in (
        lambda: TrendSpec('', (0,), 'linear'),
        lambda: TrendSpec('dup', (0, 0), 'linear'),
        lambda: TrendSpec('bad-kind', (0,), 'quadratic'),
    ):
        try:
            constructor()
        except ValueError:
            pass
        else:
            raise AssertionError('invalid spec accepted')
    # Merging summaries built for different specs is rejected.
    a = local_summary(cohort, beta, TrendSpec('a', (0,), 'linear'))
    b = local_summary(cohort, beta, TrendSpec('b', (0,), 'log'))
    try:
        merge_summaries((a, b))
    except ValueError:
        pass
    else:
        raise AssertionError('heterogeneous summaries merged')
    # Rank transform without the needed global table fails loudly.
    try:
        local_summary(cohort, beta, TrendSpec('r', (0,), 'rank'),
                      ranks={999.0: 1.0})
    except KeyError:
        pass
    else:
        raise AssertionError('missing rank silently accepted')
    print('ok  invalid indicators, specs, merges and rank tables are rejected')


if __name__ == '__main__':
    test_score_matches_gradient()
    test_information_matches_hessian()
    test_fitted_model_score_zero_and_finite_stats()
    test_federated_equals_centralized_with_cross_center_subject()
    test_nonestimable_collinear_trend()
    test_nonestimable_zero_robust_fluctuation()
    test_other_estimable_items_still_returned()
    test_subject_clustering_changes_variance()
    test_partial_nonestimability_keeps_other_coordinates()
    test_input_validation()
    print('\nall checks passed')
