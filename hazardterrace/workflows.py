"""Exercise training, diagnostics, persistence and prediction through real library paths."""
from math import isclose,fsum,isfinite
from .fixtures import example
from .records import Observation as O
from .training import fit
from .objective import evaluate
from .model import publish
from .compare import finite_gradient
from .residuals import residuals
from .uncertainty import covariance,standard_errors
from .predict_batch import Query,predict
from .shards import combine
from .cohort import Cohort
from .model_io import dumps,loads
from .concordance import concordance
from .censor_curve import censor_curve
from .strata import groups
from .calibration import expected_failures
from .cluster_scores import cluster_scores
from .sandwich import sandwich
from .trend_fixtures import trend_example, center_shards
from .trends import TrendSpec, local_summary, diagnose, event_ranks
from .federated import local_center_summary, federated_diagnosis, global_event_ranks

def run():
    c=example(); beta=(0.3,-0.2); t=evaluate(c,beta); numeric=finite_gradient(c,beta,ridge=0)
    assert max(abs(a-b) for a,b in zip(t.gradient,numeric))<1e-7
    yield 'analytic score',t.gradient
    e=fit(c); b=fit(c,method='breslow'); assert e.converged and b.converged and all(x>=y for x,y in zip(e.history,e.history[1:])); yield 'efron and breslow', (e.coefficients,b.coefficients)
    m=publish(c,e); q=[Query('p','mill',(0.1,0.2),1,(1,2,5)),Query('q','yard',(0.1,0.2),0,(1,3,6))]; curves=predict(m,q); assert curves['p'][0]==1 and curves['p'][2]<=curves['p'][1]; yield 'conditional predictions',curves
    assembled=combine((Cohort(c.rows[::2]),Cohort(c.rows[1::2]))); assert fit(assembled).coefficients==e.coefficients; yield 'reordered cohort',e.objective
    r=residuals(c,beta); assert all(isclose(fsum(x[2][i] for x in r),-t.gradient[i],abs_tol=1e-10) for i in range(2)); yield 'residual score closure',r
    se=standard_errors(covariance(c,e.coefficients)); assert min(se)>0; yield 'standard errors',se
    assert loads(dumps(m))==m; yield 'model round trip',len(dumps(m))
    v=concordance(c,e.coefficients); assert 0<=v<=1; yield 'concordance',v
    yield 'censoring survival',{k:censor_curve(rows) for k,rows in groups(c).items()}
    yield 'observed/expected',expected_failures(m,c.rows)
    for method in ('efron', 'breslow'):
        scores = cluster_scores(c, beta, method)
        target = evaluate(c, beta, method).gradient
        assert all(isclose(fsum(score[i] for score in scores.values()), -value, abs_tol=1e-10) for i, value in enumerate(target))
    yield 'cluster scores', scores
    yield 'robust uncertainty', standard_errors(sandwich(c, e.coefficients))
    yield 'time trend scores', _time_trend_workflow()


def _time_trend_workflow():
    cohort = trend_example()
    reference = fit(cohort, ridge=0.0)
    assert reference.converged
    beta = reference.coefficients
    ranks = event_ranks(cohort)
    specs = (
        TrendSpec('linear-both', (0, 1), 'linear'),
        TrendSpec('log-first', (0,), 'log'),
        TrendSpec('rank-second', (1,), 'rank'),
    )
    # Centralized analysis with the reference (unpenalized) coefficients.
    central = []
    for spec in specs:
        summary = local_summary(cohort, beta, spec, reference.method, ranks)
        result = diagnose(summary)
        assert result.estimable
        assert len(result.statistic) == len(spec.indices)
        central.append(result)
    # Reference beta score at its own estimate must close to zero.
    closure = local_summary(cohort, beta, specs[0], reference.method, ranks)
    total_x = [0.0] * cohort.dimension
    for u_x, _ in closure.subject_scores.values():
        for i in range(cohort.dimension):
            total_x[i] += u_x[i]
    assert max(map(abs, total_x)) < 1e-8
    # Federated analysis: each center keeps its rows and shares aggregates only.
    north, south = center_shards(cohort)
    shared_ranks = global_event_ranks((
        [row.stop for row in north.rows if row.event],
        [row.stop for row in south.rows if row.event],
    ))
    assert shared_ranks == ranks
    federated = []
    for spec in specs:
        local_a = local_center_summary(north, beta, spec, reference.method, shared_ranks)
        local_b = local_center_summary(south, beta, spec, reference.method, shared_ranks)
        federated.append(federated_diagnosis((local_a, local_b)))
    for pooled, local_result in zip(central, federated):
        assert pooled.estimable == local_result.estimable
        for field in ('statistic', 'robust_variance', 'model_variance'):
            for a, b in zip(getattr(pooled, field), getattr(local_result, field)):
                assert isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    # A trend collinear with the constant effect is marked non-estimable while
    # the remaining estimable trends are still returned.
    degenerate = Cohort(tuple(
        O(f'q{index}', 'north', 0.0, 2.0, index % 3 != 0,
          (float(index % 3) - 1.0, float(index % 2)))
        for index in range(12)
    ))
    bad_spec = TrendSpec('frozen-time', (0,), 'linear')
    bad = diagnose(local_summary(degenerate, (0.0, 0.0), bad_spec,
                                 reference.method, event_ranks(degenerate)))
    good_spec = TrendSpec('still-usable', (1,), 'linear')
    good = diagnose(local_summary(cohort, beta, good_spec, reference.method, ranks))
    assert not bad.estimable and bad.statistic is None
    assert good.estimable and all(isfinite(value) for value in good.statistic)
    return tuple((result.name, result.statistic) for result in central) + \
        ((bad.name, bad.reason), (good.name, good.statistic))

