"""Exercise training, diagnostics, persistence and prediction through real library paths."""
from math import isclose, fsum
from .fixtures import example
from .training import fit
from .objective import evaluate
from .model import publish
from .compare import finite_gradient
from .residuals import residuals
from .uncertainty import covariance, standard_errors
from .predict_batch import Query, predict
from .shards import combine
from .cohort import Cohort
from .model_io import dumps, loads
from .concordance import concordance
from .censor_curve import censor_curve
from .strata import groups
from .calibration import expected_failures
from .cluster_scores import cluster_scores
from .sandwich import sandwich
from .bands import PiecewiseBands
from .device_fixtures import example_device_cohort, split_centres
from .device_shard import assemble
from .piecewise_training import fit_piecewise, fit_federated
from .piecewise_likelihood import evaluate as evaluate_piecewise
from .piecewise_compare import finite_piecewise_gradient
from .piecewise_model import publish_piecewise
from .piecewise_io import dumps_piecewise, loads_piecewise
from .federation import Centre, Coordinator


def run_legacy():
    c = example()
    beta = (0.3, -0.2)
    t = evaluate(c, beta)
    numeric = finite_gradient(c, beta, ridge=0)
    assert max(abs(a - b) for a, b in zip(t.gradient, numeric)) < 1e-7
    yield 'analytic score', t.gradient
    e = fit(c)
    b = fit(c, method='breslow')
    assert e.converged and b.converged and all(x >= y for x, y in zip(e.history, e.history[1:]))
    yield 'efron and breslow', (e.coefficients, b.coefficients)
    m = publish(c, e)
    q = [Query('p', 'mill', (0.1, 0.2), 1, (1, 2, 5)),
         Query('q', 'yard', (0.1, 0.2), 0, (1, 3, 6))]
    curves = predict(m, q)
    assert curves['p'][0] == 1 and curves['p'][2] <= curves['p'][1]
    yield 'conditional predictions', curves
    assembled = combine((Cohort(c.rows[::2]), Cohort(c.rows[1::2])))
    assert fit(assembled).coefficients == e.coefficients
    yield 'reordered cohort', e.objective
    r = residuals(c, beta)
    assert all(isclose(fsum(x[2][i] for x in r), -t.gradient[i], abs_tol=1e-10)
               for i in range(2))
    yield 'residual score closure', r
    se = standard_errors(covariance(c, e.coefficients))
    assert min(se) > 0
    yield 'standard errors', se
    assert loads(dumps(m)) == m
    yield 'model round trip', len(dumps(m))
    v = concordance(c, e.coefficients)
    assert 0 <= v <= 1
    yield 'concordance', v
    yield 'censoring survival', {k: censor_curve(rows) for k, rows in groups(c).items()}
    yield 'observed/expected', expected_failures(m, c.rows)
    for method in ('efron', 'breslow'):
        scores = cluster_scores(c, beta, method)
        target = evaluate(c, beta, method).gradient
        assert all(isclose(fsum(score[i] for score in scores.values()), -value, abs_tol=1e-10)
                   for i, value in enumerate(target))
    yield 'cluster scores', scores
    yield 'robust uncertainty', standard_errors(sandwich(c, e.coefficients))


def run_piecewise():
    cohort, band_layout, true_beta, truth = example_device_cohort()
    bands = PiecewiseBands(band_layout)
    central = fit_piecewise(cohort, bands, ridge=0.0)
    assert central.converged
    terms = evaluate_piecewise(cohort, bands, central.beta, central.alpha, ridge=0.0)
    numeric = finite_piecewise_gradient(cohort, bands, central.beta, central.alpha)
    assert max(abs(a - b) for a, b in zip(terms.gradient, numeric)) < 1e-6
    yield 'piecewise score', (terms.gradient[:2], len(terms.gradient))

    shard_a, shard_b = split_centres(cohort)
    pooled = assemble((shard_a, shard_b))
    order = lambda rows: tuple(sorted(rows, key=lambda r: (r.subject, r.start, r.stop)))
    assert order(pooled.rows) == order(cohort.rows)
    federated = fit_federated((shard_a, shard_b), bands, ridge=0.0)
    assert federated.converged
    assert max(abs(a - b) for a, b in zip(central.beta, federated.beta)) < 1e-10
    assert max(abs(a - b) for a, b in zip(central.alpha, federated.alpha)) < 1e-10
    assert abs(central.loss - federated.loss) < 1e-8
    coordinator = Coordinator((Centre('alpha', shard_a), Centre('beta', shard_b)),
                              bands, ridge=0.0)
    coordinated = coordinator.fit()
    assert coordinated.beta == federated.beta
    yield 'federated parity', (central.loss, federated.loss, central.beta)

    model = publish_piecewise(central, bands)
    restored = loads_piecewise(dumps_piecewise(model))
    assert restored == model
    north = model.survival('north', (0.0, 0.0), 0.0, 3.0)
    later = model.survival('north', (0.0, 0.0), 0.0, 5.0)
    delayed = model.survival('north', (0.0, 0.0), 2.0, 5.0)
    assert 0.0 < later < north < 1.0 and 0.0 < delayed < 1.0
    yield 'interval-censored model', (north, later, delayed, len(dumps_piecewise(model)))

    beta_error = tuple(abs(a - b) for a, b in zip(central.beta, true_beta))
    hazard_error = {
        stratum: tuple(abs(a - b) for a, b in zip(dict(model.hazards)[stratum], values))
        for stratum, values in truth.items()}
    assert max(beta_error) < 0.35
    assert max(max(values) for values in hazard_error.values()) < 0.05
    yield 'interval recovery', (central.beta, true_beta, hazard_error)


def run():
    yield from run_legacy()
    yield from run_piecewise()
