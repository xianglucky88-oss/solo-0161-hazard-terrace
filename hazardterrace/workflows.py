"""Exercise training, diagnostics, persistence and prediction through real library paths."""
from math import isclose,fsum
from .fixtures import example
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
from .federation import Coordinator, LocalSite
from .federated_training import fit_federated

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
    # Same fit with the follow-up detail kept on separate sites: shard the
    # cohort by rows, drive a Coordinator over the local sites, and require the
    # shared coefficients and subject-clustered robust SE to equal the pooled
    # answer to machine precision.
    shard_a = Cohort(c.rows[::2])
    shard_b = Cohort(c.rows[1::2])
    coordinator = Coordinator(
        (LocalSite('alpha', shard_a), LocalSite('beta', shard_b)),
        method='efron', ridge=0.1)
    distributed = fit_federated(coordinator)
    assert distributed.converged
    assert all(isclose(a, b, abs_tol=1e-12)
               for a, b in zip(distributed.coefficients, e.coefficients))
    pooled_robust = standard_errors(sandwich(c, e.coefficients))
    distributed_robust = coordinator.robust_standard_errors(
        distributed.coefficients)
    assert all(isclose(a, b, abs_tol=1e-12)
               for a, b in zip(pooled_robust, distributed_robust))
    yield 'distributed fit', (distributed.coefficients, distributed_robust)

