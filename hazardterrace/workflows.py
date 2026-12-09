"""Exercise training, diagnostics, persistence and prediction through real library paths."""
from math import exp,isclose,fsum
from .fixtures import example,fleet,fleet_members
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
from .frailty import GammaFrailty
from .joint import joint_probability,joint_probability_shards,enumerated_probability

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
    yield 'joint fleet prediction', fleet_workflow(m)
    yield 'sharded fleet prediction', sharded_workflow(m)

def fleet_workflow(model):
    rows=fleet(); members=fleet_members(); gamma=GammaFrailty(2.0,2.0)
    result=joint_probability(model,rows,members,3,6,gamma)
    central=enumerated_probability(model,rows,members,3,6,gamma)
    assert abs(result.probability-central)<1e-10
    assert isclose(result.no_failure_probability+result.one_failure_probability+result.probability,1.0,abs_tol=1e-12)
    assert all(isclose(b.no_failure_probability+b.one_failure_probability+b.probability,1.0,abs_tol=1e-12) for b in result.batches)
    # Per-device probabilities follow the posterior gamma multiplier exactly.
    marginal={key:1-gamma.posterior_laplace(fsum(entry[1] for entry in entries),value)
              for entries in _plan_items(model,rows,members) for key,past,value in entries}
    for key,value in result.device_probabilities:
        assert isclose(value,marginal[key],abs_tol=1e-12)
    # Conditioning on the longer survival history lowers the failure risk: a
    # fleet queried after two more months of normal operation in the same
    # window is less likely to lose two devices.
    earlier=joint_probability(model,rows,members,2,6,gamma)
    assert result.probability<earlier.probability
    # With vanishing frailty variance the answer must reduce to the independent
    # product of the published conditional survival curves.
    flat=joint_probability(model,rows,members,3,6,GammaFrailty(1e6))
    exposures=[(key,value) for entries in _plan_items(model,rows,members) for key,past,value in entries]
    survival=[exp(-value) for key,value in exposures]
    p0=1.0
    for s in survival: p0*=s
    p1=fsum((1-s)*(p0/s) for s in survival)
    assert isclose(flat.probability,1-p0-p1,rel_tol=1e-6,abs_tol=1e-8)
    return result.probability,tuple((b.batch,b.probability) for b in result.batches)

def _plan_items(model,rows,members):
    from .joint import _plan
    return tuple(_plan(model,rows,members,3,6).values())

def sharded_workflow(model):
    rows=fleet(); members=fleet_members(); gamma=GammaFrailty(0.5)
    split=(Cohort(rows.rows[::2]),Cohort(rows.rows[1::2]))
    sharded=joint_probability_shards(model,split,members,3,6,gamma)
    central=joint_probability(model,rows,members,3,6,gamma)
    assert sharded==central
    return sharded.probability

