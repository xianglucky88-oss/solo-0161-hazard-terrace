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
from .brier import Segment, compute_report, NOT_ESTIMABLE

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

    # IPCW Brier validation on a multi-center sharded batch. The scenario
    # includes a person whose two segments live at different centers (P1),
    # a person lost before a horizon (P3), a pre-landmark failure (P5,
    # excluded) and a horizon beyond follow-up support (h=3 -> 不可估计).
    bmodel = publish(c, e)
    x0 = tuple(0.0 for _ in e.coefficients)
    bsegs = (
        Segment('P1', 'A', 'mill', 0.0, 3.2, False, x0),   # transfer A -> B at 3.2
        Segment('P1', 'B', 'mill', 3.2, 5.0, True, x0),    # terminal event at B
        Segment('P2', 'A', 'mill', 0.0, 4.0, True, x0),    # event in horizon h=1
        Segment('P3', 'B', 'yard', 0.0, 4.5, False, x0),  # lost at 4.5 (< target 5/6)
        Segment('P4', 'B', 'yard', 1.0, 5.5, False, x0), # followed past targets 4,5
        Segment('P5', 'A', 'yard', 0.0, 2.0, True, x0),   # failed before t0=3 -> excluded
        Segment('P6', 'A', 'yard', 0.5, 5.5, False, x0),  # followed to 5.5
    )
    bby = {
        'A': tuple(s for s in bsegs if s.center == 'A'),
        'B': tuple(s for s in bsegs if s.center == 'B'),
    }
    brep = compute_report(bsegs, bmodel, 3.0, (1.0, 2.0, 3.0),
                          boundary='risk_set', segments_by_center=bby)
    assert brep.n_evaluation == 5, brep.n_evaluation
    assert [s.estimable for s in brep.scores] == [True, True, False]
    assert all(s.brier is not None and s.brier > 0 for s in brep.scores[:2])
    assert brep.scores[2].brier is None
    assert brep.reconciliation['consistent']
    assert brep.reconciliation['max_abs_brier_diff'] < 1e-12
    yield 'brier ipcw', {
        f'{s.horizon:g}': (round(s.brier, 6) if s.estimable else NOT_ESTIMABLE)
        for s in brep.scores
    }

