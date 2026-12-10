"""多状态转移工作流：联合拟合、分片一致性、概率语义与单结局闭包自检。

被 ``hazardterrace.workflows.run`` 以工作流名 ``transition probabilities``
调用；所有关键性质在此以断言固定，失败会直接抛出。
"""
from math import exp, isclose, log

from .transition_fixtures import (
    transition_example, transition_graph, transition_shards,
    transition_queries)
from .transition_records import TransitionGraph, TransitionSegment, TransitionCohort
from .transition_objective import (
    evaluate_transition, finite_transition_gradient)
from .transition_training import fit_transitions
from .transition_model import TransitionModel, publish_transitions
from .transition_predict import predict_transitions, propagate, TransitionQuery
from .plant_shards import fit_plants, evaluate_shards
from .transition_io import dumps_transition_model, loads_transition_model
from .training import fit as fit_single
from .model import publish as publish_single
from .fixtures import example as single_example


def _max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def _max_nested_diff(a, b):
    return max(_max_abs(x, y) for x, y in zip(a, b))


def _hand_case():
    """手工基线验证：合计离开概率 + 风险正比去向 + 同时点不二次转移。"""
    graph = TransitionGraph(
        ('R', 'D', 'S'),
        (('R', 'D'), ('R', 'S'), ('D', 'R')))
    tables = (
        ((0, 'p'), ((1.0, log(0.2)),)),
        ((1, 'p'), ((1.0, log(0.3)),)),
        ((2, 'p'), ((1.0, log(100.0)),)),
    )
    model = TransitionModel(
        graph, ((0.0,), (0.0,), (0.0,)), 'breslow', 0.0, ('p',), tables)
    query = TransitionQuery('hand', 'p', 'R', (1.0,), 0.0, (1.0,))
    probs = propagate(model, query)[0]
    total_risk = 0.2 + 0.3
    stay = exp(-total_risk)
    leave = 1.0 - stay
    expected = (stay, leave * 0.4, leave * 0.6)
    assert all(isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
               for x, y in zip(probs, expected)), (probs, expected)
    assert isclose(probs[1] / probs[2], 0.2 / 0.3, rel_tol=1e-12)
    assert isclose(sum(probs), 1.0, abs_tol=1e-14)
    return tuple(round(x, 12) for x in probs)


def _single_state_closure():
    """单转移特例必须退化为既有单结局 Cox 生存曲线解释。"""
    base = single_example()
    segments = tuple(TransitionSegment(
        o.subject, o.stratum, o.start, o.stop, 'running', o.features,
        'scrapped' if o.event else None) for o in base.rows)
    graph = TransitionGraph(('running', 'scrapped'),
                           (('running', 'scrapped'),))
    cohort = TransitionCohort(segments)
    joint = fit_transitions(cohort, graph=graph, strength=0.0,
                            method='efron', tolerance=1e-12, max_iter=200)
    single = fit_single(base, method='efron', ridge=0.0,
                        tolerance=1e-12, max_iter=200)
    assert joint.converged and single.converged
    beta_diff = _max_abs(joint.coefficients[0], single.coefficients)
    assert beta_diff < 1e-8, beta_diff
    joint_model = publish_transitions(cohort, joint)
    single_model = publish_single(base, single)
    query = TransitionQuery('p', 'mill', 'running', (0.1, 0.2), 1.0,
                            (1.0, 2.0, 5.0))
    joint_curve = propagate(joint_model, query)
    single_curve = tuple(
        single_model.survival('mill', (0.1, 0.2), 1.0, t)
        for t in (1.0, 2.0, 5.0))
    # 单吸收转移：运行态概率即既有条件生存。
    running = tuple(row[0] for row in joint_curve)
    diff = max(abs(a - b) for a, b in zip(running, single_curve))
    assert diff < 1e-9, (running, single_curve, diff)
    return {'beta_max_diff': beta_diff, 'survival_max_diff': diff,
            'joint_running': running, 'legacy_survival': single_curve}


def run_transition_workflow():
    cohort = transition_example()
    graph = transition_graph()
    queries = transition_queries()

    # 1) 解析梯度对中心差分。
    theta0 = (0.20, -0.30, 0.10, 0.20, -0.10, 0.30, 0.05, -0.15)
    analytic = evaluate_transition(
        cohort, theta=theta0, graph=graph, strength=0.75, method='efron')
    numeric = finite_transition_gradient(
        cohort, theta0, graph, strength=0.75, method='efron', step=1e-6)
    grad_error = max(abs(a - b) for a, b in zip(analytic.gradient, numeric))
    assert grad_error < 2e-6, (analytic.gradient, numeric, grad_error)

    # 2) 集中联合拟合（Efron 与 Breslow 都收敛）。
    fit = fit_transitions(cohort, graph=graph, strength=0.75, method='efron')
    assert fit.converged, fit.history
    fit_b = fit_transitions(cohort, graph=graph, strength=0.75, method='breslow')
    assert fit_b.converged, fit_b.history
    assert fit.history[-1] <= fit.history[0] + 1e-12

    # 3) 惩罚强度越大，转移系数越向共同均值收缩（0 强度时稀疏边可能分离）。
    loose = fit_transitions(cohort, graph=graph, strength=0.2)
    clustered = fit_transitions(cohort, graph=graph, strength=4.0)
    assert loose.converged and clustered.converged
    disp0 = loose.dispersion()
    disp1 = clustered.dispersion()
    assert disp1 < disp0, (disp0, disp1)

    # 4) 各厂分片拟合与集中计算一致（明细留厂，汇总同构）。
    shards = transition_shards()
    assert tuple(s.plant for s in shards) == ('mill', 'yard')
    distributed = fit_plants(shards, graph=graph, strength=0.75, method='efron')
    assert distributed.converged
    coef_diff = _max_nested_diff(fit.coefficients, distributed.coefficients)
    assert coef_diff < 1e-9, coef_diff
    central_terms = evaluate_transition(
        cohort, theta=fit.theta, graph=graph, strength=0.75)
    shard_terms = evaluate_shards(shards, fit.theta, graph, 0.75, 'efron')
    assert abs(central_terms.loss - shard_terms.loss) < 1e-12
    assert _max_abs(central_terms.gradient, shard_terms.gradient) < 1e-12

    # 5) 发布模型 + 批量查询：键保留、概率守恒、顺序对齐、别名可用。
    model = publish_transitions(cohort, fit)
    shard_model = publish_transitions(shards, distributed)
    batch = predict_transitions(model, queries)
    assert tuple(batch.keys()) == tuple(q.key for q in queries)
    shard_batch = predict_transitions(shard_model, queries)
    pred_diff = max(
        max(abs(a - b) for row_a, row_b in zip(batch[k], shard_batch[k])
            for a, b in zip(row_a, row_b))
        for k in batch)
    assert pred_diff < 1e-10, pred_diff
    for key, curves in batch.items():
        for row in curves:
            assert all(0.0 <= p <= 1.0 for p in row)
            assert abs(sum(row) - 1.0) < 1e-12, (key, row)
    # 乱序查询输出与输入 times 同序：首项对应 t=12。
    unsorted = batch['unsorted-times']
    sorted_q = TransitionQuery('sorted', 'yard', 'running', (0.2, 0.5),
                               0.0, (2.0, 5.0, 12.0))
    sorted_curve = propagate(model, sorted_q)
    assert all(isclose(a, b, abs_tol=1e-14)
               for a, b in zip(unsorted[0], sorted_curve[2]))
    assert all(isclose(a, b, abs_tol=1e-14)
               for a, b in zip(unsorted[2], sorted_curve[0]))
    # 中文状态别名与英文规范状态同结果。
    zh = propagate(model, queries[2])
    en = propagate(model, TransitionQuery(
        'en-alias', 'mill', 'running', (1.0, 0.4), 7.0, (8.0, 11.0)))
    assert all(isclose(a, b, abs_tol=1e-14)
               for ra, rb in zip(zh, en) for a, b in zip(ra, rb))

    # 6) 手工竞争风险时点规则。
    hand = _hand_case()

    # 7) 单结局模型语义闭包。
    closure = _single_state_closure()

    # 8) 序列化往返。
    restored = loads_transition_model(dumps_transition_model(model))
    assert restored.graph == model.graph
    assert _max_nested_diff(restored.coefficients, model.coefficients) == 0.0
    assert predict_transitions(restored, queries)['mill-running-deadlines'] == \
        batch['mill-running-deadlines']

    sample = {
        q.key: [dict(zip(graph.states, row)) for row in batch[q.key]]
        for q in queries[:2]
    }
    return {
        'gradient_max_error': grad_error,
        'converged': (fit.converged, fit_b.converged, distributed.converged),
        'iterations': fit.iterations,
        'coefficients': fit.coefficients,
        'penalty_dispersion': {'strength_0.2': disp0, 'strength_4': disp1},
        'sharded_coefficient_max_diff': coef_diff,
        'sharded_prediction_max_diff': pred_diff,
        'hand_time_point_probs': hand,
        'single_state_closure': closure,
        'roundtrip_bytes': len(dumps_transition_model(model)),
        'sample_forecasts': sample,
    }
