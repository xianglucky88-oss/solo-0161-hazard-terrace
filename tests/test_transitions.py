"""多状态分层 Cox 转移模型的离线测试套件（仅标准库）。

运行：``python3 -B -m unittest discover -s tests -v``
"""
import os
import sys
import math
import unittest
import subprocess
from math import exp, log, isclose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hazardterrace.transition_records import (
    TransitionSegment, TransitionCohort, TransitionGraph,
    equipment_graph, equipment_graph_zh, graph_from_segments,
    canonical_state)
from hazardterrace.transition_objective import (
    evaluate_transition, finite_transition_gradient, penalty_terms,
    mean_deviation_penalty, transition_observations)
from hazardterrace.transition_training import fit_transitions
from hazardterrace.transition_model import TransitionModel, publish_transitions
from hazardterrace.transition_predict import (
    TransitionQuery, predict_transitions, propagate, forecast_batch)
from hazardterrace.plant_shards import (
    PlantShard, split_by_plant, fit_plants, fit_plant_summaries,
    evaluate_shards, aggregate_summaries)
from hazardterrace.transition_io import dumps_transition_model, loads_transition_model
from hazardterrace.transition_api import TransitionCox, fit_and_predict
from hazardterrace.transition_fixtures import (
    transition_example, transition_graph, transition_shards, transition_queries)


def max_nested_diff(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


class TestRecordsAndGraph(unittest.TestCase):
    def test_default_equipment_graph(self):
        g = equipment_graph()
        self.assertEqual(g.states, ('running', 'down', 'scrapped'))
        self.assertEqual(g.edges, (
            ('running', 'down'), ('down', 'running'),
            ('running', 'scrapped'), ('down', 'scrapped')))
        self.assertEqual(g.outgoing('running'), (0, 2))
        self.assertEqual(g.outgoing('down'), (1, 3))
        self.assertEqual(g.incoming('scrapped'), (2, 3))

    def test_chinese_aliases(self):
        self.assertEqual(canonical_state('运行'), 'running')
        self.assertEqual(canonical_state('停机中'), 'down')
        self.assertEqual(canonical_state('报废'), 'scrapped')
        self.assertEqual(canonical_state('Operating'), 'running')
        g = equipment_graph()
        self.assertEqual(g.resolve_state('运行'), 'running')
        self.assertEqual(g.resolve_state('停机'), 'down')
        self.assertEqual(g.resolve_state('报废'), 'scrapped')
        with self.assertRaises(ValueError):
            g.resolve_state('未知状态')

    def test_segment_validation(self):
        with self.assertRaises(ValueError):
            TransitionSegment('d', 'p', 2, 1, 'running', (0.1,))
        with self.assertRaises(ValueError):
            TransitionSegment('d', 'p', 0, 2, 'running', ())
        with self.assertRaises(ValueError):
            TransitionSegment('d', 'p', 0, 2, 'running', (0.1, float('nan')))
        with self.assertRaises(ValueError):
            TransitionSegment('d', 'p', 0, 2, 'running', (0.1,), 'running')
        seg = TransitionSegment('d', 'p', 0, 2, 'running', (1, 2), 'down')
        self.assertTrue(seg.event)
        self.assertTrue(seg.matches(('running', 'down')))
        self.assertFalse(seg.matches(('running', 'scrapped')))

    def test_cohort_history_validation(self):
        good = TransitionCohort((
            TransitionSegment('d', 'p', 0, 2, 'running', (1,), 'down'),
            TransitionSegment('d', 'p', 2, 5, 'down', (1,), 'running'),
        ))
        self.assertEqual(good.dimension, 1)
        with self.assertRaises(ValueError):  # 重叠分段
            TransitionCohort((
                TransitionSegment('d', 'p', 0, 3, 'running', (1,), 'down'),
                TransitionSegment('d', 'p', 2, 5, 'down', (1,)),
            ))
        with self.assertRaises(ValueError):  # 首尾相接但状态不连续
            TransitionCohort((
                TransitionSegment('d', 'p', 0, 2, 'running', (1,), 'down'),
                TransitionSegment('d', 'p', 2, 5, 'running', (1,)),
            ))
        with self.assertRaises(ValueError):  # 协变量维度不一致
            TransitionCohort((
                TransitionSegment('d1', 'p', 0, 2, 'running', (1, 2)),
                TransitionSegment('d2', 'p', 0, 2, 'running', (1,)),
            ))
        with self.assertRaises(ValueError):
            TransitionCohort(())

    def test_graph_from_segments_deterministic(self):
        segs = transition_example().segments
        g1 = graph_from_segments(segs)
        g2 = graph_from_segments(tuple(reversed(segs)))
        self.assertEqual(g1.edges, g2.edges)
        self.assertIn(('down', 'running'), g1.edges)
        self.assertIn(('running', 'scrapped'), g1.edges)

    def test_chinese_graph(self):
        g = equipment_graph_zh()
        self.assertEqual(g.states, ('运行', '停机', '报废'))
        self.assertEqual(g.edge_count, 4)


class TestObjective(unittest.TestCase):
    def setUp(self):
        self.cohort = transition_example()
        self.graph = transition_graph()
        self.theta = (0.20, -0.30, 0.10, 0.20, -0.10, 0.30, 0.05, -0.15)

    def test_analytic_gradient_matches_finite_difference(self):
        for method in ('efron', 'breslow'):
            terms = evaluate_transition(
                self.cohort, theta=self.theta, graph=self.graph,
                strength=0.75, method=method)
            numeric = finite_transition_gradient(
                self.cohort, self.theta, self.graph,
                strength=0.75, method=method, step=1e-6)
            err = max(abs(a - b) for a, b in zip(terms.gradient, numeric))
            self.assertLess(err, 2e-6, (method, err))

    def test_penalty_gradient_and_hessian(self):
        coefs = ((0.2, -0.3), (0.1, 0.2), (-0.1, 0.3), (0.05, -0.15))
        strength = 1.5
        loss, grad, info, means = penalty_terms(coefs, strength)
        self.assertTrue(all(isclose(m, sum(b[j] for b in coefs) / 4)
                            for j, m in enumerate(means)))
        # 梯度 = strength*(beta_kj - mu_j)
        for k in range(4):
            for j in range(2):
                idx = k * 2 + j
                self.assertIsInstance(grad[idx], float)
                self.assertAlmostEqual(
                    grad[idx], strength * (coefs[k][j] - means[j]), places=12)
        # Hessian 块 = strength*(I - J/K)，且沿共同均值方向为零。
        for j in range(2):
            for k in range(4):
                for l in range(4):
                    row = k * 2 + j
                    col = l * 2 + j
                    expect = strength * (1.0 if k == l else 0.0) - strength / 4
                    self.assertAlmostEqual(info[row][col], expect, places=12)
        # 惩罚对整体共同平移不变。
        shifted = tuple(tuple(b[j] + 3.0 for j in range(2)) for b in coefs)
        self.assertAlmostEqual(mean_deviation_penalty(coefs, strength),
                               mean_deviation_penalty(shifted, strength),
                               places=12)
        self.assertGreater(loss, 0.0)

    def test_single_edge_penalty_is_zero(self):
        g = TransitionGraph(('running', 'scrapped'),
                            (('running', 'scrapped'),))
        loss, grad, info, means = penalty_terms(((0.4, -0.2),), 2.0)
        self.assertEqual(loss, 0.0)
        self.assertEqual(grad, (0.0, 0.0))
        self.assertEqual(info, ((0.0, 0.0), (0.0, 0.0)))
        self.assertEqual(means, (0.4, -0.2))
        terms = evaluate_transition(
            transition_example(), theta=(0.1, 0.2), graph=g, strength=5.0)
        # K=1 时惩罚梯度/信息恒为零，目标仍可评估。
        self.assertEqual(len(terms.gradient), 2)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            evaluate_transition(self.cohort, theta=self.theta, graph=self.graph,
                                method='nope')
        with self.assertRaises(ValueError):
            evaluate_transition(self.cohort, theta=(0.1,), graph=self.graph)
        with self.assertRaises(ValueError):
            evaluate_transition(self.cohort, theta=self.theta, graph=self.graph,
                                strength=-1.0)
        with self.assertRaises(TypeError):
            evaluate_transition(self.cohort, theta=self.theta, graph=self.graph,
                                strength=0.5, unknown_kw=1)
        # 别名与 strength 同时给出应报错。
        with self.assertRaises(TypeError):
            evaluate_transition(self.cohort, theta=self.theta, graph=self.graph,
                                strength=0.5, penalty=1.0)

    def test_risk_observations_only_departure_state(self):
        segs = (
            TransitionSegment('d', 'p', 0, 2, 'running', (1.0,), 'down'),
            TransitionSegment('d', 'p', 2, 5, 'down', (1.0,), 'running'),
            TransitionSegment('e', 'p', 0, 3, 'down', (9.0,), 'scrapped'),
            TransitionSegment('f', 'p', 0, 4, 'running', (2.0,)),
        )
        obs_rd = transition_observations(segs, ('running', 'down'))
        self.assertEqual({o.subject for o in obs_rd}, {'d', 'f'})
        events = {o.subject: o.event for o in obs_rd}
        self.assertTrue(events['d'])
        self.assertFalse(events['f'])
        obs_dr = transition_observations(segs, ('down', 'running'))
        self.assertEqual({o.subject for o in obs_dr}, {'d', 'e'})
        self.assertTrue(next(o for o in obs_dr if o.subject == 'd').event)
        self.assertTrue(next(o for o in obs_dr if o.subject == 'e').event
                        is False)  # e 的去向是 scrapped，不是 DR


class TestFitAndShards(unittest.TestCase):
    def setUp(self):
        self.cohort = transition_example()
        self.graph = transition_graph()
        self.shards = transition_shards()

    def test_fit_converges_and_strength_clusters(self):
        loose = fit_transitions(self.cohort, graph=self.graph, strength=0.2)
        strong = fit_transitions(self.cohort, graph=self.graph, strength=4.0)
        self.assertTrue(loose.converged)
        self.assertTrue(strong.converged)
        self.assertEqual(len(loose.coefficients), 4)
        self.assertTrue(all(len(b) == 2 for b in loose.coefficients))
        self.assertLess(strong.dispersion(), loose.dispersion())
        # 历史单调（负对数似然+惩罚沿接受步下降）。
        self.assertLessEqual(strong.history[-1], strong.history[0] + 1e-12)

    def test_strength_alias_equivalent(self):
        a = fit_transitions(self.cohort, graph=self.graph, strength=1.25)
        b = fit_transitions(self.cohort, graph=self.graph, penalty=1.25)
        self.assertEqual(a.coefficients, b.coefficients)
        c = fit_plants(self.shards, graph=self.graph, shrinkage=1.25)
        self.assertEqual(c.coefficients, a.coefficients)

    def test_bad_initial(self):
        with self.assertRaises(ValueError):
            fit_transitions(self.cohort, graph=self.graph, initial=(0.1,))
        with self.assertRaises(ValueError):
            fit_transitions(self.cohort, graph=self.graph, max_iter=-1)

    def test_sharded_equals_central_bitwise(self):
        central = fit_transitions(self.cohort, graph=self.graph, strength=0.75)
        distributed = fit_plants(self.shards, graph=self.graph, strength=0.75)
        self.assertTrue(distributed.converged)
        self.assertEqual(central.coefficients, distributed.coefficients)
        c_terms = evaluate_transition(
            self.cohort, theta=central.theta, graph=self.graph, strength=0.75)
        s_terms = evaluate_shards(self.shards, central.theta, self.graph, 0.75)
        self.assertEqual(c_terms.loss, s_terms.loss)
        self.assertEqual(c_terms.gradient, s_terms.gradient)
        self.assertEqual(c_terms.information, s_terms.information)

    def test_summary_messages_aggregate_to_central(self):
        central = fit_transitions(self.cohort, graph=self.graph, strength=0.75)
        coefs = central.coefficients
        summaries = tuple(s.summary(coefs, self.graph, 'efron')
                          for s in sorted(self.shards, key=lambda s: s.plant))
        agg = aggregate_summaries(summaries, central.theta, self.graph, 0.75)
        direct = evaluate_transition(
            self.cohort, theta=central.theta, graph=self.graph, strength=0.75)
        self.assertEqual(agg.loss, direct.loss)
        self.assertEqual(agg.gradient, direct.gradient)
        via_summaries = fit_plant_summaries(
            self.shards, graph=self.graph, strength=0.75)
        self.assertEqual(via_summaries.coefficients, central.coefficients)

    def test_split_by_plant_and_shard_validation(self):
        shards = split_by_plant(self.cohort)
        self.assertEqual(tuple(s.plant for s in shards), ('mill', 'yard'))
        self.assertEqual(sum(len(s.segments) for s in shards),
                         len(self.cohort.segments))
        with self.assertRaises(ValueError):
            PlantShard('ghost', ())
        bad = TransitionSegment('d', 'mill', 0, 1, 'running', (1,))
        with self.assertRaises(ValueError):
            PlantShard('yard', (bad,))
        with self.assertRaises(ValueError):
            fit_plants(())


class TestPredictionSemantics(unittest.TestCase):
    def setUp(self):
        self.cohort = transition_example()
        self.graph = transition_graph()
        self.fit = fit_transitions(self.cohort, graph=self.graph, strength=0.75)
        self.model = publish_transitions(self.cohort, self.fit)
        self.queries = transition_queries()
        self.shards = transition_shards()

    def test_hand_competing_risk_allocation(self):
        g = TransitionGraph(
            ('R', 'D', 'S'),
            (('R', 'D'), ('R', 'S'), ('D', 'R')))
        tables = (
            ((0, 'p'), ((1.0, log(0.2)),)),
            ((1, 'p'), ((1.0, log(0.3)),)),
            ((2, 'p'), ((1.0, log(100.0)),)),  # 同时点 D 的转移不得二次生效
        )
        model = TransitionModel(
            g, ((0.0,), (0.0,), (0.0,)), 'breslow', 0.0, ('p',), tables)
        q = TransitionQuery('hand', 'p', 'R', (1.0,), 0.0, (1.0,))
        probs = propagate(model, q)[0]
        stay = exp(-0.5)
        expected = (stay, (1 - stay) * 0.4, (1 - stay) * 0.6)
        for got, want in zip(probs, expected):
            self.assertAlmostEqual(got, want, places=12)
        self.assertAlmostEqual(probs[1] / probs[2], 2 / 3, places=10)
        self.assertAlmostEqual(sum(probs), 1.0, places=14)

    def test_batch_conservation_keys_and_order(self):
        batch = predict_transitions(self.model, self.queries)
        self.assertEqual(tuple(batch.keys()), tuple(q.key for q in self.queries))
        for key, curves in batch.items():
            query = next(q for q in self.queries if q.key == key)
            self.assertEqual(len(curves), len(query.times))
            for row in curves:
                self.assertEqual(len(row), 3)
                self.assertTrue(all(0.0 <= p <= 1.0 for p in row))
                self.assertAlmostEqual(sum(row), 1.0, places=12)
        # 乱序时间输出与输入顺序对齐。
        unsorted = batch['unsorted-times']
        sorted_q = TransitionQuery('s', 'yard', 'running', (0.2, 0.5),
                                   0.0, (2.0, 5.0, 12.0))
        sorted_curve = propagate(self.model, sorted_q)
        for a, b in zip(unsorted[0], sorted_curve[2]):
            self.assertAlmostEqual(a, b, places=12)
        for a, b in zip(unsorted[2], sorted_curve[0]):
            self.assertAlmostEqual(a, b, places=12)

    def test_chinese_alias_query_matches_english(self):
        zh = propagate(self.model, self.queries[2])
        en = propagate(self.model, TransitionQuery(
            'en', 'mill', 'running', (1.0, 0.4), 7.0, (8.0, 11.0)))
        for ra, rb in zip(zh, en):
            for a, b in zip(ra, rb):
                self.assertAlmostEqual(a, b, places=12)

    def test_query_validation(self):
        # 目标时点早于当前时点在构造时拒绝。
        with self.assertRaises(ValueError):
            TransitionQuery('k', 'mill', 'running', (1.0, 2.0), 5.0, (4.0,))
        # 协变量维度与模型不一致在传播时拒绝。
        with self.assertRaises(ValueError):
            propagate(self.model, TransitionQuery(
                'k', 'mill', 'running', (1.0,), 0.0, (1.0,)))
        with self.assertRaises(ValueError):
            predict_transitions(self.model, [
                TransitionQuery('dup', 'mill', 'running', (1, 2), 0, (1,)),
                TransitionQuery('dup', 'mill', 'running', (1, 2), 0, (1,))])
        with self.assertRaises(ValueError):
            propagate(self.model, TransitionQuery(
                'k', 'ghost-plant', 'running', (1, 2), 0, (1,)))
        with self.assertRaises(ValueError):
            propagate(self.model, TransitionQuery(
                'k', 'mill', 'unknown-state', (1, 2), 0, (1,)))
        hq = TransitionQuery.horizons('h', 'mill', 'running', (1, 2), 10.0,
                                     (1.0, 2.5))
        self.assertEqual(hq.times, (11.0, 12.5))
        with self.assertRaises(ValueError):
            TransitionQuery.horizons('h', 'mill', 'running', (1, 2), 10.0,
                                     (-0.1,))

    def test_forecast_batch_dicts(self):
        forecasts = forecast_batch(self.model, self.queries[:1])
        fc = forecasts['mill-running-deadlines']
        self.assertEqual(fc.states, ('running', 'down', 'scrapped'))
        dicts = fc.as_dicts()
        self.assertEqual(set(dicts[0].keys()), {'running', 'down', 'scrapped'})
        self.assertAlmostEqual(sum(dicts[1].values()), 1.0, places=12)
        self.assertEqual(fc.at(5.0), dicts[1])

    def test_chinese_labeled_pipeline(self):
        segs = (
            TransitionSegment('z1', '厂甲', 0, 2, '运行', (0.6, 0.9), '停机'),
            TransitionSegment('z1', '厂甲', 2, 7, '停机', (0.6, 0.9), '运行'),
            TransitionSegment('z1', '厂甲', 7, 11, '运行', (0.6, 0.9)),
            TransitionSegment('z2', '厂甲', 0, 3, '运行', (0.3, 1.1), '报废'),
            TransitionSegment('z3', '厂乙', 0, 2, '运行', (1.2, 0.3), '停机'),
            TransitionSegment('z3', '厂乙', 2, 5, '停机', (1.2, 0.3), '报废'),
            TransitionSegment('z4', '厂乙', 1, 5, '运行', (0.8, 0.1), '停机'),
            TransitionSegment('z5', '厂乙', 0, 6, '运行', (1.1, 1.0), '报废'),
            TransitionSegment('z6', '厂乙', 2, 6, '停机', (0.3, 0.2)),
        )
        cohort = TransitionCohort(segs)
        g = equipment_graph_zh()
        fit = fit_transitions(cohort, graph=g, strength=1.0)
        self.assertTrue(fit.converged)
        model = publish_transitions(cohort, fit)
        q = TransitionQuery('中文设备', '厂甲', '运行', (0.6, 0.9), 7.0,
                            (8.0, 11.0))
        curves = predict_transitions(model, [q])['中文设备']
        for row in curves:
            self.assertEqual(len(row), 3)
            self.assertAlmostEqual(sum(row), 1.0, places=10)
        fc = forecast_batch(model, [q])['中文设备']
        self.assertEqual(fc.states, ('运行', '停机', '报废'))

    def test_single_state_closure_with_legacy_library(self):
        from hazardterrace.fixtures import example as legacy_example
        from hazardterrace.training import fit as legacy_fit
        from hazardterrace.model import publish as legacy_publish
        base = legacy_example()
        segs = tuple(TransitionSegment(
            o.subject, o.stratum, o.start, o.stop, 'running', o.features,
            'scrapped' if o.event else None) for o in base.rows)
        g = TransitionGraph(('running', 'scrapped'),
                            (('running', 'scrapped'),))
        joint = fit_transitions(TransitionCohort(segs), graph=g,
                                strength=0.0, tolerance=1e-12, max_iter=200)
        legacy = legacy_fit(base, method='efron', ridge=0.0,
                            tolerance=1e-12, max_iter=200)
        self.assertTrue(joint.converged and legacy.converged)
        self.assertLess(max(abs(a - b) for a, b in zip(
            joint.coefficients[0], legacy.coefficients)), 1e-8)
        jm = publish_transitions(TransitionCohort(segs), joint)
        lm = legacy_publish(base, legacy)
        q = TransitionQuery('p', 'mill', 'running', (0.1, 0.2), 1.0,
                            (1.0, 2.0, 5.0))
        joint_running = tuple(row[0] for row in propagate(jm, q))
        legacy_surv = tuple(lm.survival('mill', (0.1, 0.2), 1.0, t)
                            for t in (1.0, 2.0, 5.0))
        for a, b in zip(joint_running, legacy_surv):
            self.assertAlmostEqual(a, b, places=9)

    def test_fluent_api_and_fit_and_predict(self):
        runner = TransitionCox(graph=self.graph, strength=0.75)
        runner.fit(self.cohort)
        self.assertIsNotNone(runner.model)
        out = runner.predict(self.queries[:2])
        self.assertEqual(set(out.keys()),
                         {'mill-running-deadlines', 'yard-down-recovery'})
        with self.assertRaises(RuntimeError):
            TransitionCox(graph=self.graph).predict(self.queries)
        result, runner2 = fit_and_predict(
            self.cohort, self.queries[:1], graph=self.graph, strength=0.75)
        self.assertIn('mill-running-deadlines', result)
        # 分片路径同样可用。
        result_p, runner3 = fit_and_predict(
            None, self.queries[:1], graph=self.graph, strength=0.75,
            plants=self.shards)
        self.assertEqual(result_p['mill-running-deadlines'],
                         result['mill-running-deadlines'])


class TestSerialization(unittest.TestCase):
    def test_round_trip(self):
        cohort = transition_example()
        g = transition_graph()
        fit = fit_transitions(cohort, graph=g, strength=0.75)
        model = publish_transitions(cohort, fit)
        data = dumps_transition_model(model)
        restored = loads_transition_model(data)
        self.assertEqual(restored.graph, model.graph)
        self.assertEqual(restored.plants, model.plants)
        self.assertEqual(restored.coefficients, model.coefficients)
        qs = transition_queries()
        self.assertEqual(predict_transitions(restored, qs),
                         predict_transitions(model, qs))

    def test_invalid_payload(self):
        with self.assertRaises(ValueError):
            loads_transition_model('{"kind": "other"}')
        with self.assertRaises(ValueError):
            loads_transition_model('not json')


class TestSimulationRecovery(unittest.TestCase):
    """小规模模拟：已知系数下拟合应回收参数，概率接近独立细网格参考。"""

    def test_recover_known_parameters(self):
        import random
        g = equipment_graph()
        edges = g.edges
        true_b = {('running', 'down'): (0.7, 0.5),
                  ('down', 'running'): (-0.55, -0.35),
                  ('running', 'scrapped'): (0.35, 0.8),
                  ('down', 'scrapped'): (0.25, 0.65)}
        base = {'mill': dict(zip(edges, (0.18, 0.55, 0.05, 0.10))),
                'yard': dict(zip(edges, (0.26, 0.42, 0.07, 0.13)))}
        rng = random.Random(424242)
        tmax = 12.0

        def expo(rate):
            return -math.log(rng.random()) / rate

        def device(dev, plant):
            x = (rng.uniform(-1, 1), rng.uniform(-1, 1))
            state, t, out, guard = 'running', 0.0, [], 0
            while t < tmax and guard < 30:
                guard += 1
                cand = []
                for k, e in enumerate(edges):
                    if e[0] != state:
                        continue
                    rate = base[plant][e] * math.exp(
                        sum(a * b for a, b in zip(true_b[e], x)))
                    cand.append((expo(rate), k))
                dt, k = min(cand)
                e = edges[k]
                end = min(tmax, t + dt)
                if t + dt >= tmax:
                    out.append(TransitionSegment(dev, plant, t, tmax, state, x))
                    break
                out.append(TransitionSegment(dev, plant, t, end, state, x, e[1]))
                t, state = end, e[1]
                if state == 'scrapped':
                    break
            return out

        segs = []
        for i in range(200):
            segs += device('M%03d' % i, 'mill')
        for i in range(200):
            segs += device('Y%03d' % i, 'yard')
        cohort = TransitionCohort(segs)
        fit = fit_transitions(cohort, graph=g, strength=0.0,
                               method='breslow', tolerance=1e-10)
        self.assertTrue(fit.converged)
        for e, beta in zip(edges, fit.coefficients):
            for j in range(2):
                self.assertLess(abs(beta[j] - true_b[e][j]), 0.55,
                                (e, j, beta, true_b[e]))
        # 概率与真实连续过程的细网格离散参考接近。
        model = publish_transitions(cohort, fit)
        x = (0.6, -0.4)
        q = TransitionQuery('sim', 'mill', 'running', x, 0.0, (6.0, 12.0))
        fitted = predict_transitions(model, [q])['sim']

        dt = 0.01
        P = [1.0, 0.0, 0.0]
        snaps = {}
        for i in range(1, int(12 / dt) + 1):
            t = i * dt
            nxt = [0.0, 0.0, 0.0]
            for si, s in enumerate(g.states):
                m = P[si]
                if m == 0:
                    continue
                rs, ks = [], []
                for k, e in enumerate(edges):
                    if e[0] != s:
                        continue
                    rs.append(base['mill'][e] * math.exp(
                        sum(a * b for a, b in zip(true_b[e], x))) * dt)
                    ks.append(k)
                R = sum(rs)
                stay = math.exp(-R)
                nxt[si] += m * stay
                for r, k in zip(rs, ks):
                    nxt[g.state_index[edges[k][1]]] += \
                        m * (1 - stay) * (r / R if R else 0)
            P = nxt
            if abs(t - 6.0) < dt / 2:
                snaps[6.0] = tuple(P)
            if abs(t - 12.0) < dt / 2:
                snaps[12.0] = tuple(P)
        for idx, tt in enumerate((6.0, 12.0)):
            for a, b in zip(fitted[idx], snaps[tt]):
                self.assertLess(abs(a - b), 0.12, (tt, fitted[idx], snaps[tt]))


class TestCliWorkflow(unittest.TestCase):
    def test_named_workflow_command(self):
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'hazardterrace',
             'transition probabilities'],
            cwd=ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn('transition probabilities', proc.stdout)
        self.assertIn("'sharded_coefficient_max_diff': 0.0", proc.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
