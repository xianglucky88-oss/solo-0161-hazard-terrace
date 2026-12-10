"""Hazard Terrace 分层 Cox 多状态转移模型公共入口。

典型用法::

    from hazardterrace.transitions import (
        transition_example, transition_graph, fit_transitions,
        publish_transitions, transition_queries, predict_transitions)

    cohort = transition_example()
    graph = transition_graph()
    fit = fit_transitions(cohort, graph=graph, strength=0.75)
    model = publish_transitions(cohort, fit)
    forecast = predict_transitions(model, transition_queries())

各厂明细留厂时改用 :func:`hazardterrace.plant_shards.fit_plants`，其结果与
集中拟合一致。
"""
from .transition_records import (
    TransitionSegment, TransitionCohort, TransitionGraph,
    equipment_graph, equipment_graph_zh, graph_from_segments,
    canonical_state, as_cohort, coerce_segments,
    RUNNING, DOWN, SCRAPPED, STATE_ALIASES)
from .transition_objective import (
    TransitionTerms, EdgeContribution,
    evaluate_transition, finite_transition_gradient,
    flatten_coefficients, unflatten_coefficients, common_means,
    mean_deviation_penalty, penalty_terms)
from .transition_training import TransitionFit, fit_transitions, train_transition
from .transition_baseline import edge_log_increments, publish_baselines
from .transition_model import TransitionModel, publish_transitions
from .transition_predict import (
    TransitionQuery, TransitionForecast,
    propagate, forecast, state_probabilities,
    predict_transitions, forecast_batch, probability_dicts)
from .plant_shards import (
    PlantShard, PlantSummary, split_by_plant,
    fit_plants, fit_plant_summaries, evaluate_shards,
    aggregate_summaries, sharded_plant_contributions)
from .transition_io import (
    dumps_transition_model, loads_transition_model)
from .transition_api import TransitionCox, fit_and_predict
from .transition_fixtures import (
    transition_segments, transition_example, transition_graph,
    transition_shards, transition_queries)

# ---- 面向不同命名习惯的别名 ----
Segment = TransitionSegment
TransitionData = TransitionCohort
MultiStateGraph = TransitionGraph
EquipmentGraph = equipment_graph
fit_multistate = fit_transitions
fit_joint_transitions = fit_transitions
fit_from_plants = fit_plants
MultiStateModel = TransitionModel
TransitionPredictor = TransitionModel
StateQuery = TransitionQuery
predict_state_probabilities = predict_transitions
batch_state_probabilities = predict_transitions
state_probability = state_probabilities
Plant = PlantShard
PlantFragment = PlantShard
dumps_transition = dumps_transition_model
loads_transition = loads_transition_model
# 类风格与其它常见命名别名。
TransitionCoxModel = TransitionCox
MultiStateCox = TransitionCox
HierarchicalTransitionCox = TransitionCox
fit_transition_model = fit_transitions
fit_multi_state = fit_transitions
fit_state_transitions = fit_transitions
fit_hierarchical_transitions = fit_transitions
predict_state_probability = predict_transitions
state_probability_batch = predict_transitions

__all__ = [
    'TransitionSegment', 'TransitionCohort', 'TransitionGraph',
    'equipment_graph', 'equipment_graph_zh', 'graph_from_segments',
    'canonical_state', 'as_cohort', 'coerce_segments',
    'RUNNING', 'DOWN', 'SCRAPPED', 'STATE_ALIASES',
    'TransitionTerms', 'EdgeContribution',
    'evaluate_transition', 'finite_transition_gradient',
    'flatten_coefficients', 'unflatten_coefficients',
    'common_means', 'mean_deviation_penalty', 'penalty_terms',
    'TransitionFit', 'fit_transitions', 'train_transition',
    'edge_log_increments', 'publish_baselines',
    'TransitionModel', 'publish_transitions',
    'TransitionQuery', 'TransitionForecast',
    'propagate', 'forecast', 'state_probabilities',
    'predict_transitions', 'forecast_batch', 'probability_dicts',
    'PlantShard', 'PlantSummary', 'split_by_plant',
    'fit_plants', 'fit_plant_summaries', 'evaluate_shards',
    'aggregate_summaries', 'sharded_plant_contributions',
    'dumps_transition_model', 'loads_transition_model',
    'TransitionCox', 'fit_and_predict',
    'transition_segments', 'transition_example', 'transition_graph',
    'transition_shards', 'transition_queries',
    'Segment', 'TransitionData', 'MultiStateGraph', 'EquipmentGraph',
    'fit_multistate', 'fit_joint_transitions', 'fit_from_plants',
    'MultiStateModel', 'TransitionPredictor', 'StateQuery',
    'predict_state_probabilities', 'batch_state_probabilities',
    'state_probability', 'Plant', 'PlantFragment',
    'dumps_transition', 'loads_transition',
    'TransitionCoxModel', 'MultiStateCox', 'HierarchicalTransitionCox',
    'fit_transition_model', 'fit_multi_state', 'fit_state_transitions',
    'fit_hierarchical_transitions', 'predict_state_probability',
    'state_probability_batch',
]


def main():
    """``python3 -B -m hazardterrace.transitions`` 的离线演示入口。"""
    from .transition_demo import run_transition_workflow
    result = run_transition_workflow()
    print('transition probabilities', repr(result))


if __name__ == '__main__':
    main()
