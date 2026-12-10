"""``hazardterrace.multistate`` 别名入口，等价于 :mod:`hazardterrace.transitions`。"""
from .transitions import *  # noqa: F401,F403
from .transitions import (  # noqa: F401
    TransitionSegment as MultiStateSegment,
    TransitionCohort as MultiStateCohort,
    TransitionGraph as MultiStateTransitionGraph,
    TransitionFit as MultiStateFit,
    TransitionModel as MultiStateModel,
    TransitionQuery as MultiStateQuery,
    fit_transitions as fit_multistate_model,
    publish_transitions as publish_multistate_model,
    predict_transitions as predict_multistate_probabilities,
    fit_plants as fit_multistate_from_plants,
)
