"""Compatibility entry module for the IPCW Brier validation.

The canonical implementation lives in :mod:`hazardterrace.brier`
(core math and orchestration) and :mod:`hazardterrace.brier_io`
(center shard loading). This module re-exports the public surface so
``from hazardterrace.brier_score import brier_scores`` works as well.
"""
from .brier import (
    NOT_ESTIMABLE,
    Segment,
    PersonHistory,
    EvaluationPerson,
    HorizonScore,
    BrierReport,
    link_persons,
    select_evaluation,
    km_censor_curve,
    curve_at,
    center_terminal_rows,
    center_censor_curve_for,
    center_censor_curves,
    center_support_times,
    brier_at_horizon,
    score_horizons,
    center_contribution_totals,
    reconcile,
    compute_report,
    brier_scores,
    not_estimable_marker,
)
from .brier_io import (
    DataError,
    parse_record,
    read_shard_file,
    discover_center_shards,
    load_task_spec,
    horizons_from_spec,
    segments_from_observations,
)

__all__ = [
    "NOT_ESTIMABLE", "Segment", "PersonHistory", "EvaluationPerson",
    "HorizonScore", "BrierReport", "link_persons", "select_evaluation",
    "km_censor_curve", "curve_at", "center_terminal_rows",
    "center_censor_curve_for", "center_censor_curves", "center_support_times",
    "brier_at_horizon", "score_horizons", "center_contribution_totals",
    "reconcile", "compute_report", "brier_scores", "not_estimable_marker",
    "DataError", "parse_record", "read_shard_file", "discover_center_shards",
    "load_task_spec", "horizons_from_spec", "segments_from_observations",
]
