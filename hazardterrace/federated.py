"""Federated time-trend diagnostics over separately owned centers.

Centers keep every follow-up row (and its copies) local and only exchange
:class:`TrendSummary` aggregates: per-subject score residuals and information
matrices.  Merging the summaries reproduces the centralized calculation, and a
subject contributing follow-up to more than one center remains one robust
cluster because their score residuals are summed under one subject key.
"""
from .trends import TrendSummary, diagnose, event_ranks, local_summary


def local_center_summary(cohort, beta, spec, method='efron', ranks=None):
    """Center-side computation; returns a shareable aggregate only."""
    if ranks is None:
        ranks = event_ranks(cohort)
    return local_summary(cohort, beta, spec, method, ranks)


def global_event_ranks(center_event_times):
    """Build the shared rank transform from distinct event instants per center."""
    times = sorted({time for values in center_event_times for time in values})
    count = len(times)
    return {time: (index + 1.0) / count for index, time in enumerate(times)}


def _add_matrix(left, right):
    return tuple(tuple(left[i][j] + right[i][j] for j in range(len(left[0])))
                 for i in range(len(left)))


def merge_summaries(summaries):
    """Combine center aggregates into the pooled (centralized-equivalent) view."""
    if not summaries:
        raise ValueError('need at least one center summary')
    base = summaries[0]
    spec = base.spec
    width = base.width
    for summary in summaries[1:]:
        if summary.spec != spec:
            raise ValueError('summaries describe different trend specifications')
        if summary.width != width:
            raise ValueError('trend width mismatch')
    subject_scores = {}
    for summary in summaries:
        for subject, (u_x, u_z) in summary.subject_scores.items():
            if subject not in subject_scores:
                subject_scores[subject] = (list(u_x), list(u_z))
            else:
                old_x, old_z = subject_scores[subject]
                subject_scores[subject] = (
                    [a + b for a, b in zip(old_x, u_x)],
                    [a + b for a, b in zip(old_z, u_z)],
                )
    subject_scores = {
        subject: (tuple(values_x), tuple(values_z))
        for subject, (values_x, values_z) in subject_scores.items()
    }
    info_xx = base.info_xx
    info_xz = base.info_xz
    info_zz = base.info_zz
    for summary in summaries[1:]:
        info_xx = _add_matrix(info_xx, summary.info_xx)
        info_xz = _add_matrix(info_xz, summary.info_xz)
        info_zz = _add_matrix(info_zz, summary.info_zz)
    return TrendSummary(spec, subject_scores, width, info_xx, info_xz, info_zz)


def federated_diagnosis(center_summaries, tolerance=1e-10):
    """Merge every center's aggregate and return the pooled robust statistic."""
    return diagnose(merge_summaries(center_summaries), tolerance)
