"""Deterministic grouping by baseline hazard population."""
def groups(cohort):
    result={}
    for row in cohort.rows: result.setdefault(row.stratum, []).append(row)
    return {key:tuple(sorted(rows,key=lambda r:(r.stop,r.start,r.subject))) for key,rows in sorted(result.items())}

