"""Deterministic grouping by baseline hazard population."""
from .records import Observation
def groups(cohort):
    result={}
    for row in cohort.rows: result.setdefault(row.stratum, []).append(row)
    return {key:tuple(sorted(rows,key=lambda r:(r.stop,r.start,r.subject))) for key,rows in sorted(result.items())}
def reference(rows):
    """Covariate origin shared by one stratum: the first record in canonical order."""
    return rows[0].features
def centered(rows):
    """Re-express one stratum's covariates relative to its reference record.

    Adding a constant vector to every covariate of a stratum only moves the
    measurement zero point; the partial likelihood, its derivatives and the
    fitted baseline are unchanged.  Measuring covariates from a per-stratum
    origin keeps every linear predictor and moment near the data spread so a
    shifted zero point cannot leak rounding error into the fit.
    """
    origin=reference(rows)
    return tuple(Observation(r.subject,r.stratum,r.start,r.stop,r.event,tuple(x-o for x,o in zip(r.features,origin))) for r in rows)
