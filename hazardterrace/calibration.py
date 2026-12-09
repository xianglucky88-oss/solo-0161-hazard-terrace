"""Compute predicted expected failures for final observed intervals."""
from math import fsum
def expected_failures(model,rows):
    observed=sum(r.event for r in rows)
    expected=fsum(1-model.survival(r.stratum,r.features,r.start,r.stop) for r in rows)
    return observed,expected

