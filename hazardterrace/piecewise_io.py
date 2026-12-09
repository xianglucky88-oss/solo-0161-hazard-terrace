"""Serialize and validate a published piecewise-exponential model."""
import json
from math import isfinite
from .piecewise_model import PiecewiseModel


def dumps_piecewise(model):
    return json.dumps({
        'kind': 'piecewise-exponential',
        'beta': model.beta,
        'bands': model.bands,
        'hazards': model.hazards,
    }, allow_nan=False)


def loads_piecewise(data):
    obj = json.loads(data)
    if obj.get('kind') != 'piecewise-exponential':
        raise ValueError('not a piecewise model')
    beta = tuple(map(float, obj['beta']))
    if not beta or not all(map(isfinite, beta)):
        raise ValueError('invalid coefficients')
    bands, hazards = [], []
    for stratum, cuts in obj['bands']:
        points = tuple(map(float, cuts))
        if not isinstance(stratum, str) or not stratum:
            raise ValueError('invalid stratum label')
        if any(not isfinite(x) or x <= 0 for x in points):
            raise ValueError('invalid band cuts')
        if any(a >= b for a, b in zip(points, points[1:])):
            raise ValueError('band cuts must be ordered')
        bands.append((stratum, points))
    band_strata = {stratum for stratum, _ in bands}
    for stratum, values in obj['hazards']:
        if stratum not in band_strata:
            raise ValueError('hazard table without matching bands')
        row = tuple(map(float, values))
        if not row or any(not isfinite(x) or x <= 0 for x in row):
            raise ValueError('baseline hazards must be positive')
        hazards.append((stratum, row))
    if len(band_strata) != len(bands) or len(hazards) != len(bands):
        raise ValueError('duplicate stratum in model')
    expected = {stratum: len(cuts) + 1 for stratum, cuts in bands}
    if any(len(dict(hazards)[stratum]) != count
           for stratum, count in expected.items()):
        raise ValueError('hazard count does not match band layout')
    return PiecewiseModel(beta, tuple(sorted(bands)), tuple(sorted(hazards)))
