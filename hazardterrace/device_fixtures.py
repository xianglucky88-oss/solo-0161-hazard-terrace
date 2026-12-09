"""Synthetic device cohorts with inspection-driven interval censoring.

The generator simulates from a stratified piecewise-exponential PH model,
then hides each failure inside the inspection window that contains it.
Devices still working at follow-up end become right-censored segments.
Delayed entry, time-varying covariates and centre ownership are all
exercised by the default fixture.
"""
import math
import random
from .device_segments import Segment
from .device_cohort import DeviceCohort
from .device_shard import DeviceShard


def simulate_device(seed, subject, stratum, entry, horizon, beta,
                    hazards, cuts, inspection_grid):
    """Return the observed segment tuple for one simulated device."""
    rng = random.Random(seed)
    switch = entry + rng.uniform(0.4, 1.2)
    features_a = tuple(rng.uniform(-1, 1) for _ in beta)
    features_b = tuple(rng.uniform(-1, 1) for _ in beta)

    # Invert the piecewise-exponential cumulative hazard, honouring both the
    # baseline band cuts and the single covariate switch point.
    target = -math.log(rng.random())
    cumulative = 0.0
    time = entry
    failure = None
    edges = (0.0,) + cuts + (float('inf'),)
    while time < horizon and failure is None:
        features = features_a if time < switch else features_b
        risk = math.exp(sum(b * x for b, x in zip(beta, features)))
        band = next(k for k, (left, right) in enumerate(zip(edges[:-1], edges[1:]))
                    if left <= time < right)
        right = min(horizon, edges[band + 1] if band + 1 < len(edges) else horizon,
                    switch if time < switch else horizon)
        rate = hazards[band] * risk
        slice_hazard = rate * (right - time)
        if cumulative + slice_hazard >= target:
            failure = time + (target - cumulative) / rate
            break
        cumulative += slice_hazard
        time = right

    inspections = [t for t in inspection_grid if entry < t <= horizon]
    rows = []
    if failure is None:
        for begin, end, features in ((entry, switch, features_a),
                                     (switch, horizon, features_b)):
            stop = min(end, horizon)
            if begin < stop:
                rows.append(Segment(subject, stratum, begin, stop,
                                    'censored', features))
        return tuple(rows)

    last_working = entry
    first_failed = horizon
    for inspection in inspections:
        if inspection >= failure:
            first_failed = inspection
            break
        last_working = inspection
    for begin, end, features in ((entry, switch, features_a),
                                 (switch, horizon, features_b)):
        stop = min(end, last_working)
        if begin < stop:
            rows.append(Segment(subject, stratum, begin, stop,
                                'censored', features))
    gap_features = features_a if last_working < switch else features_b
    rows.append(Segment(subject, stratum, last_working, first_failed,
                        'gap', gap_features))
    return tuple(rows)


def example_device_cohort(seed=20261209):
    """Deterministic cohort spanning two strata and two owning centres."""
    rng = random.Random(seed)
    cuts = {'north': (2.0, 4.0), 'south': (3.0,)}
    beta = (0.8, -0.5)
    truth = {
        'north': (0.05, 0.12, 0.25),
        'south': (0.08, 0.18),
    }
    grid = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    rows = []
    for index in range(120):
        stratum = 'north' if index % 2 else 'south'
        entry = rng.uniform(0.0, 1.5)
        horizon = rng.uniform(4.5, 6.0)
        rows.extend(simulate_device(
            seed + index + 1, f'device-{index:02d}', stratum, entry, horizon,
            beta, truth[stratum], cuts[stratum], grid))
    cohort = DeviceCohort(tuple(rows))
    band_layout = tuple(sorted(cuts.items()))
    return cohort, band_layout, beta, truth


def split_centres(cohort, seed=7):
    """Assign segments to two centres, splitting some device histories."""
    rng = random.Random(seed)
    left, right = [], []
    for row in cohort.rows:
        (left if rng.random() < 0.55 else right).append(row)
    return DeviceShard(tuple(left)), DeviceShard(tuple(right))
