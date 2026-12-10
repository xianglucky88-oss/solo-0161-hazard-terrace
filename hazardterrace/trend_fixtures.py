"""Small multi-center cohort for the time-trend diagnostic workflow."""
from .records import Observation as O
from .cohort import Cohort


def trend_example():
    """Two centers; bridge subjects contribute adjacent intervals to both."""
    return Cohort((
        O('a', 'north', 0.0, 2.0, True, (1.0, 0.2)),
        O('b', 'north', 0.0, 2.0, True, (0.3, 1.0)),
        O('c', 'north', 1.0, 3.0, False, (0.0, 0.1)),
        O('c', 'south', 3.0, 5.0, True, (0.0, 0.1)),
        O('d', 'north', 2.0, 4.0, False, (1.3, -0.4)),
        O('d', 'south', 4.0, 6.0, True, (1.3, -0.4)),
        O('e', 'south', 0.0, 3.0, True, (0.1, 1.4)),
        O('f', 'south', 0.0, 6.0, False, (-0.6, 0.2)),
        O('g', 'south', 1.0, 4.0, True, (0.8, 0.7)),
        O('h', 'south', 1.0, 4.0, True, (0.5, -0.3)),
    ))


def center_shards(cohort):
    north = Cohort(tuple(row for row in cohort.rows if row.stratum == 'north'))
    south = Cohort(tuple(row for row in cohort.rows if row.stratum == 'south'))
    return north, south
