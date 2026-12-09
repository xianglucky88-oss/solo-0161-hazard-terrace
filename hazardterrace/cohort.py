"""Validate cohort feature dimensions and non-overlapping subject intervals."""
from dataclasses import dataclass
from .records import Observation
@dataclass(frozen=True)
class Cohort:
    rows: tuple[Observation, ...]
    def __post_init__(self):
        object.__setattr__(self, "rows", tuple(self.rows))
        if not self.rows: raise ValueError('empty cohort')
        if any(len(r.features) != self.dimension for r in self.rows): raise ValueError('mixed dimension')
        subjects = {}
        for r in self.rows: subjects.setdefault(r.subject, []).append(r)
        for rows in subjects.values():
            ordered = sorted(rows, key=lambda r:r.start)
            if len({r.stratum for r in rows}) != 1 or any(a.stop > b.start or a.event for a,b in zip(ordered,ordered[1:])):
                raise ValueError('inconsistent subject history')
    @property
    def dimension(self): return len(self.rows[0].features)

