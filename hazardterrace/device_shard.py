"""Locally owned cohort shards that may hold only part of a device history.

A centre cannot assume its records form a complete device timeline: the
same device may be followed by another centre before or after.  Shards
therefore validate only dimension consistency and non-overlap, deferring
terminal-state and adjacency checks to :func:`assemble`.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceShard:
    rows: tuple

    def __post_init__(self):
        object.__setattr__(self, 'rows', tuple(self.rows))
        if not self.rows:
            raise ValueError('empty device shard')
        if any(len(r.features) != self.dimension for r in self.rows):
            raise ValueError('mixed feature dimension')
        histories = {}
        for row in self.rows:
            histories.setdefault(row.subject, []).append(row)
        for rows in histories.values():
            ordered = sorted(rows, key=lambda r: (r.start, r.stop))
            if len({r.stratum for r in rows}) != 1:
                raise ValueError('device stratum must stay consistent')
            if any(a.stop > b.start for a, b in zip(ordered, ordered[1:])):
                raise ValueError('overlapping device history')

    @property
    def dimension(self):
        return len(self.rows[0].features)


def assemble(shards):
    """Pool centre shards into one fully validated device cohort."""
    from .device_cohort import DeviceCohort
    material = tuple(row for shard in shards for row in shard.rows)
    return DeviceCohort(material)
