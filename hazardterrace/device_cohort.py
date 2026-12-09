"""Validate device segment dimensions, adjacency and terminal-state rules."""
from dataclasses import dataclass


def _subject_history(rows):
    histories = {}
    for row in rows:
        histories.setdefault(row.subject, []).append(row)
    for rows_for_subject in histories.values():
        ordered = sorted(rows_for_subject, key=lambda r: (r.start, r.stop))
        if len({r.stratum for r in rows_for_subject}) != 1:
            raise ValueError('device stratum must stay consistent')
        if any(a.stop > b.start for a, b in zip(ordered, ordered[1:])):
            raise ValueError('overlapping device history')
        terminal = [r for r in ordered if r.status in ('gap', 'exact')]
        if len(terminal) > 1:
            raise ValueError('device can only terminate once')
        if terminal and terminal[0] is not ordered[-1]:
            raise ValueError('failure segment must close the device history')
        if any(a.status == 'gap' or a.status == 'exact' for a in ordered[:-1]):
            raise ValueError('failure segment must close the device history')
    return histories


@dataclass(frozen=True)
class DeviceCohort:
    rows: tuple

    def __post_init__(self):
        object.__setattr__(self, 'rows', tuple(self.rows))
        if not self.rows:
            raise ValueError('empty device cohort')
        if any(len(r.features) != self.dimension for r in self.rows):
            raise ValueError('mixed feature dimension')
        _subject_history(self.rows)

    @property
    def dimension(self):
        return len(self.rows[0].features)

    @property
    def strata(self):
        return tuple(sorted({r.stratum for r in self.rows}))

    @property
    def subjects(self):
        return tuple(sorted({r.subject for r in self.rows}))
