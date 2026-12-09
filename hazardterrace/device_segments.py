"""Immutable inspection and follow-up segments for interval-censored devices.

A segment covers one interval on a device's follow-up timeline.  Three
terminal states are distinguished:

* ``censored`` : the device was confirmed working at ``stop`` (right
  censoring), the segment only contributes person-time;
* ``gap`` : the device failed somewhere inside ``(start, stop]`` and the
  exact failure instant is unknown, so the interval contributes
  ``log(S(start) - S(stop))`` rather than an event at a point;
* ``exact`` : the failure instant is recorded in ``at`` (``start < at <=
  stop``), kept for compatibility with devices whose event time is known.

Delayed entry is expressed by the first ``start`` being greater than zero
and covariate changes by adjacent segments carrying different features.
Segments of one device may be owned by different centres; the subject and
stratum labels stay attached to every segment.
"""
from dataclasses import dataclass
from math import isfinite

TERMINAL = frozenset(('censored', 'gap', 'exact'))


@dataclass(frozen=True)
class Segment:
    subject: str
    stratum: str
    start: float
    stop: float
    status: str
    features: tuple
    at: float = None

    def __post_init__(self):
        object.__setattr__(self, 'features', tuple(self.features))
        if not self.subject or not self.stratum:
            raise ValueError('segment needs subject and stratum labels')
        if not isfinite(self.start) or not isfinite(self.stop) or self.start >= self.stop:
            raise ValueError('invalid follow-up interval')
        if self.status not in TERMINAL:
            raise ValueError('unknown segment status')
        if not self.features or not all(map(isfinite, self.features)):
            raise ValueError('invalid covariates')
        if self.status == 'exact':
            if self.at is None or not isfinite(self.at) or not (self.start < self.at <= self.stop):
                raise ValueError('exact failure must lie inside the segment')
        elif self.at is not None:
            raise ValueError('only exact failures carry a failure instant')
