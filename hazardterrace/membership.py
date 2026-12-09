"""Apply open-entry, closed-exit risk-set membership."""
def at_risk(rows,time): return tuple(row for row in rows if row.start < time <= row.stop)
def overlapping(rows,begin,end):
    if end<=begin: raise ValueError('invalid time range')
    return tuple(r for r in rows if r.start < end and r.stop > begin)

