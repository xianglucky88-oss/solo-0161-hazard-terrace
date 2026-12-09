"""Identify unique failure instants and tied event groups."""
def failures(rows):
    result={}
    for row in rows:
        if row.event: result.setdefault(row.stop,[]).append(row)
    return tuple((t,tuple(result[t])) for t in sorted(result))

