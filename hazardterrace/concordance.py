"""Compare eligible risk orderings in each stratum with entry-time checks."""
from .strata import groups,centered
from .algebra import dot
def concordance(cohort,beta):
    pairs=0; wins=0.0
    for rows in groups(cohort).values():
        rows=centered(rows)
        for a in rows:
            if not a.event: continue
            for b in rows:
                if b.subject==a.subject or not b.start<a.stop<b.stop: continue
                pairs+=1; delta=dot(beta,a.features)-dot(beta,b.features)
                wins+=1 if delta>0 else 0.5 if delta==0 else 0
    return None if not pairs else wins/pairs

