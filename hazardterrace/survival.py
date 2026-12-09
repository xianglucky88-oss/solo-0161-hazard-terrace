"""Predict conditional survival using interval hazard increments."""
from math import exp,fsum,inf,isfinite
from .algebra import dot

def cumulative_hazard(increments,beta,features,start,query):
    """Return the cumulative hazard over the interval (start, query]."""
    if query<start: raise ValueError('query before entry')
    score=dot(beta,features); terms=[h+score for t,h in increments if start<t<=query]
    if not terms: return 0.0
    high=max(terms)
    try: mass=exp(high)*fsum(exp(x-high) for x in terms)
    except OverflowError: return inf
    return mass if isfinite(mass) else inf

def conditional_survival(increments,beta,features,entry,query):
    if query<entry: raise ValueError('query before entry')
    mass=cumulative_hazard(increments,beta,features,entry,query)
    if mass<=0: return 1.0
    return exp(-mass) if mass<inf else 0.0
