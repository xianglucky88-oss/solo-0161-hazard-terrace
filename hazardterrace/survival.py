"""Predict conditional survival using interval hazard increments."""
from math import exp,fsum,log
from .algebra import dot
def conditional_survival(increments,beta,features,entry,query):
    if query<entry: raise ValueError('query before entry')
    score=dot(beta,features); terms=[h+score for t,h in increments if entry<t<=query]
    if not terms: return 1.0
    high=max(terms)
    if high>7: return 0.0
    mass=exp(high)*fsum(exp(x-high) for x in terms)
    return exp(-mass)

