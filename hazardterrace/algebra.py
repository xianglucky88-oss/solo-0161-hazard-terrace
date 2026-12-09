"""Small dense vector and symmetric matrix arithmetic."""
from math import fsum
def dot(a,b):
    if len(a)!=len(b): raise ValueError('vector dimensions differ')
    return fsum(x*y for x,y in zip(a,b))
def zeros(n): return [0.0]*n
def outer(x): return [[a*b for b in x] for a in x]
def axpy(a,b,scale): return [x+scale*y for x,y in zip(a,b)]

