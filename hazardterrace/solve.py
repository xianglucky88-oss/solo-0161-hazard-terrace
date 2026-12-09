"""Perform forward and backward substitution."""
from math import fsum
from .cholesky import factor
def solve(matrix,rhs):
    l=factor(matrix); n=len(rhs); y=[0.0]*n; x=[0.0]*n
    for i in range(n): y[i]=(rhs[i]-fsum(l[i][j]*y[j] for j in range(i)))/l[i][i]
    for i in range(n-1,-1,-1): x[i]=(y[i]-fsum(l[j][i]*x[j] for j in range(i+1,n)))/l[i][i]
    return tuple(x)

