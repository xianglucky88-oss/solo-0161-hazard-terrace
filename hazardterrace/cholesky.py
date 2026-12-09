"""Factor a symmetric positive definite information matrix."""
from math import fsum,sqrt
def factor(matrix):
    n=len(matrix); lower=[[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            residual=matrix[i][j]-fsum(lower[i][k]*lower[j][k] for k in range(j))
            if i==j:
                if residual<=0: raise ArithmeticError('information not positive definite')
                lower[i][j]=sqrt(residual)
            else: lower[i][j]=residual/lower[j][j]
    return lower

