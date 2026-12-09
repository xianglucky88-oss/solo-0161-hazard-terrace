"""Invert observed information for coefficient standard errors."""
from math import sqrt
from .objective import evaluate
from .solve import solve
def covariance(cohort,beta,method='efron',ridge=0.1):
    n=cohort.dimension; info=evaluate(cohort,beta,method,ridge).information
    return tuple(solve(info,tuple(float(i==j) for i in range(n))) for j in range(n))
def standard_errors(matrix): return tuple(sqrt(matrix[i][i]) for i in range(len(matrix)))

