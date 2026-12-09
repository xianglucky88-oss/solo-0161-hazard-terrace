"""Compute a cluster-robust covariance with a penalized information bread."""
from math import fsum
from .cluster_scores import cluster_scores
from .uncertainty import covariance

def sandwich(cohort, beta, method='efron', ridge=.1):
    scores = cluster_scores(cohort, beta, method)
    bread = covariance(cohort, beta, method, ridge)
    projected = [tuple(fsum(a * b for a, b in zip(row, score)) for row in bread)
                 for score in scores.values()]
    size = cohort.dimension
    return tuple(tuple(fsum(row[i] * row[j] for row in projected)
                       for j in range(size)) for i in range(size))
