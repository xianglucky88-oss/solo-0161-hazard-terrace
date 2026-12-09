"""Reject increases in penalized partial likelihood."""
from .algebra import dot,axpy
from .objective import evaluate
def search(cohort,beta,terms,step,method,ridge):
    slope=dot(terms.gradient,step); alpha=1.0
    if slope>=0: return None
    for _ in range(30):
        candidate=tuple(axpy(beta,step,alpha)); result=evaluate(cohort,candidate,method,ridge)
        if result.loss<=terms.loss+1e-4*alpha*slope: return candidate,result,alpha
        alpha*=0.5
    return None

