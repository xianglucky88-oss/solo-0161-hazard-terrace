"""Compare independent analytic and central-difference score derivatives."""
from .objective import evaluate
def finite_gradient(cohort,beta,method='efron',ridge=0.1,step=1e-5):
    result=[]
    for i in range(len(beta)):
        left=list(beta);right=list(beta);left[i]-=step;right[i]+=step
        result.append((evaluate(cohort,right,method,ridge).loss-evaluate(cohort,left,method,ridge).loss)/(2*step))
    return tuple(result)

