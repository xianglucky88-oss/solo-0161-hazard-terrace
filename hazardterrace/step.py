"""Select a damped Newton direction if information is ill-conditioned."""
from .solve import solve
def direction(terms):
    n=len(terms.gradient)
    for damping in (0.0,1e-8,1e-6,1e-4,1e-2,1.0):
        matrix=[[x+(damping if i==j else 0) for j,x in enumerate(row)] for i,row in enumerate(terms.information)]
        try: return solve(matrix,tuple(-x for x in terms.gradient))
        except ArithmeticError: continue
    raise ArithmeticError('no positive information direction')

