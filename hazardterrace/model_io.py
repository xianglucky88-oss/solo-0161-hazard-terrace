"""Serialize and validate a published survival model."""
import json
from math import isfinite
from .model import Model
def dumps(model): return json.dumps({'coefficients':model.coefficients,'method':model.method,'baselines':model.baselines},allow_nan=False)
def loads(data):
    obj=json.loads(data); beta=tuple(map(float,obj['coefficients'])); method=obj['method']; rows=[]
    if not beta or not all(map(isfinite,beta)) or method not in ('efron','breslow'): raise ValueError('invalid model')
    for key,values in obj['baselines']:
        pairs=tuple((float(t),float(h)) for t,h in values)
        if not isinstance(key,str) or not key or any(not isfinite(t) or not isfinite(h) for t,h in pairs) or any(a[0]>=b[0] for a,b in zip(pairs,pairs[1:])): raise ValueError('invalid hazard table')
        rows.append((key,pairs))
    if len({x[0] for x in rows})!=len(rows): raise ValueError('duplicate stratum')
    return Model(beta,method,tuple(rows))

