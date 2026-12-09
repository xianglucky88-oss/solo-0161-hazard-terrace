"""Expand tied failures according to the selected likelihood convention."""
def denominators(risk,event,count,method):
    if method not in ('efron','breslow'): raise ValueError('unknown tie convention')
    for k in range(count):
        moment=risk.minus(event,k/count) if method=='efron' else risk
        if moment.mass<=0: raise ArithmeticError('empty denominator')
        yield moment

