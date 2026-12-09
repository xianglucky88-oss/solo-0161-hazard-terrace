"""Cross-check analytic piecewise scores against central finite differences."""
from .piecewise_likelihood import evaluate


def finite_piecewise_gradient(cohort, bands, beta, alpha, ridge=0.0, step=1e-5):
    def loss(b, a):
        return evaluate(cohort, bands, b, a, ridge).loss

    result = []
    for j in range(len(alpha)):
        up = list(alpha)
        down = list(alpha)
        up[j] += step
        down[j] -= step
        result.append((loss(beta, tuple(up)) - loss(beta, tuple(down))) / (2 * step))
    for j in range(len(beta)):
        up = list(beta)
        down = list(beta)
        up[j] += step
        down[j] -= step
        result.append((loss(tuple(up), alpha) - loss(tuple(down), alpha)) / (2 * step))
    return tuple(result)
