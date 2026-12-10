"""分层 Cox 转移模型的联合拟合。

全部转移系数拼成一个向量联合优化；目标的信息矩阵在转移边之间按边分块，
共同均值偏差惩罚在各边同坐标系数之间引入耦合。Newton 方向复用既有
:func:`hazardterrace.step.direction` 的阻尼 Cholesky 逻辑，步长选择复用
Armijo 回退规则，保证与单结局库一致的收敛行为。
"""
from dataclasses import dataclass
from math import fsum, isfinite

from .algebra import dot
from .step import direction
from .transition_objective import (
    TransitionTerms, unflatten_coefficients, flatten_coefficients,
    evaluate_transition, resolve_strength)


@dataclass(frozen=True)
class TransitionFit:
    """联合拟合结果；``coefficients`` 按图的边顺序给出每条转移的系数向量。"""
    coefficients: tuple
    theta: tuple
    objective: float
    iterations: int
    converged: bool
    history: tuple
    method: str
    strength: float
    graph: object
    gradient: tuple

    def dispersion(self):
        """各转移系数与其共同均值的平方偏差之和（惩罚未乘强度）。"""
        means = tuple(fsum(beta[j] for beta in self.coefficients)
                      / len(self.coefficients)
                      for j in range(len(self.coefficients[0])))
        return fsum((beta[j] - means[j]) ** 2
                    for beta in self.coefficients for j in range(len(means)))


def _backtracking(evaluate, theta, terms, step):
    """与 hazardterrace.line_search 相同的 Armijo 接受规则。"""
    slope = dot(terms.gradient, step)
    alpha = 1.0
    if slope >= 0:
        return None
    for _ in range(40):
        candidate = tuple(x + alpha * y for x, y in zip(theta, step))
        result = evaluate(candidate)
        if result.loss <= terms.loss + 1e-4 * alpha * slope:
            return candidate, result, alpha
        alpha *= 0.5
    return None


def train_transition(evaluate, graph, dimension, strength, method,
                      initial=None, max_iter=100, tolerance=1e-9):
    """通用训练循环；``evaluate(theta)`` 返回 :class:`TransitionTerms`。"""
    if not isinstance(max_iter, int) or max_iter < 0:
        raise ValueError('invalid iteration controls')
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError('invalid tolerance')
    edge_count = graph.edge_count
    size = edge_count * dimension
    if initial is None:
        theta = (0.0,) * size
    else:
        theta = tuple(initial)
        if len(theta) != size or not all(map(isfinite, theta)):
            raise ValueError('invalid initial coefficients')
    terms = evaluate(theta)
    if not isinstance(terms, TransitionTerms):
        raise TypeError('evaluator must return TransitionTerms')
    trace = [terms.loss]
    for _ in range(max_iter):
        if max(map(abs, terms.gradient)) <= tolerance:
            break
        step = direction(terms)
        accepted = _backtracking(evaluate, theta, terms, step)
        if accepted is None:
            break
        theta, terms, _alpha = accepted
        trace.append(terms.loss)
    converged = max(map(abs, terms.gradient)) <= tolerance
    coefficients = unflatten_coefficients(theta, edge_count, dimension)
    return TransitionFit(
        coefficients, theta, terms.loss, len(trace) - 1, converged,
        tuple(trace), method, strength, graph, terms.gradient)


def fit_transitions(data, initial=None, graph=None, strength=None,
                    method='efron', max_iter=100, tolerance=1e-9, **kwargs):
    """在集中队列上联合拟合分层 Cox 转移模型。

    参数
    ----
    data:
        :class:`~hazardterrace.transition_records.TransitionCohort` 或分段
        可迭代对象。
    graph:
        转移图；``None`` 时从随访中自动推导。
    strength:
        跨转移共同均值平方偏差惩罚强度（非负）；也可用别名
        ``penalty`` / ``shrinkage`` / ``lam`` 传入，缺省 0.5。
    """
    strength = resolve_strength(strength, kwargs)
    from .transition_records import as_cohort, resolve_graph_if_needed
    cohort = as_cohort(data)
    graph = resolve_graph_if_needed(cohort, graph)
    if method not in ('efron', 'breslow'):
        raise ValueError('unknown tie rule')
    dimension = cohort.dimension

    def evaluate(theta):
        return evaluate_transition(
            cohort, theta=theta, graph=graph,
            strength=strength, method=method)

    return train_transition(
        evaluate, graph, dimension, strength, method,
        initial=initial, max_iter=max_iter, tolerance=tolerance)


def fit_coefficients_from_theta(theta, graph, dimension):
    """便捷解包：平坦参数 -> 按边对齐的嵌套系数。"""
    return unflatten_coefficients(tuple(theta), graph.edge_count, dimension)


def aligned_theta(coefs, graph):
    """把按图边顺序的嵌套系数展平为训练向量。"""
    return flatten_coefficients(coefs)
