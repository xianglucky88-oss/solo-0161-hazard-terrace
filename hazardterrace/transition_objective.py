"""分层 Cox 转移模型的惩罚偏似然目标。

参数按 ``(转移边 k, 协变量坐标 j)`` 展平：每条转移拥有自己的系数向量
``beta_k``（各厂/分层共享），目标由三部分组成：

* 每个 (工厂, 转移边) 内、仅以处于出发状态且仍在随访的分段构造的 Cox
  事件组项（直接复用 :mod:`hazardterrace.contribution` 的 Efron/Breslow
  观测信息语义）；
* 各转移系数与其跨转移共同均值 ``mu_j = mean_k beta_{k,j}`` 的平方偏差，
  按给定强度 ``strength`` 计入，采用与既有 ridge 一致的半权重约定
  ``0.5 * strength * sum_k,j (beta_kj - mu_j)^2``；
* 解析梯度与观测信息矩阵（Newton 方向使用）。

集中拟合与各厂分片拟合调用同一个 :func:`assemble_with_penalty`，因此归约
顺序与浮点结果完全一致。
"""
from dataclasses import dataclass
from math import fsum, isfinite

from .events import failures
from .risk import predictors
from .contribution import event_terms
from .records import Observation


@dataclass(frozen=True)
class EdgeContribution:
    """一个工厂内一条转移边的全部 Cox 事件组归约结果。"""
    loss: float
    gradient: tuple
    information: tuple
    events: int
    groups: int


@dataclass(frozen=True)
class TransitionTerms:
    """转移模型的负惩罚偏似然、梯度与观测信息。"""
    loss: float
    gradient: tuple
    information: tuple
    edge_contributions: tuple
    penalty: float
    means: tuple


def flatten_coefficients(coefs):
    """把 ``K`` 个长度 ``d`` 的系数向量展平为 ``K*d`` 向量。"""
    return tuple(x for beta in coefs for x in beta)


def unflatten_coefficients(theta, edge_count, dimension):
    if len(theta) != edge_count * dimension:
        raise ValueError('coefficient layout mismatch')
    return tuple(tuple(theta[k * dimension:(k + 1) * dimension])
                 for k in range(edge_count))


def common_means(coefs):
    """每个协变量坐标上跨转移系数的共同均值。"""
    edge_count = len(coefs)
    return tuple(fsum(beta[j] for beta in coefs) / edge_count
                 for j in range(len(coefs[0])))


def mean_deviation_penalty(coefs, strength):
    """``0.5*strength*sum_k,j (beta_kj - mean_j)^2``。"""
    if strength < 0 or not isfinite(strength):
        raise ValueError('invalid penalty strength')
    means = common_means(coefs)
    deviation = fsum((beta[j] - means[j]) ** 2
                     for beta in coefs for j in range(len(means)))
    return 0.5 * strength * deviation


def penalty_terms(coefs, strength):
    """返回共同均值偏差惩罚的 (损失, 平坦梯度, 平坦信息)。

    梯度分量 ``dP/d beta_{k,j} = strength*(beta_{k,j}-mu_j)``；
    信息块对同一协变量坐标为 ``strength*(I_K - J_K/K)``。
    """
    if strength < 0 or not isfinite(strength):
        raise ValueError('invalid penalty strength')
    edge_count = len(coefs)
    dimension = len(coefs[0])
    means = common_means(coefs)
    loss = 0.5 * strength * fsum(
        (beta[j] - means[j]) ** 2 for beta in coefs for j in range(dimension))
    gradient = tuple(strength * (coefs[k][j] - means[j])
                      for k in range(edge_count) for j in range(dimension))
    size = edge_count * dimension
    information = [[0.0] * size for _ in range(size)]
    for j in range(dimension):
        for k in range(edge_count):
            row = k * dimension + j
            for l in range(edge_count):
                col = l * dimension + j
                information[row][col] = strength * (
                    1.0 if k == l else 0.0) - strength / edge_count
    return loss, gradient, tuple(map(tuple, information)), means


def transition_observations(segments, edge):
    """把出发状态为 ``edge[0]`` 的分段转成现有 ``Observation`` 视图。

    只有末端恰好发生 ``edge`` 转移的分段标记为事件；同出发状态下经其他
    去向离开或被删失的分段仍作为风险暴露进入风险集（在事件时刻闭区间退出）。
    """
    source, target = edge
    return tuple(Observation(
        seg.device, seg.plant, seg.start, seg.stop,
        seg.to_state == target, seg.features)
        for seg in segments if seg.state == source)


def plant_edge_contribution(plant_segments, edge, beta, method='efron'):
    """单厂单转移边的 Cox 贡献（只含该厂、该出发状态的风险暴露）。"""
    dimension = len(beta)
    observations = transition_observations(plant_segments, edge)
    zero_grad = (0.0,) * dimension
    zero_info = tuple((0.0,) * dimension for _ in range(dimension))
    if not observations:
        return EdgeContribution(0.0, zero_grad, zero_info, 0, 0)
    if any(len(obs.features) != dimension for obs in observations):
        raise ValueError('covariate dimension mismatch')
    scores = predictors(observations, beta)
    group_terms = []
    event_count = 0
    for time, tied in failures(observations):
        group_terms.append(event_terms(observations, tied, time, scores, method))
        event_count += len(tied)
    loss = fsum(term.loss for term in group_terms)
    gradient = tuple(fsum(term.gradient[j] for term in group_terms)
                     for j in range(dimension))
    information = tuple(
        tuple(fsum(term.information[i][j] for term in group_terms)
              for j in range(dimension))
        for i in range(dimension))
    return EdgeContribution(loss, gradient, information,
                            event_count, len(group_terms))


def reduce_edge_contributions(contributions, dimension):
    """把多个工厂对同一条转移边的贡献按确定顺序求和。"""
    if not contributions:
        return EdgeContribution(0.0, (0.0,) * dimension,
                                tuple((0.0,) * dimension for _ in range(dimension)),
                                0, 0)
    return EdgeContribution(
        fsum(c.loss for c in contributions),
        tuple(fsum(c.gradient[j] for c in contributions)
              for j in range(dimension)),
        tuple(tuple(fsum(c.information[i][j] for c in contributions)
                    for j in range(dimension))
              for i in range(dimension)),
        sum(c.events for c in contributions),
        sum(c.groups for c in contributions))


def assemble_with_penalty(plant_contributions, graph, coefs, strength):
    """归约各厂贡献并叠加共同均值偏差惩罚。

    ``plant_contributions`` 为按工厂键排序的序列，每项是与 ``graph.edges``
    对齐的 ``EdgeContribution`` 元组。集中路径与分片路径共用本函数。
    """
    edge_count = graph.edge_count
    dimension = len(coefs[0])
    edge_contribs = tuple(
        reduce_edge_contributions(
            tuple(pc[k] for pc in plant_contributions), dimension)
        for k in range(edge_count))
    likelihood_loss = fsum(c.loss for c in edge_contribs)
    likelihood_grad = tuple(g for c in edge_contribs for g in c.gradient)
    size = edge_count * dimension
    information = [[0.0] * size for _ in range(size)]
    for k, contrib in enumerate(edge_contribs):
        for i in range(dimension):
            for j in range(dimension):
                information[k * dimension + i][k * dimension + j] = \
                    contrib.information[i][j]
    penalty_loss, penalty_grad, penalty_info, means = penalty_terms(coefs, strength)
    loss = likelihood_loss + penalty_loss
    gradient = tuple(likelihood_grad[i] + penalty_grad[i] for i in range(size))
    for i in range(size):
        for j in range(size):
            information[i][j] += penalty_info[i][j]
    return TransitionTerms(
        loss, gradient, tuple(map(tuple, information)),
        edge_contribs, penalty_loss, means)


def resolve_graph(cohort, graph):
    if graph is not None:
        return graph
    from .transition_records import graph_from_segments
    return graph_from_segments(cohort.segments)


def resolve_strength(strength, kwargs, default=0.5):
    """接受 ``strength`` 以及常见别名（penalty/shrinkage/lambda/alpha）。"""
    aliases = ('penalty_strength', 'shrinkage', 'shrink', 'penalty',
               'lam', 'lambda_', 'lambda', 'alpha', 'spread')
    given = [name for name in aliases if name in kwargs]
    if strength is not None and given:
        raise TypeError('multiple penalty strength parameters given')
    if given:
        if len(given) > 1:
            raise TypeError('multiple penalty strength aliases given: %s' % given)
        strength = kwargs.pop(given[0])
    kwargs.pop('ridge', None)  # 与单结局 ridge 命名兼容时忽略（本模型无独立 ridge）
    if kwargs:
        raise TypeError('unexpected keyword arguments: %s' % sorted(kwargs))
    if strength is None:
        strength = default
    if not isinstance(strength, (int, float)) or strength < 0 or not isfinite(strength):
        raise ValueError('invalid penalty strength')
    return float(strength)


def evaluate_transition(data, theta=None, coefs=None, graph=None,
                        strength=None, method='efron', **kwargs):
    """计算集中队列的转移模型目标。

    可传平坦 ``theta``（训练内部使用）或嵌套 ``coefs``（K 个向量）；
    ``data`` 可为 :class:`TransitionCohort` 或分段可迭代对象。惩罚强度除
    ``strength`` 外也接受 ``penalty`` / ``shrinkage`` / ``lam`` 等别名，
    缺省为 0.5。
    """
    strength = resolve_strength(strength, kwargs)
    from .transition_records import as_cohort
    cohort = as_cohort(data)
    graph = resolve_graph(cohort, graph)
    if method not in ('efron', 'breslow'):
        raise ValueError('unknown tie rule')
    dimension = cohort.dimension
    edge_count = graph.edge_count
    if coefs is None:
        if theta is None:
            theta = (0.0,) * (edge_count * dimension)
        theta = tuple(theta)
        if len(theta) != edge_count * dimension:
            raise ValueError('coefficient layout mismatch')
        coefs = unflatten_coefficients(theta, edge_count, dimension)
    else:
        coefs = tuple(tuple(beta) for beta in coefs)
        if len(coefs) != edge_count or any(len(b) != dimension for b in coefs):
            raise ValueError('coefficient layout mismatch')
        theta = flatten_coefficients(coefs)
    if not all(map(isfinite, theta)):
        raise ValueError('non-finite coefficients')

    by_plant = cohort.by_plant()
    plant_contributions = tuple(
        tuple(plant_edge_contribution(rows, edge, coefs[k], method)
              for k, edge in enumerate(graph.edges))
        for plant, rows in by_plant.items())
    return assemble_with_penalty(plant_contributions, graph, coefs, strength)


def finite_transition_gradient(data, theta, graph, strength=0.5,
                              method='efron', step=1e-6):
    """独立中心差分梯度，用于校验解析梯度（与既有 compare 风格一致）。"""
    theta = tuple(theta)
    result = []
    for i in range(len(theta)):
        left = list(theta)
        right = list(theta)
        left[i] -= step
        right[i] += step
        loss_left = evaluate_transition(
            data, theta=tuple(left), graph=graph,
            strength=strength, method=method).loss
        loss_right = evaluate_transition(
            data, theta=tuple(right), graph=graph,
            strength=strength, method=method).loss
        result.append((loss_right - loss_left) / (2 * step))
    return tuple(result)
