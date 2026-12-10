"""批量多状态概率查询与逐时点转移传播。

传播规则严格按任务约定实现：

* 时间网格取查询工厂下全部转移基线步点与目标时点的并集；
* 每个网格时点对每个出发状态只做一次同步更新（先按旧分布计算所有来源，
  再构造新分布，因此同一时点不可能连续转移两次）；
* 离开当前状态的概率沿用单结局 Cox 模型对合计风险的解释：若该状态各条
  出发转移在此时点的风险增量为 ``r_k = exp(h_k + beta_k.x)``，合计风险
  ``R = sum r_k``，则 ``P(leave) = 1 - exp(-R)``；
* 各去向概率与各自风险成正比：``P(d_k | leave) = r_k / R``。

单转移（吸收态）特例下，本传播与既有
:func:`hazardterrace.survival.conditional_survival` 的结果一致。
"""
from dataclasses import dataclass
from math import exp, fsum, isfinite

from .algebra import dot
from .transition_records import canonical_state


@dataclass(frozen=True)
class TransitionQuery:
    """一次批量查询：设备当前状态、当前时点、协变量与目标期限。

    ``origin`` 是设备当前所处的时间轴时点；``times`` 是不早于 ``origin``
    的目标时点（绝对时间，与训练随访同一时间轴），顺序任意，输出按
    ``times`` 原顺序对齐。
    """
    key: str
    plant: str
    state: str
    features: tuple
    origin: float
    times: tuple

    def __post_init__(self):
        object.__setattr__(self, 'features', tuple(self.features))
        object.__setattr__(self, 'times', tuple(self.times))
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('invalid query key')
        if not isinstance(self.plant, str) or not self.plant:
            raise ValueError('invalid query plant')
        if not isinstance(self.state, str) or not self.state:
            raise ValueError('invalid current state')
        if not self.features or not all(map(isfinite, self.features)):
            raise ValueError('invalid query covariates')
        if not isfinite(self.origin):
            raise ValueError('invalid origin time')
        if not self.times or any(not isfinite(t) for t in self.times):
            raise ValueError('invalid query times')
        if any(t < self.origin for t in self.times):
            raise ValueError('query time before current origin')

    @classmethod
    def horizons(cls, key, plant, state, features, origin, horizons):
        """以距当前时点的期限偏移构造查询：目标时点 = ``origin + h``。"""
        horizons = tuple(horizons)
        if any(not isfinite(h) or h < 0 for h in horizons):
            raise ValueError('invalid horizons')
        return cls(key, plant, state, features, origin,
                   tuple(origin + h for h in horizons))


@dataclass(frozen=True)
class TransitionForecast:
    """单个查询在各目标时点的状态概率。

    ``probabilities[t][s]`` 与 ``states`` 对齐；``times`` 与查询输入顺序一致。
    """
    key: str
    states: tuple
    times: tuple
    probabilities: tuple

    def as_dicts(self):
        """每个目标时点返回 ``{状态: 概率}``。"""
        return tuple(dict(zip(self.states, row)) for row in self.probabilities)

    def at(self, time):
        """取最接近 ``time`` 的目标时点概率字典。"""
        index = min(range(len(self.times)),
                    key=lambda i: abs(self.times[i] - time))
        return dict(zip(self.states, self.probabilities[index]))


def _stable_total_and_shares(log_risks):
    """给定各转移对数风险，返回 (合计 R, 归一化份额)。"""
    high = max(log_risks)
    parts = [exp(lr - high) for lr in log_risks]
    mass = fsum(parts)
    if high > 40.0:
        return float('inf'), tuple(part / mass for part in parts)
    total = exp(high) * mass
    if total > 40.0:
        return float('inf'), tuple(part / mass for part in parts)
    return total, tuple(part / mass for part in parts)


def apply_time_point(probabilities, time, model, query, etas):
    """在单个基线时点做一次同步竞争风险更新，返回新的概率向量。"""
    graph = model.graph
    state_count = graph.state_count
    next_prob = [0.0] * state_count
    for source_index, source in enumerate(graph.states):
        mass = probabilities[source_index]
        if mass == 0.0:
            continue
        outgoing = graph.outgoing(source)
        log_risks = []
        edge_ids = []
        for edge_index in outgoing:
            log_risk = model.log_risk_at(
                edge_index, query.plant, time, etas[edge_index])
            if log_risk is not None:
                log_risks.append(log_risk)
                edge_ids.append(edge_index)
        if not log_risks:
            next_prob[source_index] += mass
            continue
        total, shares = _stable_total_and_shares(log_risks)
        if total == float('inf'):
            stay = 0.0
            leave = 1.0
        else:
            stay = exp(-total)
            leave = 1.0 - stay
        next_prob[source_index] += mass * stay
        for edge_index, share in zip(edge_ids, shares):
            target = graph.edges[edge_index][1]
            target_index = graph.state_index[target]
            next_prob[target_index] += mass * leave * share
    return tuple(next_prob)


def propagate(model, query):
    """从查询的当前状态出发，沿基线步点网格传播到各目标时点。

    返回与 ``query.times`` 同顺序的概率元组，每项是与
    ``model.graph.states`` 对齐的概率向量。
    """
    graph = model.graph
    if query.plant not in model.plants:
        raise ValueError('unknown plant stratum: %r' % (query.plant,))
    if len(query.features) != model.dimension:
        raise ValueError('covariate dimension mismatch')
    current = graph.resolve_state(query.state)
    start_index = graph.state_index[current]
    etas = tuple(dot(beta, query.features) for beta in model.coefficients)

    max_time = max(query.times)
    grid = set()
    for edge_index in range(graph.edge_count):
        table = model._index.get((edge_index, query.plant))
        if table:
            for time in table:
                if query.origin < time <= max_time:
                    grid.add(time)
    grid = sorted(grid)

    order = sorted(range(len(query.times)), key=lambda i: query.times[i])
    probabilities = [0.0] * graph.state_count
    probabilities[start_index] = 1.0
    output = [None] * len(query.times)
    grid_pos = 0
    for output_index in order:
        target_time = query.times[output_index]
        while grid_pos < len(grid) and grid[grid_pos] <= target_time:
            probabilities = apply_time_point(
                probabilities, grid[grid_pos], model, query, etas)
            grid_pos += 1
        output[output_index] = tuple(probabilities)
    return tuple(output)


def forecast(model, query):
    """返回单个查询的 :class:`TransitionForecast`。"""
    return TransitionForecast(
        query.key, model.graph.states, query.times, propagate(model, query))


def state_probabilities(model, query):
    """单查询原始概率：``times`` 顺序的 (各状态概率,) 元组。"""
    return propagate(model, query)


def predict_transitions(model, queries):
    """批量查询并保留调用方键：``{key: ((p_state0, p_state1, ...), ...)}``。

    内层向量与模型图的 ``states`` 对齐，外层与每个查询的 ``times`` 对齐。
    """
    queries = tuple(queries)
    keys = [q.key for q in queries]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate query key')
    return {q.key: propagate(model, q) for q in queries}


def forecast_batch(model, queries):
    """批量查询，返回 ``{key: TransitionForecast}`` 的富结果。"""
    queries = tuple(queries)
    if len({q.key for q in queries}) != len(queries):
        raise ValueError('duplicate query key')
    return {q.key: forecast(model, q) for q in queries}


def probability_dicts(model, query):
    """单查询便捷形式：每个目标时点一个 ``{状态: 概率}`` 字典。"""
    return forecast(model, query).as_dicts()


def resolve_query_state(model, state):
    """供外部复用的状态解析（含中文别名）。"""
    return model.graph.resolve_state(canonical_state(state))
