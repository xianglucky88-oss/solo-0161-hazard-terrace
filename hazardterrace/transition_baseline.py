"""每条 (工厂, 转移边) 的分层基线 hazard 步点估计。

完全复用单结局库的 :func:`hazardterrace.baseline.log_increments` 语义：
发布的每个步点 ``(t, h)`` 满足查询协变量下该转移在 ``t`` 的风险增量为
``exp(h + beta_k . x)``，Efron/Breslow 并列约定与拟合一致。
"""
from .baseline import log_increments
from .transition_objective import transition_observations


def edge_log_increments(plant_segments, edge, beta, method='efron'):
    """估计单厂单转移边的对数基线增量步点。"""
    observations = transition_observations(plant_segments, edge)
    if not observations:
        return ()
    return log_increments(observations, beta, method)


def publish_baselines(by_plant, graph, coefficients, method='efron'):
    """生成全部 ``((edge_index, plant), ((time, log_increment), ...))``。

    ``by_plant`` 为工厂键到该厂分段元组的映射（已按确定顺序排列）。
    """
    tables = []
    for plant in sorted(by_plant):
        rows = by_plant[plant]
        for k, edge in enumerate(graph.edges):
            increments = edge_log_increments(
                rows, edge, coefficients[k], method)
            tables.append(((k, plant), tuple(increments)))
    return tuple(tables)
