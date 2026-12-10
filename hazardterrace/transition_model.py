"""绑定联合拟合系数与各厂各转移基线的已发布多状态模型。"""
from dataclasses import dataclass

from .transition_records import TransitionGraph
from .transition_baseline import publish_baselines


@dataclass(frozen=True)
class TransitionModel:
    """已发布的分层 Cox 转移模型。

    ``tables`` 为 ``((edge_index, plant), ((time, log_hazard_increment), ...))``
    元组；状态概率传播见 :mod:`hazardterrace.transition_predict`。
    """
    graph: TransitionGraph
    coefficients: tuple
    method: str
    strength: float
    plants: tuple
    tables: tuple

    def __post_init__(self):
        if self.method not in ('efron', 'breslow'):
            raise ValueError('unknown tie rule')
        if len(self.coefficients) != self.graph.edge_count:
            raise ValueError('coefficient/graph edge mismatch')
        dimension = len(self.coefficients[0]) if self.coefficients else 0
        if any(len(beta) != dimension for beta in self.coefficients):
            raise ValueError('mixed coefficient dimension')
        index = {}
        for key, increments in self.tables:
            edge_index, plant = key
            if not (0 <= edge_index < self.graph.edge_count):
                raise ValueError('baseline edge index out of range')
            if plant not in self.plants:
                raise ValueError('baseline plant not declared')
            times = [t for t, _ in increments]
            if any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError('baseline steps must be strictly ordered')
            index[(edge_index, plant)] = {t: h for t, h in increments}
        if len(index) != len(self.tables):
            raise ValueError('duplicate baseline table')
        object.__setattr__(self, '_index', index)

    @property
    def dimension(self):
        return len(self.coefficients[0]) if self.coefficients else 0

    def baseline(self, edge, plant):
        """返回某条边（``(source, target)`` 或下标）在某厂的步点元组。"""
        edge_index = self.graph.edge_index[edge] if isinstance(edge, tuple) else edge
        return self._pairs(edge_index, plant)

    def _pairs(self, edge_index, plant):
        for key, increments in self.tables:
            if key == (edge_index, plant):
                return increments
        raise ValueError('unknown plant or transition baseline')

    def log_risk_at(self, edge_index, plant, time, eta):
        """查询协变量在某时点对某转移的对数风险增量；无步点返回 ``None``。"""
        table = self._index.get((edge_index, plant))
        if not table or time not in table:
            return None
        return table[time] + eta

    # ---- 与单结局 Model.survival 对齐的模型内查询方法 ----
    def probabilities(self, query):
        """单个查询的状态概率向量序列（与 ``query.times`` 同序）。"""
        from .transition_predict import propagate
        return propagate(self, query)

    def forecast(self, query):
        """单个查询的富 :class:`~hazardterrace.transition_predict.TransitionForecast`。"""
        from .transition_predict import forecast as _forecast
        return _forecast(self, query)

    def predict(self, queries):
        """批量查询，返回 ``{key: 状态概率向量元组}``。"""
        from .transition_predict import predict_transitions
        return predict_transitions(self, queries)

    def forecast_batch(self, queries):
        """批量富结果映射 ``{key: TransitionForecast}``。"""
        from .transition_predict import forecast_batch as _forecast_batch
        return _forecast_batch(self, queries)


def _by_plant_from_data(data):
    """从集中队列或各厂分片序列构造 ``{plant: segments}``。"""
    if isinstance(data, dict):
        return {plant: tuple(rows) for plant, rows in data.items()}
    # 单个 PlantShard。
    if hasattr(data, 'plant') and hasattr(data, 'segments') and not hasattr(
            data, 'plants'):
        data = (data,)
    # PlantShard 序列或 TransitionCohort
    if hasattr(data, 'by_plant') and not hasattr(data, 'plant'):
        return data.by_plant()
    result = {}
    for item in data:
        plant = item.plant if hasattr(item, 'plant') else item[0]
        rows = item.segments if hasattr(item, 'segments') else item[1]
        result.setdefault(plant, []).extend(rows)
    return {plant: tuple(sorted(rows, key=lambda s: (
        s.start, s.stop, s.device, s.state, s.to_state or '')))
        for plant, rows in sorted(result.items())}


def publish_transitions(data, fit, method=None):
    """用拟合结果发布各厂各转移基线，构造 :class:`TransitionModel`。

    ``data`` 可以是集中的 :class:`TransitionCohort`，也可以是各厂
    ``PlantShard`` 序列——两种来源产出的基线逐点一致。
    """
    if method is not None and method != fit.method:
        raise ValueError('publication tie rule differs from fitted objective')
    method = fit.method
    graph = fit.graph
    by_plant = _by_plant_from_data(data)
    plants = tuple(sorted(by_plant))
    if not plants:
        raise ValueError('no plant data to publish')
    tables = publish_baselines(by_plant, graph, fit.coefficients, method)
    return TransitionModel(graph, tuple(tuple(b) for b in fit.coefficients),
                           method, fit.strength, plants, tables)
