"""面向批量值班查询的流式高层 API。

``TransitionCox`` 把“拟合 -> 发布基线 -> 批量状态概率”串成一条路径，
内部仍全部走同一套分层 Cox 转移目标与传播规则，因此与函数式入口、
各厂分片入口结果一致。
"""
from .transition_training import fit_transitions
from .transition_model import publish_transitions
from .transition_predict import predict_transitions, forecast_batch, forecast


class TransitionCox:
    """分层 Cox 转移模型的拟合/查询门面。

    用法::

        runner = TransitionCox(graph=equipment_graph(), strength=0.75)
        runner.fit(cohort)
        probabilities = runner.predict(queries)
    """

    def __init__(self, graph=None, strength=0.5, method='efron',
                 max_iter=100, tolerance=1e-9, **extra):
        self.graph = graph
        self.strength = strength
        self.method = method
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.extra = extra
        self.fit_result = None
        self.model = None

    def fit(self, data, initial=None):
        """在集中队列或分段可迭代对象上拟合并发布模型。"""
        self.fit_result = fit_transitions(
            data, initial=initial, graph=self.graph,
            strength=self.strength, method=self.method,
            max_iter=self.max_iter, tolerance=self.tolerance, **self.extra)
        self.model = publish_transitions(data, self.fit_result)
        if self.graph is None:
            self.graph = self.fit_result.graph
        return self

    def fit_plants(self, shards, initial=None):
        """从各厂分片拟合（明细留厂）并发布模型。"""
        from .plant_shards import fit_plants as _fit_plants
        self.fit_result = _fit_plants(
            shards, initial=initial, graph=self.graph,
            strength=self.strength, method=self.method,
            max_iter=self.max_iter, tolerance=self.tolerance, **self.extra)
        self.model = publish_transitions(shards, self.fit_result)
        if self.graph is None:
            self.graph = self.fit_result.graph
        return self

    def predict(self, queries):
        """批量查询，返回 ``{key: 概率向量元组}``。"""
        self._require_model()
        return predict_transitions(self.model, queries)

    def forecasts(self, queries):
        """批量富结果 :class:`TransitionForecast` 映射。"""
        self._require_model()
        return forecast_batch(self.model, queries)

    def forecast(self, query):
        """单个查询的富结果。"""
        self._require_model()
        return forecast(self.model, query)

    def _require_model(self):
        if self.model is None:
            raise RuntimeError('TransitionCox has not been fitted')


def fit_and_predict(data, queries, graph=None, strength=0.5, method='efron',
                    plants=None):
    """一步完成集中拟合、发布与批量查询。

    若提供 ``plants``（各厂分片序列），则走分片一致性路径。
    """
    runner = TransitionCox(graph=graph, strength=strength, method=method)
    if plants is not None:
        runner.fit_plants(plants)
    else:
        runner.fit(data)
    return runner.predict(queries), runner
