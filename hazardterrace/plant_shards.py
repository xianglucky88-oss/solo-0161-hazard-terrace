"""各厂分段随访的分片持有与汇总拟合。

每个工厂（分层总体）持有自己的 :class:`PlantShard`，原始分段随访不离开
工厂；拟合时各厂只计算本厂、各转移边的 Cox 贡献
（:class:`EdgeContribution`：损失、梯度、观测信息与事件计数，属于充分
统计量而非随访明细）。协调端按工厂键排序后调用与集中路径完全相同的
:func:`assemble_with_penalty` 归约，因此分片拟合的系数、基线与状态概率
和集中计算一致。
"""
from dataclasses import dataclass

from .transition_records import (
    TransitionSegment, segment_sort_key, graph_from_segments)
from .transition_objective import (
    plant_edge_contribution, assemble_with_penalty, unflatten_coefficients,
    resolve_strength)
from .transition_training import train_transition


@dataclass(frozen=True)
class PlantShard:
    """一个工厂留存的分段随访分片。"""
    plant: str
    segments: tuple

    def __post_init__(self):
        if not isinstance(self.plant, str) or not self.plant:
            raise ValueError('invalid plant id')
        segments = tuple(self.segments)
        if not segments:
            raise ValueError('empty plant shard')
        if any(not isinstance(seg, TransitionSegment) for seg in segments):
            raise ValueError('shard expects TransitionSegment rows')
        if any(seg.plant != self.plant for seg in segments):
            raise ValueError('segment plant mismatch with shard')
        object.__setattr__(
            self, 'segments',
            tuple(sorted(segments, key=segment_sort_key)))

    @property
    def dimension(self):
        return len(self.segments[0].features)

    def edge_contributions(self, coefs, graph, method='efron'):
        """本厂在给定系数下对图中每条边的 Cox 贡献（不含全局惩罚）。"""
        return tuple(
            plant_edge_contribution(
                self.segments, graph.edges[k], coefs[k], method)
            for k in range(graph.edge_count))

    def summary(self, coefs, graph, method='efron'):
        """产出可上报协调端的工厂汇总（仅统计量，不含随访明细）。"""
        return PlantSummary(
            self.plant, self.edge_contributions(coefs, graph, method))


@dataclass(frozen=True)
class PlantSummary:
    """工厂上报的每边贡献汇总。"""
    plant: str
    edge_contributions: tuple


def split_by_plant(data):
    """把集中队列或分段序列按工厂拆成 :class:`PlantShard`（按厂名排序）。"""
    if hasattr(data, 'segments') and hasattr(data, 'plants'):
        segments = data.segments
    else:
        segments = tuple(data)
    grouped = {}
    for seg in segments:
        grouped.setdefault(seg.plant, []).append(seg)
    return tuple(PlantShard(plant, rows) for plant, rows in sorted(grouped.items()))


def sharded_plant_contributions(shards, coefs, graph, method='efron'):
    """按确定性工厂顺序计算各厂每边贡献。"""
    ordered = tuple(sorted(shards, key=lambda shard: shard.plant))
    return tuple(shard.edge_contributions(coefs, graph, method)
                 for shard in ordered)


def evaluate_shards(shards, theta, graph, strength=0.5, method='efron'):
    """分片目标评估：各厂本地计算贡献，协调端归约并加全局惩罚。"""
    shards = tuple(shards)
    dimension = shards[0].dimension if shards else graph and 0
    if any(shard.dimension != dimension for shard in shards):
        raise ValueError('mixed covariate dimension across plants')
    coefs = unflatten_coefficients(tuple(theta), graph.edge_count, dimension)
    plant_contributions = sharded_plant_contributions(
        shards, coefs, graph, method)
    return assemble_with_penalty(
        plant_contributions, graph, coefs, strength)


def aggregate_summaries(summaries, theta, graph, strength=0.5):
    """仅用各厂上报的 :class:`PlantSummary` 汇总目标（协调端视角）。"""
    summaries = tuple(sorted(summaries, key=lambda item: item.plant))
    if not summaries:
        raise ValueError('no plant summaries')
    dimension = len(theta) // graph.edge_count
    coefs = unflatten_coefficients(tuple(theta), graph.edge_count, dimension)
    plant_contributions = tuple(summary.edge_contributions
                                for summary in summaries)
    return assemble_with_penalty(
        plant_contributions, graph, coefs, strength)


def fit_plants(shards, initial=None, graph=None, strength=None,
               method='efron', max_iter=100, tolerance=1e-9, **kwargs):
    """各厂明细留厂、汇总参与联合拟合，返回与集中拟合同构的结果。

    惩罚强度参数同 :func:`fit_transitions`，支持 ``penalty`` 等别名。
    """
    strength = resolve_strength(strength, kwargs)
    if isinstance(shards, PlantShard):
        shards = (shards,)
    shards = tuple(shards)
    if not shards:
        raise ValueError('no plant shards')
    if method not in ('efron', 'breslow'):
        raise ValueError('unknown tie rule')
    dimension = shards[0].dimension
    if any(shard.dimension != dimension for shard in shards):
        raise ValueError('mixed covariate dimension across plants')
    all_segments = tuple(seg for shard in shards for seg in shard.segments)
    if graph is None:
        graph = graph_from_segments(all_segments)

    def evaluate(theta):
        return evaluate_shards(shards, theta, graph, strength, method)

    return train_transition(
        evaluate, graph, dimension, strength, method,
        initial=initial, max_iter=max_iter, tolerance=tolerance)


def fit_plant_summaries(shards, initial=None, graph=None, strength=None,
                        method='efron', max_iter=100, tolerance=1e-9, **kwargs):
    """通过“工厂汇总消息”边界拟合（每轮协调端下发系数，各厂回报贡献）。

    与 :func:`fit_plants` 数学等价，但显式经过 :class:`PlantSummary` 消息：
    每轮评估时各厂用当前系数重新计算本厂贡献汇总，协调端仅聚合统计量。
    """
    strength = resolve_strength(strength, kwargs)
    if isinstance(shards, PlantShard):
        shards = (shards,)
    shards = tuple(shards)
    if not shards:
        raise ValueError('no plant shards')
    if method not in ('efron', 'breslow'):
        raise ValueError('unknown tie rule')
    dimension = shards[0].dimension
    if any(shard.dimension != dimension for shard in shards):
        raise ValueError('mixed covariate dimension across plants')
    ordered = tuple(sorted(shards, key=lambda shard: shard.plant))
    all_segments = tuple(seg for shard in ordered for seg in shard.segments)
    if graph is None:
        graph = graph_from_segments(all_segments)

    def evaluate(theta):
        coefs = unflatten_coefficients(tuple(theta), graph.edge_count, dimension)
        summaries = tuple(shard.summary(coefs, graph, method)
                          for shard in ordered)
        return aggregate_summaries(summaries, theta, graph, strength)

    return train_transition(
        evaluate, graph, dimension, strength, method,
        initial=initial, max_iter=max_iter, tolerance=tolerance)
