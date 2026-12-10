"""转移模型的 JSON 序列化与校验（与单结局 model_io 同一标准库风格）。"""
import json
from math import isfinite

from .transition_records import TransitionGraph
from .transition_model import TransitionModel


def dumps_transition_model(model):
    payload = {
        'kind': 'hazardterrace.transition-model',
        'states': list(model.graph.states),
        'edges': [list(edge) for edge in model.graph.edges],
        'coefficients': [list(beta) for beta in model.coefficients],
        'method': model.method,
        'strength': model.strength,
        'plants': list(model.plants),
        'tables': [[list(key), [[t, h] for t, h in increments]]
                   for key, increments in model.tables],
    }
    return json.dumps(payload, allow_nan=False)


def loads_transition_model(data):
    obj = json.loads(data)
    if obj.get('kind') != 'hazardterrace.transition-model':
        raise ValueError('not a transition model')
    states = tuple(obj['states'])
    edges = tuple((a, b) for a, b in obj['edges'])
    graph = TransitionGraph(states, edges)
    coefficients = tuple(tuple(map(float, beta)) for beta in obj['coefficients'])
    method = obj['method']
    strength = float(obj['strength'])
    plants = tuple(obj['plants'])
    if method not in ('efron', 'breslow') or strength < 0 or not isfinite(strength):
        raise ValueError('invalid transition model parameters')
    if len(coefficients) != graph.edge_count:
        raise ValueError('coefficient/graph mismatch')
    dimension = len(coefficients[0]) if coefficients else 0
    if any(len(b) != dimension or not all(map(isfinite, b)) for b in coefficients):
        raise ValueError('invalid coefficients')
    tables = []
    seen = set()
    for key, increments in obj['tables']:
        edge_index, plant = key[0], key[1]
        if not isinstance(plant, str) or plant not in plants:
            raise ValueError('invalid baseline plant')
        if not isinstance(edge_index, int) or not (0 <= edge_index < graph.edge_count):
            raise ValueError('invalid baseline edge')
        if (edge_index, plant) in seen:
            raise ValueError('duplicate baseline table')
        seen.add((edge_index, plant))
        pairs = tuple((float(t), float(h)) for t, h in increments)
        if any(not isfinite(t) or not isfinite(h) for t, h in pairs):
            raise ValueError('invalid baseline step')
        times = [t for t, _ in pairs]
        if any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError('baseline steps must be strictly ordered')
        tables.append(((edge_index, plant), pairs))
    return TransitionModel(graph, coefficients, method, strength,
                          plants, tuple(tables))


# 与既有 model_io 命名保持一致的短别名。
dumps = dumps_transition_model
loads = loads_transition_model
