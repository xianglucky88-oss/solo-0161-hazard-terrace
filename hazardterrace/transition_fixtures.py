"""Hazard Terrace 多厂分段随访的确定性公开样例。

数据覆盖 mill / yard 两个工厂分层、运行/停机/报废三状态与全部四条转移，
包含并列事件、延迟入组、删失分段以及“停机后恢复、再次停机”的多段历史。
所有协变量为二维 ``(load, vibration)``。
"""
from .transition_records import TransitionSegment as S
from .transition_records import TransitionCohort, equipment_graph
from .plant_shards import split_by_plant
from .transition_predict import TransitionQuery


def transition_segments():
    """返回 29 段、17 台设备的分段随访（按设备与时间手写，无随机数）。"""
    return (
        # ---- mill 厂 ----
        S('m1', 'mill', 0, 3, 'running', (1.0, 0.4), 'down'),
        S('m1', 'mill', 3, 7, 'down', (1.0, 0.4), 'running'),
        S('m1', 'mill', 7, 11, 'running', (1.0, 0.4)),
        S('m2', 'mill', 0, 2, 'running', (0.3, 1.1), 'down'),
        S('m2', 'mill', 2, 6, 'down', (0.3, 1.1), 'scrapped'),
        S('m3', 'mill', 1, 5, 'running', (0.7, 0.2), 'scrapped'),
        S('m4', 'mill', 0, 4, 'running', (1.4, -0.2), 'down'),
        S('m4', 'mill', 4, 8, 'down', (1.4, -0.2)),
        S('m5', 'mill', 0, 3, 'running', (0.1, 0.0)),
        S('m6', 'mill', 2, 6, 'running', (0.9, 0.8), 'down'),
        S('m6', 'mill', 6, 9, 'down', (0.9, 0.8), 'running'),
        S('m6', 'mill', 9, 12, 'running', (0.9, 0.8)),
        S('m7', 'mill', 0, 2, 'down', (0.5, 0.6), 'running'),
        S('m7', 'mill', 2, 5, 'running', (0.5, 0.6), 'down'),
        S('m7', 'mill', 5, 8, 'down', (0.5, 0.6), 'scrapped'),
        # ---- yard 厂 ----
        S('y1', 'yard', 0, 2, 'running', (0.6, 0.9), 'down'),
        S('y2', 'yard', 0, 2, 'running', (1.2, 0.3), 'scrapped'),
        S('y3', 'yard', 0, 5, 'running', (0.2, 0.5), 'down'),
        S('y4', 'yard', 1, 5, 'running', (0.8, 0.1), 'down'),
        S('y5', 'yard', 0, 4, 'down', (0.4, 0.7), 'running'),
        S('y5', 'yard', 4, 9, 'running', (0.4, 0.7)),
        S('y6', 'yard', 0, 7, 'running', (1.1, 1.0), 'scrapped'),
        S('y7', 'yard', 2, 6, 'down', (0.3, 0.2), 'scrapped'),
        S('y8', 'yard', 0, 3, 'running', (0.0, 0.8), 'down'),
        S('y8', 'yard', 3, 6, 'down', (0.0, 0.8), 'running'),
        S('y8', 'yard', 6, 10, 'running', (0.0, 0.8), 'down'),
        S('y8', 'yard', 10, 12, 'down', (0.0, 0.8)),
        S('y9', 'yard', 0, 12, 'running', (0.2, 0.0)),
        S('y10', 'yard', 0, 5, 'down', (0.6, -0.5)),
    )


def transition_example():
    """公开的多厂分段随访队列。"""
    return TransitionCohort(transition_segments())


def transition_graph():
    return equipment_graph()


def transition_shards():
    """按厂持有的两个分片。"""
    return split_by_plant(transition_example())


def transition_queries():
    """覆盖正常起点、停机起点、中文别名与乱序目标时点的批量查询。"""
    return (
        TransitionQuery('mill-running-deadlines', 'mill', 'running',
                        (0.8, 0.5), 0.0, (2, 5, 8, 12)),
        TransitionQuery('yard-down-recovery', 'yard', 'down',
                        (0.5, 0.7), 3.0, (6, 9, 12)),
        TransitionQuery('chinese-state-alias', 'mill', '运行',
                        (1.0, 0.4), 7.0, (8, 11)),
        TransitionQuery('unsorted-times', 'yard', 'running',
                        (0.2, 0.5), 0.0, (12, 5, 2)),
    )
