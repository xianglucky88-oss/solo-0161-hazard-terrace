"""分段多状态随访记录与转移图。

设备状态使用任意稳定字符串标识；Hazard Terrace 的设备场景约定三个标准状态
``running``（运行）、``down``（停机）、``scrapped``（报废），并接受常见中英文
别名。每条 ``TransitionSegment`` 是设备在某个状态下的一段随访区间
``[start, stop)``：区间结束时若发生转移则记录 ``to_state``，否则为右删失。
同一设备的相邻分段不得重叠，首尾相接的分段必须满足状态连续性。
"""
from dataclasses import dataclass
from math import isfinite

RUNNING = 'running'
DOWN = 'down'
SCRAPPED = 'scrapped'

#: 状态别名 -> 规范英文状态名（查询入参与中文样例使用）。
STATE_ALIASES = {
    'running': RUNNING, 'run': RUNNING, 'operating': RUNNING,
    'operational': RUNNING, 'in_service': RUNNING, 'up': RUNNING,
    'on': RUNNING, 'r': RUNNING, 'R': RUNNING,
    '运行': RUNNING, '运行中': RUNNING, '运转': RUNNING, '正常运行': RUNNING,
    'down': DOWN, 'stopped': DOWN, 'stop': DOWN, 'stopping': DOWN,
    'failed': DOWN, 'failure': DOWN, 'fault': DOWN, 'off': DOWN,
    'd': DOWN, 'D': DOWN,
    '停机': DOWN, '停机中': DOWN, '停止': DOWN, '故障': DOWN, '故障停机': DOWN,
    'scrapped': SCRAPPED, 'scrap': SCRAPPED, 'scraped': SCRAPPED,
    'retired': SCRAPPED, 'retirement': SCRAPPED, 'decommissioned': SCRAPPED,
    'condemned': SCRAPPED, 'discarded': SCRAPPED, 's': SCRAPPED, 'S': SCRAPPED,
    '报废': SCRAPPED, '报废处理': SCRAPPED, '退役': SCRAPPED,
}


def canonical_state(value):
    """把状态别名归一到规范名称；未知标签原样返回（模型按数据驱动）。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('invalid state')
    key = value.strip()
    if key in STATE_ALIASES:
        return STATE_ALIASES[key]
    lowered = key.lower()
    return STATE_ALIASES.get(lowered, key)


def segment_sort_key(seg):
    """确定性的分段排序键，保证集中与各厂分片归约顺序一致。"""
    return (seg.plant, seg.start, seg.stop, seg.device, seg.state,
            seg.to_state or '')


@dataclass(frozen=True)
class TransitionSegment:
    """设备在单一状态下的一段随访。

    ``to_state is None`` 表示该段在 ``stop`` 处仍处于 ``state``（右删失）；
    否则表示在 ``stop`` 时刻由 ``state`` 转移到 ``to_state``。
    """
    device: str
    plant: str
    start: float
    stop: float
    state: str
    features: tuple[float, ...]
    to_state: str | None = None

    def __post_init__(self):
        object.__setattr__(self, 'features', tuple(self.features))
        if not isinstance(self.device, str) or not self.device:
            raise ValueError('invalid device id')
        if not isinstance(self.plant, str) or not self.plant:
            raise ValueError('invalid plant stratum')
        if not isinstance(self.state, str) or not self.state.strip():
            raise ValueError('invalid departure state')
        if self.to_state is not None and (
                not isinstance(self.to_state, str) or not self.to_state.strip()):
            raise ValueError('invalid destination state')
        if not all(map(isfinite, (self.start, self.stop))):
            raise ValueError('invalid follow-up interval')
        if self.start >= self.stop:
            raise ValueError('follow-up interval must satisfy start < stop')
        if not self.features or not all(map(isfinite, self.features)):
            raise ValueError('invalid covariates')
        if self.to_state is not None and self.to_state == self.state:
            raise ValueError('self transition is not allowed')

    @property
    def event(self):
        """该分段末端是否发生状态转移。"""
        return self.to_state is not None

    def matches(self, edge):
        source, target = edge
        return self.state == source and self.to_state == target

    def canonicalized(self):
        """返回状态标签经别名归一后的新分段。"""
        return TransitionSegment(
            self.device, self.plant, self.start, self.stop,
            canonical_state(self.state), self.features,
            None if self.to_state is None else canonical_state(self.to_state))


@dataclass(frozen=True)
class TransitionGraph:
    """有向状态转移图：状态集合与允许的转移边（出发状态, 到达状态）。"""
    states: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]

    def __post_init__(self):
        states = tuple(dict.fromkeys(self.states))
        if not states:
            raise ValueError('empty state graph')
        object.__setattr__(self, 'states', states)
        edges = tuple(self.edges)
        seen = set()
        for edge in edges:
            if len(edge) != 2 or not all(isinstance(x, str) and x for x in edge):
                raise ValueError('invalid transition edge')
            source, target = edge
            if source not in states or target not in states:
                raise ValueError('transition endpoint outside graph states')
            if source == target:
                raise ValueError('self transition is not allowed')
            if edge in seen:
                raise ValueError('duplicate transition edge')
            seen.add(edge)
        object.__setattr__(self, 'edges', edges)

    @property
    def state_count(self):
        return len(self.states)

    @property
    def edge_count(self):
        return len(self.edges)

    @property
    def state_index(self):
        return {state: i for i, state in enumerate(self.states)}

    @property
    def edge_index(self):
        return {edge: i for i, edge in enumerate(self.edges)}

    def outgoing(self, state):
        """从 ``state`` 出发的边的下标，按图中边顺序。"""
        return tuple(i for i, (source, _) in enumerate(self.edges)
                      if source == state)

    def incoming(self, state):
        return tuple(i for i, (_, target) in enumerate(self.edges)
                     if target == state)

    def resolve_state(self, value):
        """把查询状态（含别名）解析为图内规范状态；无法识别则报错。"""
        for candidate in (value, canonical_state(value)):
            if candidate in self.state_index:
                return candidate
        raise ValueError('unknown state: %r' % (value,))


def equipment_graph():
    """Hazard Terrace 设备三状态图：运行/停机/报废及四条转移。"""
    return TransitionGraph(
        (RUNNING, DOWN, SCRAPPED),
        ((RUNNING, DOWN), (DOWN, RUNNING),
         (RUNNING, SCRAPPED), (DOWN, SCRAPPED)))


def equipment_graph_zh():
    """中文标签的同一设备转移图。"""
    return TransitionGraph(
        ('运行', '停机', '报废'),
        (('运行', '停机'), ('停机', '运行'),
         ('运行', '报废'), ('停机', '报废')))


def graph_from_segments(segments):
    """从分段随访中确定性地推导状态集合与转移边。

    状态按首次出现顺序排列；转移边按字典序排列，保证分片与集中路径一致。
    """
    states = []
    edges = set()
    for seg in sorted(segments, key=segment_sort_key):
        if seg.state not in states:
            states.append(seg.state)
        if seg.to_state is not None:
            if seg.to_state not in states:
                states.append(seg.to_state)
            edges.add((seg.state, seg.to_state))
    ordered_edges = tuple(sorted(edges))
    return TransitionGraph(tuple(states), ordered_edges)


@dataclass(frozen=True)
class TransitionCohort:
    """一组分段随访的不可变集合，附带维度与设备历史校验。"""
    segments: tuple[TransitionSegment, ...]

    def __post_init__(self):
        segments = tuple(self.segments)
        if not segments:
            raise ValueError('empty transition cohort')
        object.__setattr__(self, 'segments',
                           tuple(sorted(segments, key=segment_sort_key)))
        dimension = len(segments[0].features)
        if any(len(seg.features) != dimension for seg in segments):
            raise ValueError('mixed covariate dimension')
        devices = {}
        for seg in self.segments:
            devices.setdefault(seg.device, []).append(seg)
        for device, rows in devices.items():
            ordered = sorted(rows, key=lambda r: (r.start, r.stop))
            for earlier, later in zip(ordered, ordered[1:]):
                if earlier.stop > later.start:
                    raise ValueError('overlapping follow-up segments')
                if (earlier.to_state is not None
                        and earlier.stop == later.start
                        and later.state != earlier.to_state):
                    raise ValueError('discontinuous device state history')

    @property
    def dimension(self):
        return len(self.segments[0].features)

    @property
    def plants(self):
        return tuple(sorted({seg.plant for seg in self.segments}))

    def by_plant(self):
        result = {}
        for seg in self.segments:
            result.setdefault(seg.plant, []).append(seg)
        return {plant: tuple(sorted(rows, key=segment_sort_key))
                for plant, rows in sorted(result.items())}


def as_cohort(data):
    """接受 ``TransitionCohort``、单个分段或分段可迭代对象，统一为队列。"""
    if isinstance(data, TransitionCohort):
        return data
    if isinstance(data, TransitionSegment):
        return TransitionCohort((data,))
    return TransitionCohort(tuple(data))


def resolve_graph_if_needed(cohort, graph):
    """显式图优先，否则从分段随访推导。"""
    return graph if graph is not None else graph_from_segments(cohort.segments)


def coerce_segments(segments, normalize_aliases=False):
    """可选地把状态别名归一为规范英文标签。"""
    segments = tuple(segments)
    if normalize_aliases:
        segments = tuple(seg.canonicalized() for seg in segments)
    return segments
