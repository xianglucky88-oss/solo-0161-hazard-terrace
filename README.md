# solo-0161-hazard-terrace

A stratified proportional-hazards library for right-censored, delayed-entry observations. It estimates a shared coefficient vector using Efron or Breslow tied-event likelihood, then publishes stratum-specific baseline hazards and predicts conditional survival.

使用 Python 3.11.2 与标准库。 在仓库根目录可直接导入 `hazardterrace`。

```sh
python3 -B -m hazardterrace
```

## 可运行工作流

- `analytic score`：解析梯度与有限差分一致
- `efron and breslow`：两种并列估计均收敛并有独立轨迹
- `conditional predictions`：按入组时刻条件化的分层曲线
- `reordered cohort`：交错输入重组后拟合结果一致
- `residual score closure`：事件残差汇总与未惩罚梯度一致
- `standard errors`：返回可识别系数的标准误
- `model round trip`：序列化后恢复同一基线及参数
- `concordance`：使用可比较的随访对象形成排序一致性
- `censoring survival`：每层输出删失生存阶跃
- `observed/expected`：返回可比较的观察和期望结果
- `cluster scores`：主体分数合计等于未惩罚分数
- `robust uncertainty`：以主体为聚类单位给出稳健协方差
- `transition probabilities`：多厂分段随访联合拟合分层 Cox 转移模型，输出运行/停机/报废概率，并自检分片与集中一致性

## 多状态分层 Cox 转移模型

设备状态为 `running`（运行）、`down`（停机）、`scrapped`（报废，吸收态），
默认转移图包含 `running→down`、`down→running`（停机恢复）、
`running→scrapped`、`down→scrapped`。状态标签与查询入参接受
`运行/停机/报废` 等中英文别名；转移图也可完全由分段随访自动推导。

每条 `TransitionSegment` 是设备在单一状态下的一段 `[start, stop)` 随访：
末端发生转移时记录 `to_state`，否则为右删失。拟合时每条转移只使用
**同厂、处于出发状态且仍在随访** 的分段风险暴露，系数按转移分别估计、
在各厂分层间共享；各转移系数与其跨转移共同均值的平方偏差按给定强度
`strength` 计入惩罚（`0.5*strength*Σ_k,j(β_kj-μ_j)²`，梯度与信息块
解析给出，强度也可用 `penalty`/`shrinkage`/`lam` 别名传入）。

批量查询从设备当前 `state`、`origin` 时点与协变量出发，给定若干目标时点
`times`：在全部基线步点构成的时间网格上逐时点同步更新，每个时点最多
转移一次；离开当前状态的概率沿用单结局 Cox 对合计风险的解释
`1-exp(-Σ_k r_k)`，各去向按 `r_k=exp(h_k+β_k·x)` 成正比分配。单吸收
转移特例下结果与既有 `conditional_survival` 逐位一致。

```python
from hazardterrace import (
    transition_example, equipment_graph, fit_transitions,
    publish_transitions, TransitionQuery, predict_transitions)

cohort = transition_example()                 # mill/yard 两厂、29 段随访
graph = equipment_graph()
fit = fit_transitions(cohort, graph=graph, strength=0.75)
model = publish_transitions(cohort, fit)
queries = [TransitionQuery('device-1', 'mill', 'running',
                          (0.8, 0.5), 0.0, (3, 6, 9, 12))]
probabilities = predict_transitions(model, queries)
# {'device-1': ((P_running, P_down, P_scrapped) at t=3, ...)}
```

各厂随访明细留在本厂时，使用 `PlantShard` / `split_by_plant` 与
`fit_plants`：每厂只上报各转移边的 Cox 贡献统计量（损失/梯度/信息），
协调端按与集中路径相同的顺序归约并叠加全局惩罚，系数、基线与状态概率
与集中计算逐位一致（工作流中断言最大差异为 `0.0`）。

```python
from hazardterrace import transition_shards, fit_plants, publish_transitions
shards = transition_shards()                 # 每厂一个 PlantShard，明细不出厂
distributed = fit_plants(shards, graph=graph, strength=0.75)
shard_model = publish_transitions(shards, distributed)
```

其他入口：`hazardterrace.transitions`（完整公共面与别名）、
`hazardterrace.multistate`（别名模块）、`TransitionCox` 流式门面与
`fit_and_predict`；模型可用 `dumps_transition_model` /
`loads_transition_model` 做 JSON 往返。测试见 `tests/test_transitions.py`
（`python3 -B -m unittest discover -s tests`，29 项，含模拟参数回收与
CLI 工作流端到端检查）。

## 库入口

单结局生存：`Observation`, `Cohort`, `evaluate`, `fit`, `publish`, `Query`, `predict`.

多状态转移：`TransitionSegment`, `TransitionCohort`, `TransitionGraph`,
`equipment_graph`, `fit_transitions`, `publish_transitions`,
`TransitionModel`, `TransitionQuery`, `predict_transitions`,
`PlantShard`, `split_by_plant`, `fit_plants`, `TransitionCox`
（完整面见 `hazardterrace.transitions`）。

命令末尾可加单个工作流名称，例如：

```sh
python3 -B -m hazardterrace 'transition probabilities'
python3 -B -m hazardterrace.transitions
```

构建使用 `python3 -m compileall -q hazardterrace`。转移模型测试使用
`python3 -B -m unittest discover -s tests`；既有 12 个公开工作流与新转移
工作流均可离线运行。
