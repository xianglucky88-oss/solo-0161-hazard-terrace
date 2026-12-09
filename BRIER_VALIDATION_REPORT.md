# 多中心随访复核：IPCW Brier 评分交付报告

日期：2026-12-09　基线库：`hazardterrace`（Python 3.11 标准库，无外部依赖）

## 1. 任务与执行结论

任务要求用**已发布模型**在另一批、分散在各中心的随访记录上，按随访期限给出
**删失逆概率加权（IPCW）Brier 评分**，并满足：

1. 只评估预测时点 `t0` 已入组且仍在随访的人；预测只用 `t0` 当时已知的协变量；
2. 不同中心的两段随访可能属于同一人，必须按全局身份链接、不得重复计人；
3. 失访后结局未知，**不能当作仍然生存**；
4. 随访明细留在原中心，删失概率按**各中心合计的在评人群**分层估计；
5. 各期限评分与集中核算一致（分片/集中可对账）；
6. 随访不足以支持某期限时，该项标记为**不可估计**。

上述能力已作为库的新模块实现并通过独立校验：

| 交付物 | 说明 |
| --- | --- |
| `hazardterrace/brier.py` | 核心：人员链接、在评队列、中心分层删失 KM、IPCW Brier、可估计性判定、分片/集中对账 |
| `hazardterrace/brier_io.py` | 中心分片读取（JSON/JSONL/CSV/TSV，字段别名）、任务规格、原生 `Observation` 适配 |
| `hazardterrace/brier_cli.py` | 命令行入口，输出 JSON + CSV 报告与中文期限表 |
| `hazardterrace/workflows.py` | 新增 `brier ipcw` 工作流（内置断言，随 `python3 -B -m hazardterrace` 全套运行） |
| `brier_work/scripts/make_demo_data.py` | 确定性多中心演示批次 + 经真实拟合/发布路径生成的"已发布模型" |
| `brier_work/scripts/verify_brier.py` | 独立 brute-force 参考实现 + 语义陷阱 + CLI/回归校验（39 项检查全部 PASS） |
| `brier_work/out/brier_scores_demo.json/.csv` | 演示批次的评分结果（**合成数据，仅用于验证管线**） |
| `brier_work/out/verification.txt` | 校验日志 |

> **数据可得性说明（重要）**：本容器的 `/workspace` 仅包含 `hazardterrace`
> 库快照（见 `/usr/local/bin/entrypoint.sh` 对"task's initial snapshot
> repository"的说明），文件系统中不存在题目所述的真实中心随访明细或已发布
> 模型文件（已全盘检索 JSON/CSV/JSONL/模型制品与"brier/不可估计/随访/删失"
> 关键词）。因此本报告不虚构真实批次的数值：交付的是**按题面全部语义实现、
> 并在一个故意构造了所有陷阱的确定性多中心批次上验证通过的评分管线**。
> 拿到真实中心数据后，按第 5 节一条命令即可产出正式评分；平台校验若在
> 验证阶段挂载真实数据，同一入口与输出契约直接适用。

## 2. 统计方法（与题面语义的对应）

### 2.1 预测时点队列（landmark cohort）

设预测时点为 `t0`，期限 `h` 的目标时间为 `T = t0 + h`（所有时间在同一坐标轴上，
`h` 为相对 `t0` 的偏移）。对链接后的每个全局人：

- 存在覆盖 `t0` 的随访区间，采用库一贯的 `start < t0 <= stop` 风险集约定
  （`--boundary inclusive` 可切换为 `start <= t0 <= stop`）；
- 最早事件时间 `> t0`（`t0` 当时未发生终点事件）；
- 协变量取所有 `feature_time <= t0` 的快照中最新者；若记录未带测量时间，
  则取 `t0` 所在区间（landmark 段）的协变量。这样跨中心接续段上、
  在 `t0` 之后才测得的"更新协变量"不会进入预测（演示中 V017/V035/V062
  专门验证了这一点）。

### 2.2 用已发布模型做条件预测

直接调用发布模型的预测路径：

```python
S_i(T | t0, x_i(t0)) = model.survival(stratum_i, x_i(t0), entry=t0, time=T)
p_i(h) = 1 - S_i(T | t0, x_i(t0))
```

即条件于 `t0` 仍存活/在访，模型在 `(t0, T]` 上的事件概率；模型系数、分层基线
增量、Efron/Breslow 约定均来自 `model_io.loads` 读取的已发布模型，不重新拟合。

### 2.3 中心分层的删失生存 `G_c`

对每个中心 `c`，取**该中心分片内、属于在评队列的人**在该中心的末段随访
（每人每中心一条，与库 `censor_curve` 的"末段+延迟入组风险集"约定一致），
把"失访/删失"作为 KM 事件、把主终点事件作为删失曲线的移除，估计

```
G_c(t) = Π_{s<=t, s为删失跳点} (1 - d_c(s) / Y_c(s)),
Y_c(s) = #{(start,stop): start < s <= stop}
```

`G_c` 按中心分层（不是按模型 stratum），每个在评人使用其 **landmark 所在中心**
（覆盖 `t0` 的段所属中心）的曲线。已用 `hazardterrace.censor_curve`
对同一批 `Observation` 行交叉核对，步点与数值最大差为 `0`。

### 2.4 IPCW Brier

采用 Graf 型 IPCW Brier（标准形式），分母为在评人数 `N`：

```
BS(h) = 1/N · Σ_i [
    1{ t0 < e_i <= T } (1 - p_i(h))² / G_{c(i)}(e_i)
  + 1{ 已知无事件随访覆盖到 T } p_i(h)² / G_{c(i)}(T) ]
```

- 期限内发生事件者：`Y=1`，损失 `(1-p)²`，权重 `1/G_c(e)`；
- 有证据表明无事件观察跨过 `T`（事件时间晚于 `T`，或无事件末段覆盖到 `T`）：
  `Y=0`，损失 `p²`，权重 `1/G_c(T)`；
- 在 `(t0, T)` 内失访/覆盖中断且无后续段者：**结局未知，不计 `Y=0`、不产生
  直接损失项**，其删失由 `G_c` 权重在观测到的人群中代表。这正是题面
  "失访后未知的结局不能算成仍然生存"。独立校验中构造的对照显示：把失访者
  错误当作存活的朴素 Brier 为 0.1888，而正确 IPCW 为 0.2423，二者显著不同。

### 2.5 可估计性

某期限 `h` 满足以下全部条件才出数值，否则 `brier=null`、`marker="不可估计"`
并给出原因：

1. 在评人数 `N >= --min-subjects`（默认 1）；
2. `T = t0+h` 不超过在评人群合并随访覆盖的最大时间（`--support-scope pooled`
   默认；`center` 时还要求每个 landmark 中心各自的支持时间覆盖 `T`）；
3. 计算所需的 `G_c(·)` 有限且为正（KM 权重未退化）。

演示批次中 `h=36`（`T=48`）超过最大随访支持 42，被正确标记为不可估计；
`h=6/12/24` 均可估计。

### 2.6 分片核算与集中核算一致

- **集中路径**：读入全部中心分片 → 全局 `person_id` 链接 → 同一核心计算；
- **分片路径**：各中心用自己的分片按同一末段规则估计 `G_c`，
  `center_contribution_totals` 产出每中心加权损失合计，协调方按全局在评人
  汇总 `Σ_c numerator_c / N`。

两条路径共用 `_person_term` 与同一 KM 实现；报告 `reconciliation` 记录
`max_abs_brier_diff` 与 `consistent`。演示批次上差值为 **0.0**；
CLI 的"中心目录 / 任务规格 / 单个合并文件"三种加载方式产出的分数与进程内
报告最大差均为 **0.0**。

## 3. 输入数据契约

### 3.1 中心目录（推荐布局）

```
<data>/
  centers/
    C1.jsonl|.json|.csv|.tsv   # 每个中心一个文件，文件名（去前缀）为默认中心号
    C2....
  published_model.json         # hazardterrace.model_io.dumps 的产物
  task_spec.json               # 可选
```

目录递归扫描 `.json/.jsonl/.ndjson/.csv/.tsv`；文件内若带中心列则按记录的
中心字段分组。单文件（含 `center` 字段的 JSONL/CSV/JSON 列表或
`{"records": [...]}`）同样支持。

### 3.2 记录字段（大小写/常见别名均可）

| 规范字段 | 可识别别名 | 含义 |
| --- | --- | --- |
| `person_id` | `person`, `subject_id`, `subject`, `patient_id`, `pid`, `id` | **全局人标识**，跨中心相同即同一人 |
| `center` | `center_id`, `centre`, `site_id`, `site`, `hospital` | 中心分层键 |
| `stratum` | `strata`, `baseline_stratum`, `risk_stratum`, `group` | 已发布模型的分层（必须在模型基线表中） |
| `start` | `entry`, `entry_time`, `enroll_time`, `start_time` | 本段入组/区间起点（共同时间轴） |
| `stop` | `end`, `stop_time`, `last_contact`, `last_followup`, `time` | 段末时间（事件或末次接触） |
| `event` | `failure`, `status`, `event_indicator` | 布尔；接受 `1/0/true/false/event/censored/lost/死亡/删失/失访` 等 |
| `features` | `x`, `covariates`（列表或 JSON 字符串）；或 `x0,x1,...`/`cov_*` 列；或 `--feature-columns` 指定有序列 | 与已发布模型系数同序的协变量向量 |
| `feature_time` | `covariate_time`, `as_of`, `measurement_time` | 协变量测量时间；缺省视为与段同时已知 |

CSV 中 `features` 可写 JSON 数组字符串；已用别名列
（`patient_id/site/stratum/entry_time/end_time/failure/covariates/cov_time`）
实测通过。

### 3.3 任务规格 `task_spec.json`

```json
{
  "landmark": 12,
  "horizons": [6, 12, 24, 36],
  "model": "published_model.json",
  "data": "centers",
  "boundary": "risk_set",
  "support_scope": "pooled",
  "min_subjects": 1,
  "out": "brier_scores.json",
  "csv_out": "brier_scores.csv",
  "reconcile": true
}
```

规格中的相对路径按规格文件所在目录解析。无参数运行
`python3 -B -m hazardterrace.brier_cli` 时，若当前目录存在
`data/task_spec.json` 会自动发现（便于把真实批次放到 `./data/` 后直接运行）。

### 3.4 输出

JSON 报告（`BrierReport.to_dict()`）含：`landmark/boundary/support_scope`、
`n_evaluation`、每个中心的 `n_evaluation/support/censor_curve` 步点、
每个期限的 `horizon/target/estimable/brier/marker/reason/n` 与三类计数、
`reconciliation` 对账块、模型方法与系数。CSV 为每期限一行。
不可估计期限的典型片段：

```json
{
  "horizon": 36.0, "target": 48.0, "estimable": false,
  "brier": null, "marker": "不可估计",
  "reason": "horizon 36 targets time 48 but pooled follow-up support ends at 42",
  "n": 57
}
```

## 4. 演示批次与自检结果（合成数据，非真实复核数值）

生成器 `brier_work/scripts/make_demo_data.py` 用固定种子构造：

- **已发布模型**：180 人训练队列（两模型层 `low/high`、2 协变量、延迟入组、
  分段指数 PH DGP，真值 β=(0.55, −0.40)），经 `fit(method='efron', ridge=0)`
  收敛后 `publish` + `model_io.dumps` 得到 `published_model.json`；
  恢复系数 β≈(0.5344, −0.3341)，与真值一致。
- **另一批随访**：72 人、80 段，分属 C1/C2/C3 三个中心文件；
  8 人在两中心间有接续两段（V008/V017/V026/V035/V044/V053/V062/V071），
  其中 3 人在接收中心有 `t0` 之后的更新协变量；2 人（V007/V023）在 C3
  真实失访；C3 删失率高且行政截止 30 个月，C1/C2 截止 42/40。
- **预测时点** `t0=12`，期限 `[6,12,24,36]`（目标时刻 18/24/36/48）。
- 在评 57 人（landmark 中心分布 C1=28、C2=18、C3=11）。

管线输出（`brier_work/out/brier_scores_demo.json`）：

| 期限 h | 目标 T | 可估计 | IPCW Brier | 事件 | 已知跨过 | 期限内失访未知 |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| 6 | 18 | 是 | 0.1397736 | 8 | 44 | 5 |
| 12 | 24 | 是 | 0.2563720 | 16 | 32 | 9 |
| 24 | 36 | 是 | 0.2286248 | 29 | 10 | 18 |
| 36 | 48 | **否（不可估计）** | null | — | — | — |

独立校验 `brier_work/scripts/verify_brier.py`（自带一份独立 brute-force
KM/Brier 实现，不共用评分代码，仅共用已发布模型加载）结果：

- 三个可估计期限的 Brier 与逐人计数与独立参考**逐位一致**（差 < 1e-10，实际 0）；
- 独立重算的条件生存与 `Model.survival` 最大差 0；
- 中心 KM 与库 `censor_curve` 步点/数值最大差 0；
- 4 人手算小例与公式精确一致；失访不计存活的陷阱用例与朴素错误算法区分明确；
- 跨中心 8 人全部链接且只计一次；3 个更新协变量人确认使用 `t0` 前向量；
- CLI 三种加载方式（目录/规格/单文件）输出与进程内报告差 0，对账 `consistent=true`；
- `python3 -m compileall -q hazardterrace` 通过；
  `python3 -B -m hazardterrace 'brier ipcw'` 通过；
  不带参数运行全部 13 个工作流（含原有 12 个）退出码 0。

复现：

```sh
cd /workspace
python3 -B brier_work/scripts/make_demo_data.py
python3 -B -m hazardterrace.brier_cli \
  --data brier_work/data/centers \
  --model brier_work/data/published_model.json \
  --landmark 12 --horizons 6,12,24,36 \
  --out brier_work/out/brier_scores_demo.json \
  --csv-out brier_work/out/brier_scores_demo.csv
python3 -B brier_work/scripts/verify_brier.py
```

## 5. 对真实批次的运行方式

把各中心随访明细放到任一目录（每中心一个文件或带 `center` 列的合并文件），
把已发布模型放到 `published_model.json`（若模型由本库 `publish` +
`model_io.dumps` 产出可直接读取；同构的
`{"coefficients":[...],"method":"efron|breslow","baselines":[[str,[[t,h],...]]]}`
也可），然后：

```sh
python3 -B -m hazardterrace.brier_cli \
  --data /path/to/centers \
  --model /path/to/published_model.json \
  --landmark <预测时点> --horizons <逗号分隔期限> \
  [--boundary risk_set|inclusive] \
  [--support-scope pooled|center] \
  [--feature-columns x1,x2] \
  --out /workspace/brier_scores.json \
  --csv-out /workspace/brier_scores.csv
```

或写 `task_spec.json` 后 `python3 -B -m hazardterrace.brier_cli --spec task_spec.json`。
产出的 JSON 即各期限评分与"不可估计"标记；`reconciliation.consistent` 为 true
表示分片/集中核算一致。若真实数据的字段命名或时间尺度与第 3 节契约不同，
在规格中用 `feature_columns`/别名即可，无需改核心代码；如需对接本库
`Observation` 对象，使用 `segments_from_observations(rows, center=... 或
center_by_subject=...)`。

## 6. 设计取舍与边界约定

- **时间轴**：记录时间、`t0`、期限共用同一坐标轴，`T=t0+h`；模型条件预测以
  `entry=t0` 条件化，只累加 `(t0,T]` 内的基线增量，与库"按入组时刻条件化"
  的既有语义一致。若真实数据的期限本身是相对每人入组的时长，应保证 `t0` 与
  模型时间轴的解释一致（例如以入组原点为 `t0=0`）。
- **边界**：默认沿用库的开区间入组/闭区间退出 `start < t <= stop`；
  若业务上入组当时即算在评，用 `--boundary inclusive`。
- **权重归一化**：主指标采用标准 IPCW 估计的 `/N`（权重可不归一）；
  报告同时给出逐人计数与中心曲线，便于审计。
- **不可估计**：以"目标时刻超出随访支持 + 权重不可定义"为准；阈值容差为
  浮点相对容差。若评审方约定了更严格的最少事件/样本数规则，可通过
  `--min-subjects` 与 `--support-scope center` 收紧，或在
  `brier_at_horizon` 上扩展。
