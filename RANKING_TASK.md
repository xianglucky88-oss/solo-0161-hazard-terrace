# 复诊排班验证：删失校正后的正确排序比例（加权 Concordance）

## 背景与状态

`hazardterrace.concordance.concordance` 给出的是**未加权**排序比例：对每个事件，
在同层、随访区间严格跨过事件时点的对象中比较风险分数，同分算 0.5。

本次在库中新增了任务要求的**删失校正版本**
（`hazardterrace/weighted_concordance.py`），并提供：

- 与题面逐字一致的配对定义与权重；
- 与逐对核算完全等价的 O(N log N) 扫描/Fenwick 聚合引擎（不枚举配对）；
- 各中心分片入口与仅依赖可加汇总的删失曲线合并；
- 不可估计的显式标记（`None` / `estimable=false` + 原因码）；
- 读取「已发布模型 + 各中心随访文件」的命令行入口；
- 300 组随机队列的双引擎一致性测试、手算例题、不可估计探针与 12 万行规模测试
  （`tests/test_weighted_concordance.py`，全部通过）；原有 12 个工作流全部仍通过。

> **关于真实数值**：本容器的 `/workspace` 中只有 Hazard Terrace 库本身，
> 没有挂载各中心的验证随访数据，也没有任务指定的已发布模型文件与期限参数，
> 因此无法对真实队列给出数字。下面的 `0.730196608392` 来自仓库内置的
> **确定性三中心合成自检场景**（`hazardterrace/multicenter_demo.py`，
> 模型由库的 `fit`+`publish`+`model_io.dumps` 真实发布，数据在
> `artifacts/centers/`，模型在 `artifacts/published_model.json`，期限 τ=5
> 见 `artifacts/task.json`），仅用于证明管线与公式正确。真实数据就位后，
> 用文末一条命令即可得到应交付的比例。

## 统计定义（实现即规格）

设期限为 τ，层为 `s`（库中的 `Observation.stratum`）。对每条事件记录 `a`
（`a.event=True`，事件时点 `t_a = a.stop`，且 `t_a ≤ τ`）：

1. **可比对象**：同层的其他记录 `b` 满足
   `b.start < t_a < b.stop`（区间严格跨过该时点；含左截断/晚入组检查，
   与现有 `concordance` 完全相同）。事件时点上终止、或在该时点入组/出组的
   记录不计入；同一主体不与自身比较；同一时点的并列事件互不可比。
2. **当时风险分数**：`s(r) = β·r.features`，β 取自已发布模型的系数；
   多段随访时使用在 `t_a` 时刻有效的那段区间的特征（扫描器按区间逐段处理）。
   分数越高表示风险越高，应对应更早事件：`s(a) > s(b)` 记 1 次排对，
   `s(a) = s(b)` 记 0.5，否则 0。
3. **比较权重**：该事件的每条比较都带权重
   `w_a = 1 / G_s(t_a⁻)²`。`G_s` 是该层的删失生存（反向 Kaplan–Meier，
   把删失当事件、失败当删失），使用带延迟入组的在险记录
   `start < c ≤ stop`；删失计数取每个主体最后一段的非事件记录
   （与 `hazardterrace.censor_curve` 一致）。`G_s(t_a⁻)` **只累计严格
   早于 `t_a` 的删失阶跃**（题面「事件前」）；同一时点的删失跳变不计入。
   各中心记录先合计（池化）再估计每层的 G；`center_censor_summary` +
   `merge_censor_tables` 可只用各中心的删失计数与端点排序汇总重建同一条曲线，
   测试证明与集中计算逐阶一致。
4. **比例**：

   \[
   \widehat C_w(\tau)=
   \frac{\sum_{a:\,event,\,t_a\le\tau}\ \sum_{b\,\text{可比}(a)}
        w_a\,\mathrm{credit}(s_a,s_b)}
        {\sum_{a:\,event,\,t_a\le\tau}\ \sum_{b\,\text{可比}(a)} w_a}
   \]

   跨层只在层内比较、权重按层 G；总比例是所有层加权配对的分子/分母之和
   （与原 `concordance` 返回单一总比例的风格一致），结果对象同时给出每层明细。

### 不可估计（返回 `None`，JSON 中 `estimable=false`）

- `no_event_within_horizon`：期限内没有事件；
- `no_comparable_pairs`：没有任何合格比较（分母为 0，例如孤立即事件、
  随访在事件时点前全部结束）；
- `censoring_curve_nonpositive`：某个有可比对象的事件所需的 `G_s(t⁻)`
  为 0/非有限（删失曲线在事件前已耗尽，权重无定义，随访不足以做删失校正）。

任一层不可估计时，总比例标为不可估计（一个总答案不做部分掩盖）。

### 已锁定的手算例题（测试 `25/34`）

单层 4 条记录：A 事件 t=2 分数 1；B 删失 t=4 分数 0；C 事件 t=3 分数 2；
D 删失恰在 t=2 分数 1。严格「事件前」约定下 `G(2⁻)=1`、`G(3⁻)=0.75`，
权重分别为 1 与 16/9，分子 25/9、分母 34/9 ⇒ **25/34 ≈ 0.7352941176**。
若改用含当时阶跃的 `G(t)`，所有权重相同，退化为未加权 `2/3`
（实现保留 `g_eval="at"` 选项，默认 `before` 符合题面）。

## 代码入口

- `hazardterrace/weighted_concordance.py`
  - `weighted_concordance(cohort, model_or_beta, horizon=τ)` →
    `RankProportion`（float 子类，带 `.report`）或 `None`；别名
    `correct_ranking_proportion`、`censored_concordance`；`tau=` 为 horizon 别名。
  - `evaluate(...)` → 完整 `Report`（值、原因、分子分母、配对数、分层明细、
    中心列表）。
  - `pairwise_weighted_concordance(...)`：O(P²) 逐对参考实现。
  - `weighted_concordance_shards([(center, cohort_or_rows), ...], beta, τ)`：
    各中心分片池化计算，结果与集中一致。
  - `censor_curve / censor_table / center_censor_summary / merge_censor_tables`。
- `hazardterrace/weighted_cli.py` + `python3 -B -m hazardterrace weighted-concordance`
  （根目录另有 `compute_ranking.py` 薄入口）。
- 新工作流：`python3 -B -m hazardterrace 'weighted concordance'`
  （运行合成三中心自检并写出 `artifacts/`）。

## 对真实数据运行

把各中心随访明细放在任意目录（每中心一个 JSON/CSV；JSON 支持记录列表或
`{"center": "C1", "rows": [...]}`，也支持单文件 `{"centers": [...]}`；
CSV 列 `subject,stratum,start,stop,event,features`，`features` 为
`[0.1,0.2]` 或 `0.1|0.2`），已发布模型用 `model_io.dumps` 的 JSON
（含 `coefficients`；仅需系数做层内排序），然后：

```sh
# 方式一：显式传入
python3 -B compute_ranking.py \
  --model /path/to/published_model.json \
  --center /path/to/center_alpha.json \
  --center /path/to/center_beta.json \
  --center /path/to/center_gamma.json \
  --horizon 5 \
  --out /workspace/artifacts/ranking_proportion.json

# 方式二：目录约定（data/model.json|published_model.json + task.json{"horizon":5}
#         + 顶层或 centers/ 下的各中心文件）
python3 -B compute_ranking.py --data-dir /workspace/data
```

输出 JSON 中 `value` 即所求比例；不可估计时为
`{"estimable": false, "value": null, "reason": "..."}`。
也可直接在 Python 中：

```python
from hazardterrace import Cohort, weighted_concordance
from hazardterrace.model_io import loads
model = loads(open("published_model.json", encoding="utf-8").read())
cohort = Cohort(center_rows)          # 各中心记录合并后（或用 weighted_concordance_shards）
answer = weighted_concordance(cohort, model, horizon=5.0)
print(answer if answer is None else round(float(answer), 10), answer.report.reason if answer is None else "")
```

## 验证证据

- `python3 -B /workspace/tests/test_weighted_concordance.py` → ALL CHECKS PASSED
  （手算 25/34、半分并列、严格跨时边界、多段主体、三类不可估计、
  300 个随机队列 fast↔pairwise↔shards↔汇总合并全部一致、CLI 端到端、
  120,000 行 / 544,441,122 个名义配对在 0.78s 内由扫描器完成）。
- 清单中全部 12 个既有工作流命令逐一运行通过；`python3 -m compileall` 通过。
- 合成三中心端到端：未加权 0.7341977310 → 删失校正 0.7301966084；
  fast 与 pairwise 差 2.2e-16；分片、文件加载、删失汇总合并均一致。
