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

## 库入口

`Observation`, `Cohort`, `evaluate`, `fit`, `publish`, `Query`, `predict`.

## 上线前复核：删失逆概率加权 Brier 评分

新增 `hazardterrace.brier` / `hazardterrace.brier_io` / `hazardterrace.brier_cli`，
用已发布模型（`model_io` 序列化格式）按随访期限计算 IPCW Brier 评分：

```sh
python3 -B -m hazardterrace.brier_cli \
  --data /path/to/center_shards \
  --model /path/to/published_model.json \
  --landmark 12 --horizons 6,12,24,36 \
  --out brier_scores.json --csv-out brier_scores.csv
```

也可用任务规格 JSON（`landmark`/`horizons`/`model`/`data`）：
`python3 -B -m hazardterrace.brier_cli --spec task_spec.json`。

语义要点（与上线复核要求一一对应）：

- 只纳入预测时点 `t0` 已入组、且在 `t0` 仍有随访覆盖、且 `t0` 前未发生事件的人；
  预测调用 `Model.survival(stratum, x(t0), entry=t0, time=t0+h)`，
  只使用 `feature_time <= t0` 的最新协变量快照。
- 按全局 `person_id` 链接分散在不同中心的多段随访，同一人只计一次；
  跨中心接续的区间合并为完整随访轨迹。
- 期限内失访、结局未知者**不计为仍然生存**，也不直接产生损失项，
  由中心分层的删失 Kaplan–Meier 曲线 `G_c(t)` 做逆概率加权
  （事件项 `(1-p)^2/G_c(e)`，已知跨过期限项 `p^2/G_c(t0+h)`，分母为在评人数 N）。
- `G_c` 按每个中心合计的在评人群、以该中心每人末段随访做带延迟入组的 KM
  （与 `censor_curve` 同约定，已交叉核对一致）。
- 分片中心聚合与全局链接核算走同一加权核心，报告 `reconciliation` 给出最大差值，
  要求 `consistent=true`。
- 期限超出随访支持（或所需权重无定义）时该项 `estimable=false`、`brier=null`，
  并带 `"marker": "不可估计"` 与原因。

程序化入口：`from hazardterrace.brier import brier_scores, compute_report`；
原生 `Observation` 行可用 `hazardterrace.brier_io.segments_from_observations`
按中心映射适配。内置可运行演示工作流：

```sh
python3 -B -m hazardterrace 'brier ipcw'
```

`brier_work/` 下提供确定性的多中心演示批次生成器与独立 brute-force 校验脚本
（`brier_work/scripts/`，结果见 `brier_work/out/verification.txt`）。

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q hazardterrace`。自动测试留待后续，公开工作流可离线运行。
