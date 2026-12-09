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
- `distributed fit`：随访明细留在各中心时，共同拟合的系数与主体稳健标准误等于集中拟合

## 不汇合明细的共同拟合

`hazardterrace.federation` 在不移动任何随访区间的前提下拟合同一份分层 Cox 模型：

- 每个 `LocalSite` 仅持有本中心的 `Cohort`，受试者的相邻区间可以分属不同中心；
- 协调方 `Coordinator` 汇总的只是可加的风险矩与按主体合计的分数，从不读取行级明细；
- 风险集采用开口入组、闭口退出（`start < t <= stop`），迟入组者只在实际在险时点参与；
- 各层事件时刻取各中心失败时刻的并集，同一时刻即使分布在不同中心也进入同一个 Efron 分母；
- 每次牛顿迭代先用一轮标量消息确定全局稳定偏移，再在该统一偏移上汇总风险矩，数值路径与
  集中式 `risk_moments`/`objective.evaluate` 完全同构，因此系数、信息矩阵和以主体为单位的
  稳健（三明治）不确定度都与集中拟合一致到浮点求和顺序。

完整的多中心合成数据对拍（含跨中心分段、迟入组、跨中心同刻事件，以及 Breslow 旁路）位于
`federation_demo/run_demo.py`，在仓库根目录运行：

```sh
python3 -B federation_demo/run_demo.py
```

## 库入口

`Observation`, `Cohort`, `evaluate`, `fit`, `publish`, `Query`, `predict`.

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q hazardterrace`。自动测试留待后续，公开工作流可离线运行。
