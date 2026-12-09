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
- `joint fleet prediction`：共享伽马批次风险倍数下的机群至少两台故障联合概率
- `sharded fleet prediction`：跨站记录合并后与集中核算一致

## 库入口

`Observation`, `Cohort`, `evaluate`, `fit`, `publish`, `Query`, `predict`, `GammaFrailty`, `FleetMember`, `joint_probability`, `joint_probability_shards`, `enumerated_probability`.

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q hazardterrace`。自动测试留待后续，公开工作流可离线运行。
