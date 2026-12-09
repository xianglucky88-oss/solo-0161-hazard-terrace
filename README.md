# solo-0161-hazard-terrace

A stratified proportional-hazards library for right-censored, delayed-entry observations. It estimates a shared coefficient vector using Efron or Breslow tied-event likelihood, then publishes stratum-specific baseline hazards and predicts conditional survival.

It additionally fits a **stratified piecewise-exponential proportional-hazards** model that accepts interval-censored failures (devices known only to have failed between two inspections), right-censored devices still working at follow-up end, delayed entry and time-varying covariates, with a federated path whose result is identical to pooling every record.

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
- `piecewise score`：分段常数基线风险的解析梯度/信息与有限差分一致
- `federated parity`：中心分片联合拟合与集中计算逐位一致（同一设备可跨中心）
- `interval-censored model`：巡检区间删失设备纳入训练并发布单调生存模型
- `interval recovery`：从已知分段指数真值恢复共享系数与各层基线风险

## 库入口

右删失路径：`Observation`, `Cohort`, `evaluate`, `fit`, `publish`, `Query`, `predict`。

区间删失设备路径：`Segment`, `DeviceCohort`, `DeviceShard`, `assemble`,
`PiecewiseBands`, `fit_piecewise`, `fit_federated`, `publish_piecewise`,
`dumps_piecewise`, `loads_piecewise`, `Centre`, `Coordinator`。

设备失效只需上次正常与首次确认故障的巡检时刻；迟入组与时变协变量通过相邻分段
计入。各中心只交换可加的人时暴露矩与按设备汇总的间隙矩，巡检和随访明细留在原
中心，协调者合并后驱动与集中式完全相同的牛顿迭代。

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q hazardterrace`。自动测试留待后续，公开工作流可离线运行。
