# Product specification

A stratified proportional-hazards library for right-censored, delayed-entry observations. It estimates a shared coefficient vector using Efron or Breslow tied-event likelihood, then publishes stratum-specific baseline hazards and predicts conditional survival.

## Operation

- Risk intervals use start < event time <= stop. A subject may have adjacent non-overlapping intervals and one terminal event.
- Strata have independent event-time baseline hazards but share regression coefficients.
- Tied failures use a selected Efron or Breslow convention consistently in training and publication.
- Scaled event denominators, penalized Newton directions and an Armijo decrease rule define the fitted model.
- Batch inference preserves input keys; a published model can score new observations independently.

## Responsibility map

- `hazardterrace/records.py` — Immutable start-stop cohort observations and validation.
- `hazardterrace/cohort.py` — Validate cohort feature dimensions and non-overlapping subject intervals.
- `hazardterrace/strata.py` — Deterministic grouping by baseline hazard population.
- `hazardterrace/events.py` — Identify unique failure instants and tied event groups.
- `hazardterrace/membership.py` — Apply open-entry, closed-exit risk-set membership.
- `hazardterrace/algebra.py` — Small dense vector and symmetric matrix arithmetic.
- `hazardterrace/moments.py` — Accumulate scaled zeroth, first and second risk moments.
- `hazardterrace/risk.py` — Compute linear predictors and shared scaling per event risk set.
- `hazardterrace/ties.py` — Expand tied failures according to the selected likelihood convention.
- `hazardterrace/contribution.py` — Evaluate one failure group and observed information.
- `hazardterrace/objective.py` — Reduce stratum-specific contributions and a shared ridge penalty.
- `hazardterrace/cholesky.py` — Factor a symmetric positive definite information matrix.
- `hazardterrace/solve.py` — Perform forward and backward substitution.
- `hazardterrace/step.py` — Select a damped Newton direction if information is ill-conditioned.
- `hazardterrace/line_search.py` — Reject increases in penalized partial likelihood.
- `hazardterrace/training.py` — Iterate accepted likelihood steps and report convergence.
- `hazardterrace/baseline.py` — Estimate a stratum-specific cumulative baseline in log scale.
- `hazardterrace/survival.py` — Predict conditional survival using interval hazard increments.
- `hazardterrace/model.py` — Bind shared coefficients to the exact per-stratum fitted baseline.
- `hazardterrace/shards.py` — Assemble separately owned cohorts without losing subject interval identity.
- `hazardterrace/predict_batch.py` — Preserve caller identity when scoring a mixed-stratum batch.
- `hazardterrace/concordance.py` — Compare eligible risk orderings in each stratum with entry-time checks.
- `hazardterrace/censor_curve.py` — Estimate censoring survival using delayed-entry risk sets.
- `hazardterrace/residuals.py` — Compute event-group Schoenfeld residuals for fitted coefficients.
- `hazardterrace/uncertainty.py` — Invert observed information for coefficient standard errors.
- `hazardterrace/calibration.py` — Compute predicted expected failures for final observed intervals.
- `hazardterrace/compare.py` — Compare independent analytic and central-difference score derivatives.
- `hazardterrace/fixtures.py` — Provide a small cohort with tied failures and delayed entry.
- `hazardterrace/model_io.py` — Serialize and validate a published survival model.
- `hazardterrace/workflows.py` — Exercise training, diagnostics, persistence and prediction through real library paths.
- `hazardterrace/device_segments.py` — Immutable inspection/follow-up segments: censored, interval-censored gap and exact failure states.
- `hazardterrace/device_cohort.py` — Validate complete device histories, adjacency and terminal-state rules.
- `hazardterrace/device_shard.py` — Locally owned partial histories and centre-shard assembly.
- `hazardterrace/bands.py` — Per-stratum time bands with piecewise-constant baseline hazards.
- `hazardterrace/piecewise_exposure.py` — Clip segments onto bands and build additive exposure and gap moments.
- `hazardterrace/piecewise_likelihood.py` — Stratified piecewise-exponential NLL with interval-censoring, centre summaries and merged gap terms.
- `hazardterrace/piecewise_training.py` — Shared damped Newton/Armijo fitting for centralized and federated paths.
- `hazardterrace/piecewise_model.py` — Publish per-band hazards and predict conditional piecewise survival.
- `hazardterrace/piecewise_io.py` — Serialize and validate a published piecewise-exponential model.
- `hazardterrace/piecewise_compare.py` — Cross-check piecewise analytic scores against finite differences.
- `hazardterrace/device_fixtures.py` — Simulate inspection-driven interval-censored device cohorts and centre splits.
- `hazardterrace/federation.py` — Centre/coordinator message protocol for federated fitting without moving records.
- `hazardterrace/__init__.py` — Public cohort, objective, fit and survival API.
- `hazardterrace/__main__.py` — Run the example survival workflows.

## Runtime

Python 3.11.2, no external dependencies. The example module executes the library and emits observable workflow results.

## 工作流结果

- `analytic_score`：解析梯度与有限差分一致。协变量尺寸错误或并列策略无效。
- `efron_and_breslow`：两种并列估计均收敛并有独立轨迹。迭代耗尽时返回未收敛状态。
- `conditional_predictions`：按入组时刻条件化的分层曲线。未知分层或区间不合法。
- `reordered_cohort`：交错输入重组后拟合结果一致。重复时段导致历史无效。
- `residual_score_closure`：事件残差汇总与未惩罚梯度一致。事件集合或分母语义漂移。
- `standard_errors`：返回可识别系数的标准误。信息矩阵非正定时拒绝。
- `model_round_trip`：序列化后恢复同一基线及参数。非法基线步点不能读取。
- `concordance`：使用可比较的随访对象形成排序一致性。无可比较对以显式空值记录。
- `censoring_survival`：每层输出删失生存阶跃。晚入组计入早期风险会改变跳变。
- `observed_expected`：返回可比较的观察和期望结果。缺少分层基线时无法估计。
- `cluster_scores`：主体分数合计等于未惩罚分数。多段随访如果分开归属会改变聚类分数。
- `robust_uncertainty`：以主体为聚类单位给出稳健协方差。信息矩阵奇异时无法计算。
- `piecewise_score`：分段常数风险模型的解析梯度、信息矩阵与有限差分一致。
- `federated_parity`：中心分片（含跨中心的同一设备记录）联合拟合与集中计算的系数、损失逐位一致。
- `interval_censored_model`：巡检区间删失设备纳入训练，发布模型的条件生存随时间和入组时刻单调，序列化可往返。
- `interval_recovery`：从已知分段指数真值模拟的数据中恢复共享系数与各层基线风险。

公开工作流使用离线样例。测试套件延期。
