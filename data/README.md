# 真实各中心验证随访数据放置目录（约定）

把任务提供的材料按以下约定放在本目录后，无需改代码即可产出答案：

- `model.json` 或 `published_model.json`：已发布模型，使用
  `hazardterrace.model_io.dumps` 的 JSON 格式（至少含 `coefficients`；
  排序只需要系数）。
- `task.json`：`{"horizon": <指定期限 τ>}`（也支持 `tau`/`time_limit`/`deadline`），
  或 `horizon.txt` 第一行写期限数值。
- 各中心随访明细：本目录顶层的 `*.json`/`*.csv`，或放在 `centers/` 子目录。
  每个中心一个文件；JSON 可为记录列表，或 `{"center": "C1", "rows": [...]}`；
  CSV 列：`subject,stratum,start,stop,event,features`，
  `features` 为 `[0.1,0.2]` 或 `0.1|0.2`，`event` 为 true/false/1/0。

然后运行：

```sh
python3 -B /workspace/compute_ranking.py
# 或
python3 -B -m hazardterrace weighted-concordance --data-dir /workspace/data
```

结果写入 `/workspace/artifacts/ranking_proportion.json`（stdout 同时打印 JSON）。
随访不足以支持比例时输出 `{"estimable": false, "value": null, "reason": "..."}`。

注意：`/workspace/artifacts/` 下的三中心数据是库自带的**合成自检场景**，
不是真实队列。
