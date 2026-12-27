# AEA 本次修改

基线提交为 `965a4e05a4d6d2c006f117b1c5b020a0fb54b82bcf82ae27a72c2a443af1c670`。原始 HongHu 运行有 100 个最终新类原型，170 次工具调用中 162 次查光谱库。逐步日志中的 30 次专家询问有 15 次无回答。该历史运行早于基线提交中的空回答计费修复。

## 文件与影响

| 文件 | 修改及原因 |
|---|---|
| `perception/clustering.py` | 保留 `cluster()` 的参数及三元返回。按中心距离做完全链接合并，防止近邻链把两端相距很远的多个簇串成一组。合并后将支撑不足的区域保留为待解析。DP-means 用分块平方距离减少三维临时数组。 |
| `config.py`、`configs/honghu_12_10.yaml`、`configs/ablations/cluster_refinement.yaml` | 通用聚类配置默认不合并，最小支持为 1，评测分配半径仍沿用原公式。HongHu 显式启用阈值为初始半径 1.10 倍的合并，最小支持为 2，评测分配半径固定为 0.765。显式给定 K 时保留原聚类路径。 |
| `agent/policies.py`、`agent/loop.py` | 用候选解释间的不确定性、工具区分能力、已有证据和动作成本近似预期证据增益。LMM 推荐使用有限加权。对同区域重复、近期单一工具集中和同原型内的库检索覆盖做折扣。新增停止分数下限、可选工具预算、得分分项、掩码理由和停止原因。 |
| `agent/environment.py`、`agent/expert.py` | 关系邻居优先选择已获得可用答案的端点，复用已观测到的缺标注情况并去重无序配对。两端状态都未知时只对端点降权。保留空回答默认免扣费，修复显式收费模式可能超预算的边界。评估入口允许初始标注种子充当关系端点。轨迹记录实际改归属区域数、锚点和关系变化。 |
| `agent/hypotheses.py`、`lmm/prompts.py`、`lmm/parser.py`、`lmm/client.py`、`evidence/evidence_builder.py` | 明确竞争解释、证据 ID、参考类和受支持 factor。允许 Markdown 围栏，做一次尾逗号格式修复，无法读取时回落到 `unresolved`。解析和环境都验证参数。已拒识区域遇到单一解释时保留低权重的待解析项。 |
| `evidence/counterfactual.py`、`evidence/tools.py`、`agent/belief.py` | 按实际传感器波段开放 factor。反事实检验使用提案目标类，混合检验可使用合法端元子集。条件检验解释区域后，回归被实际检验的已知类。弱光谱匹配使用同一条参考结果的 SAM 和波段覆盖。 |
| `data/dataset.py`、`configs/ablations/diagnostic_mixture.yaml` | 新增合成化的真实场景混合诊断。仅在独立 grid 评测块中，对已知主类区域注入另一个已知训练类的平均光谱。可和既有受控漂移同时启用，原训练区域、交互池及类别标注保持原样。 |
| `eval/metrics.py`、`eval/evaluate.py`、`scripts/scan_clustering.py` | 保留历史指标及原 `k_hat` 口径。新增初始聚类数、留出集实际出现的簇数、检测工作点误拒和召回、逐类召回与碎片数、诊断场景支持和覆盖、工具与专家效率及整轮发现增量。扫描脚本复用一次感知计算，用零交互对照扫描阈值与半径，并记录与参考半径的共同分配数及 ARI。 |
| `tests/test_acquisition_refinement.py` | 覆盖链式过合并、候选留待解析、空回答与预算、关系配对、工具衰减与停止、LMM 参数及解析修复、诊断数据隔离和运行产物。 |

现有 EVT / PRISM GMM 校准与阈值共享保留。工具分数是可解释的启发式代理。整轮发现增量同时包含工具和专家作用。可用工具比率、改归属比率和专家回答率分别统计，便于用固定工具流程及仅标签消融做归因。

## 复现与参数

`agent.min_evidence_score` 默认 0.10。`agent.tool_budget` 默认无额外货币上限，仍受原有步数约束。任务需要固定工具费用时，可在 YAML 中设定非负上限。`model.cluster_merge_factor: 0.0` 关闭中心合并，`model.cluster_min_support: 1` 恢复原有初始支持过滤。`model.cluster_assignment_radius: null` 沿用生成半径的 1.7 倍。

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/scan_clustering.py --config configs/smoke.yaml \
  --override configs/ablations/cluster_refinement.yaml --compare-legacy \
  --thresholds .40 .53 .65 --radii .38 .45 .52 --out outputs/sensitivity.csv
python -m aea.cli evaluate --config configs/smoke.yaml \
  --methods gcd aea fixed stitched --seeds 42 43 44 --budgets 0 2 4 \
  --out outputs/acquisition_matrix
```

服务器上可用 `configs/honghu_12_10.yaml` 运行同一个扫描入口，省略 `--thresholds` 时会对比自动阈值和配置固定阈值。诊断混合可通过现有的 `--override configs/ablations/diagnostic_mixture.yaml` 开启。漂移与混合同时启用时，诊断类别在已知留出区域间交替分配，真实未知区域保持原始光谱。

## 本地验证

原始基线 22 项测试通过，修改后 31 项通过。CPU 上使用 PCA、mock 和合成数据，另完成 18 个零交互敏感性组合和 36 个评估组合。9 次 heuristic AEA 运行均使用了反事实、混合和谱间比较，单一工具最高占该轮工具调用的 50%。门槛 0.53、半径 0.45 的合成扫描中，旧配置的 `k_hat=4`，保守合并与支持筛选后为 3。两者的未知准确率均为 1.000，覆盖率均为 0.9583。探索性试跑中，更宽的合并设置虽将 K 降到 2，但同时将该夹具的未知准确率降至 0.5556，因此发布配置采用较保守的门槛。

真实 HongHu 影像、GPU 和 Qwen2-VL 权重在此工作环境中未提供。压缩包附带的是原实验的小体积摘要，真实场景中新版的 K、工具分布和发现率需在目标环境复跑。
