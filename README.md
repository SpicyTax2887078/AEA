# AEA · 开放世界高光谱类别发现

AEA 将高光谱开放集检测扩展为预算约束下的证据获取。它先用光谱—空间特征筛选候选区域，再提出已知类、真实新类、类内条件变化和混合像元等解释。工具调用与专家反馈可以改变区域归属、类别原型及关系。系统保留暂未解析区域和每轮证据轨迹。

**本交付已在 CPU 上验证合成数据全流程，包括 ENVI 12/10 格式夹具、两种 DQN、预算曲线与消融。** 合成结果只验证实现和评测链路。真实 HongHu、服务器 CUDA 与 Qwen2-VL 推理未在当前环境运行。相关命令和限制见下文及 `RUN_LOG.md`。

## 1. 本地 CPU 快速运行

需要 Python 3.10 或更高版本。只运行合成 smoke 不需要 PyTorch、GPU 或模型权重。

```bash
cd AEA
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -e '.[test]'
bash scripts/run_smoke.sh configs/smoke.yaml --out outputs/local_smoke --lmm-log
.venv/bin/python -m pytest -q
```

已有基础依赖时，也可从项目根目录直接运行。

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m aea.cli smoke --config configs/smoke.yaml --out outputs/local_smoke
```

## 2. 部署到 sunm35

从有权访问 sunm35 的终端，把 zip 放到服务器。若 `/data1/sunm35/AEA` 已存在，先查看其中的内容或把 zip 解压到单独目录进行比对。首次部署可从家目录执行：

```bash
cd /data1/sunm35
unzip -n AEA_project.zip
cd AEA
nvidia-smi
bash scripts/setup_sunm35.sh
```

脚本在项目内创建 Python 3.10 虚拟环境，默认使用用户指定的 uv、阿里 PyPI 源和 PyTorch CUDA 12.8 wheel 源。若机器上 CUDA 12.8 轮子与驱动不兼容，使用 `AEA_TORCH=cu124 bash scripts/setup_sunm35.sh`，再观察打印的 CUDA 状态。仅做 CPU 安装可指定 `AEA_TORCH=cpu`。可用 `UV_BIN` 和 `AEA_PYPI_INDEX` 覆盖安装入口。依赖安装需要对应镜像，实验运行不下载数据或模型。现有 `PAPER_REPRO`、模型缓存和虚拟环境均作为只读来源。

执行真实场景前，从 `nvidia-smi` 输出选择空闲卡，替换下面的 `3`。严格模式会保留加载失败并退出，可以区别真实 Qwen 验证和 mock 回退。

```bash
export CUDA_VISIBLE_DEVICES=3
export HF_HOME=/data1/sunm35/depot/circle_data/hf_home
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python scripts/prepare_data.py --config configs/honghu_12_10.yaml --out outputs/honghu_data
bash scripts/run_smoke.sh configs/honghu_smoke.yaml --out outputs/honghu_mock
bash scripts/run_smoke.sh configs/honghu_smoke.yaml --lmm-backend qwen2-vl-7b --strict-lmm --lmm-log --out outputs/honghu_qwen7b
bash scripts/run_baselines.sh configs/honghu_smoke.yaml --budgets 0 5 --out outputs/honghu_baselines
bash scripts/run_aea.sh configs/honghu_smoke.yaml --lmm-backend qwen2-vl-7b --strict-lmm --lmm-log --out outputs/honghu_aea_small
```

在上述验证通过后，运行全配置和分开训练的 DQN 对照。

```bash
bash scripts/train_rl.sh configs/honghu_12_10.yaml --method aea --out outputs/honghu_rl/aea.npz
bash scripts/train_rl.sh configs/honghu_12_10.yaml --method stitched --out outputs/honghu_rl/stitched.npz
bash scripts/eval.sh configs/honghu_12_10.yaml --seeds 42 43 44 \
  --checkpoint outputs/honghu_rl/aea.npz --stitched-checkpoint outputs/honghu_rl/stitched.npz \
  --out outputs/honghu_budget_curves
AEA_Q_CHECKPOINT=outputs/honghu_rl/aea.npz bash scripts/run_ablations.sh configs/honghu_12_10.yaml
```

`--gpu` 设置进程可见 GPU，`--device cpu` 或 `--device cuda` 指定编码器及本地模型运行设备。PCA 路径可用 `--encoder pca`。运行成本较低的诊断可联合 `--max-pool 96 --max-steps 12 --budget 5`。非严格模式记录 7B → 2B → mock 的加载或推理回退。4-bit 需要额外量化依赖，本交付的回退链使用 2B 和 mock。

## 3. 数据与实验协议

| 场景 | 配置 | 已知 / 隐藏类 |
|---|---|---|
| HongHu ENVI | `configs/honghu_12_10.yaml` | 12 / 10 |
| PaviaU MAT | `configs/paviau.yaml` | 5 / 4 |
| Salinas MAT | `configs/salinas.yaml` | 8 / 8 |
| 合成工程验证 | `configs/smoke.yaml` | 3 / 2 |

ENVI 使用头文件中的行列、波段、数据类型、布局、字节序和波长。MAT 数据若未提供校准波长，可用 YAML 的 `wavelengths_nm` 显式补充，缺失时波长依赖指标返回空值。grid 和 SLIC 按空间块生成区域，标注种子、交互池和评测块互斥。默认场景配置只提供已知类标注种子，训练前可经 `--split-seed` 固定划分。多种子评测由 `--seeds` 控制。区域多数票用于初始已知样本标注、模拟专家和评测，池中包含无标注区域，专家可能返回无可用注释。

未知类数量由候选聚类与后续类别结构估计。`unknown_classes` 定义基准协议，策略看不到该字段。默认不设置 `model.cluster_k`。切换到已知 K 的离线消融时须在实验报告注明。缺少某个训练已知类时，数据准备明确报错。缺少某个评测类时，指标报告实际可评测类数及支持样本，请保留多种子结果。

`data/honghu_class_names.json` 只有占位符，命名指标返回 N/A。用户提供真实名称表时，初始 prompt 只接收已知名称。预算内专家反馈可提供已确认名称。纯光谱库匹配的名称保留在工具轨迹，prompt 只接收数值及覆盖率。知识库条目需要由维护者去除评测类信息，并显式标为 `prompt_safe: true`，其文本才会进入模型输入。参考库路径不存在时工具返回统一 unavailable 响应。

### 本地光谱库

目录 `data/spectral_library/` 可挂载或放入已经拥有的光谱文件。命令行运行不自动下载。支持两列波长 / 反射率文本，以及带独立仪器波长向量的 USGS 单列谱文件。ECOSTRESS 文本需保留数值列，带百分比时在清单中声明。目录内可使用 `manifest.json`：

```json
[
  {"path":"usgs/reflectance.asc","wavelength_file":"usgs/wavelengths.asc","source":"USGS","name":"local-reference-01"},
  {"path":"ecostress/reference.csv","reflectance_unit":"percent","source":"ECOSTRESS","name":"local-reference-02"}
]
```

重采样采用重叠范围内线性插值，记录读入错误、波长覆盖和 SAM / 欧氏 / 相关分数。只有与当前波长网格具有至少 70% 重叠的谱可参与排序。当前版本未用传感器响应函数卷积和冠层尺度校正。

### 未知阈值自动校准

`model.unknown_separation` 控制已知/未知分离方式：

- `fixed`：使用 `model.unknown_threshold` 固定阈值；
- `evt`：借鉴 ViSTA-RS，对已知类重构残差尾部拟合 Weibull 分布并推导阈值；
- `prism` / `gmm`：借鉴 PRISM，对未标注池的 novelty 分布拟合二分量 GMM，在 known/unknown 后验边界处取阈值；
- `auto`（默认）：池足够大且 GMM 分离有效时优先 GMM，否则回退 EVT，再回退固定阈值。

相关参数：`evt_tail_quantile`、`evt_significance`、`gmm_min_pool`、`gmm_min_component_weight`、`gmm_min_gap`。
每次运行会将实际使用的模式和阈值写入输出目录的 `calibration.json` 与 `summary.json`。

## 4. 输出与指标

每轮保存 `config.json`、`provenance.json`、`trajectory.jsonl`、`summary.json`、`metrics.json`、类别记忆和分类图。启用 `--lmm-log` 时另存模型输入文本、图像尺寸、原始输出与耗时。分类图 NPZ 包括类别码和区域角色，见 `map_legend.json`。不在所选交互区域或有真值评测区域内的像元保留背景码。

| 指标 | 计算方式 |
|---|---|
| 已知类准确率 | 已知类直接按初始类 ID 计算 |
| 未知类聚类准确率 | 对只在评测器可见的未知类列联表做匈牙利匹配，拒绝及错归已知计错 |
| NMI / ARI | 只在真实未知类区域上计算，未解析区域使用独立标识 |
| K 误差 | 计支持阈值后的新类原型与该评测块真实未知类数之差 |
| 发现率 | 匹配后至少覆盖本类 50% 评测区域的未知类比例 |
| 假新类率 / 覆盖率 | 将带有受控条件变化或混合标记的评测区域分到新类的比例，并报告未解析覆盖影响 |
| 命名与可追溯性 | 在有真实名称的已匹配类上算 top-1 / top-3，单列样本分母、带证据来源的决策比例 |
| 成本 | 分别保存专家可用预算、实际消费、工具费用和运行时长，经多种子汇总均值及总体标准差 |

对照包括 HyperCASR-like、HSI-GCD-like、PRISM-like、AGCD-like、固定证据流程及 StitchedBaseline。后者的策略动作限定为挑选区域后问标签，配有相同的本地 LMM、谱工具、假设、记忆及独立样本选择 DQN。分别传入两个检查点才能比较两种 RL 动作空间。读不到真实场景故当前结果不能用于论文性能主张。

实现范围、证据近似和基线边界见 `IMPLEMENTATION_NOTES.md`。本次实际命令、失败与负结果见 `RUN_LOG.md` 和 `outputs/verification/`。

## 5. 聚类敏感性与采证诊断

HongHu 12/10 配置启用保守候选簇合并。使用冻结感知的扫描脚本可比较新旧候选聚类，并报告阈值、候选数、实际分配簇数、拒识误差和半径稳定性。扫描不会运行 LMM 或专家，分配半径在各行保持固定。

```bash
python scripts/scan_clustering.py --config configs/honghu_12_10.yaml \
  --compare-legacy --out outputs/honghu_sensitivity.csv
```

`summary.json` 补充按工具及专家询问类型的使用量、回答率、成本和初始簇数。`trajectory.jsonl` 补充启发式动作得分分项、预算及其他掩码原因。已有 `k_hat` 指标可与历史结果比较。`metrics.json` 另提供初始原始簇数和合并后的数目、检测工作点以及分场景覆盖率。用 `--override configs/ablations/diagnostic_mixture.yaml` 开启独立 grid 留出块的受控混合诊断。

代码包附带类名表和既有实验的摘要。真实运行所需的 HongHu 影像、光谱库和完整知识库应使用原服务器路径或本地配置。详细变更、验证结果和限制见 [CHANGES.md](CHANGES.md)。
