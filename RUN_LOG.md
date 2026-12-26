# 运行记录

本记录来自交付包中的本地验证产物。日期为 2026-12-23。执行环境是 Linux CPU、Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、scikit-learn 1.8.0、PyYAML 6.0.3、Pillow 13.0.0 和 Matplotlib 3.10.8。该环境没有 CUDA、PyTorch、Transformers、scikit-image 或 pytest。

## 里程碑与实测状态

| 里程碑 | 本地执行情况 | 证据 |
|---|---|---|
| M0 数据和配置 | ENVI 大端 BSQ、头偏移、波长与真值解析、MAT 键识别、空间块隔离和配置继承通过 | `outputs/verification/unittest.log` |
| M1 感知和基线 | PCA、已知分类、类别重构和未知聚类在合成数据通过，12/10 ENVI 格式夹具实际运行 AGCD 及 AEA | 同上及 `heuristic/` |
| M2 工具、信念与交互 | 混合、条件、谱库缺失和匹配、冲突边界、冻结锚点、防泄漏与端到端轨迹通过 | 同上及 `smoke/` |
| M3 本地 Qwen | 实现离线本地封装、解析和回退；实际运行使用确定性 mock | `smoke/lmm.jsonl` |
| M4 两种 DQN | 在独立合成开发场景上各训练 20 回合；在目标种子 42、43 上执行冻结策略 | `rl/`、`rl_evaluation/` |
| M5 批量实验 | 7 种 CPU/mock 对照 × 2 种子 × 3 预算，共 42 次；冻结 RL 12 次；配置消融 11 次 | `heuristic/`、`rl_evaluation/`、`ablations/` |

本地 `uv venv --system-site-packages` 成功。PyPI 与阿里镜像的 pytest 安装连接超时，随后用同一套可由 pytest 发现的标准库测试运行，共 **19 项通过**。服务器连接先遇到环境默认 SSH 配置权限错误，使用 `-F /dev/null` 重试后目标端口 22 返回 `Network is unreachable`。本地也未挂载服务器数据目录，目标服务器的 uv/Python 3.10、真实 HongHu、Qwen、SLIC 和 CUDA 运行尚未核验。

早期联调捕获两类问题。第一，谱工具产生的 NumPy 布尔值无法进入默认 JSON 序列化，导致 StitchedBaseline 中断。已统一 JSON 转换，并补了真实 Stitched 轨迹测试。第二，启发式排序不断处理新区域，挤出已经获得证据的候选，造成 smoke 用完步骤却没有查询专家。已为待验证候选保留短名单位置，测试要求产生实际工具与专家调用。两处修复后重跑包含下列日志的完整本地验证流程。

## 复现命令

从解压后的项目根目录执行：

```bash
export PYTHONPATH="$PWD/src"
python -m unittest discover -s tests -v
bash scripts/run_smoke.sh configs/smoke.yaml --lmm-log --out outputs/reproduced/smoke
bash scripts/train_rl.sh configs/smoke.yaml --episodes 20 --out outputs/reproduced/rl/aea.npz
bash scripts/train_rl.sh configs/smoke.yaml --method stitched --episodes 20 --out outputs/reproduced/rl/stitched.npz
bash scripts/eval.sh configs/smoke.yaml --budgets 0 2 4 --seeds 42 43 --out outputs/reproduced/heuristic
bash scripts/eval.sh configs/smoke.yaml --budgets 0 2 4 --seeds 42 43 --methods aea stitched \
  --checkpoint outputs/reproduced/rl/aea.npz --stitched-checkpoint outputs/reproduced/rl/stitched.npz \
  --out outputs/reproduced/rl_evaluation
AEA_ABLATION_OUT=outputs/reproduced/ablations AEA_Q_CHECKPOINT=outputs/reproduced/rl/aea.npz \
  bash scripts/run_ablations.sh configs/smoke.yaml --budgets 4
```

## 合成数据实测结果

单次 AEA smoke 执行 16 步，完成 4 次专家交互及 12 次主动工具调用，实际专家成本为 4。该次评测覆盖 24 个区域，未知聚类准确率为 1.000，估计未知类数为 3，评测真实未知类数为 2。

下表为专家预算为 4 时的两个合成种子均值。

| 策略 | 未知类 ACC | K 误差 | 假新类率 | 专家实际开销 | 工具调用数 |
|---|---:|---:|---:|---:|---:|
| 启发式 · agcd | 0.833 | 3.000 | 1.000 | 4.000 | 0.000 |
| 启发式 · stitched | 0.833 | 3.000 | 1.000 | 4.000 | 12.000 |
| 启发式 · fixed | 1.000 | 2.000 | 1.000 | 4.000 | 12.000 |
| 启发式 · aea | 1.000 | 2.000 | 1.000 | 4.000 | 12.000 |
| 冻结 DQN · aea | 1.000 | 3.000 | 1.000 | 0.000 | 15.500 |
| 冻结 DQN · stitched | 1.000 | 1.500 | 1.000 | 4.000 | 12.000 |

合成夹具上多个方法的未知类 ACC 饱和，固定工具流程与启发式 AEA 的预算 4 结果持平。冻结 AEA DQN 在这两个目标种子中选择了低成本工具且未消费专家预算，未知类 K 误差更大。表中方法的受控漂移/混合假新类率仍为 1.000。当前证据支持工程调用链的可运行性，未观察到自适应证据选择或 RL 降低假新类率的收益。

评测 CSV、配置指纹、轨迹、类别图、回放日志与三套预算曲线保留在交付包内。表中数值与本地验证数据绑定，真实农业场景结果需按 README 的服务器命令重新获取。
