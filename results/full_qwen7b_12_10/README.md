# Full HongHu 12/10 Qwen2-VL-7B experiment

Command:

```bash
CUDA_VISIBLE_DEVICES=2 \
HF_HOME=/data1/sunm35/depot/circle_data/hf_home \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTORCH_ALLOC_CONF=expandable_segments:True \
bash scripts/run_aea.sh configs/honghu_12_10.yaml \
  --lmm-backend qwen2-vl-7b --strict-lmm --lmm-log \
  --device cuda --out outputs/full_qwen7b_12_10
```

Key outputs: `calibration.json`, `metrics.json`, `summary.json`, `config.json`, `trajectory.jsonl`, `lmm.jsonl`, `category_memory.json`, `classification_map.npz`, `map_legend.json`.

Metrics: known_acc=0.6937, unknown_acc=0.2640, all_acc=0.6257, NMI=0.5670, ARI=0.2216, novelty_f1=0.4791, k_hat=100, k_true=10, discovery_rate=0.2, coverage=1.0, evidence_traceability=1.0. Steps=200, expert_cost=40, expert_queries=30, tool_calls=170, LMM calls=205, runtime=648.2s.
