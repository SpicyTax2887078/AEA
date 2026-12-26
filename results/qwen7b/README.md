# Qwen2-VL-7B HongHu smoke result

Command:

```bash
CUDA_VISIBLE_DEVICES=0 \
HF_HOME=/data1/sunm35/depot/circle_data/hf_home \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
bash scripts/run_smoke.sh configs/honghu_smoke.yaml \
  --lmm-backend qwen2-vl-7b --strict-lmm --lmm-log \
  --encoder pca --device cuda \
  --max-pool 32 --max-steps 8 --budget 5 \
  --out outputs/run_check/honghu_qwen7b
```

This is a small HongHu smoke run on GPU 0. `unknown_acc=0` because the unknown threshold/newty calibration is not yet done; it is not a model loading failure.
