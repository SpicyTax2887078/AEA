#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
config="${1:-configs/honghu_12_10.yaml}"
if [[ $# -gt 0 ]]; then shift; fi
output="${AEA_ABLATION_OUT:-outputs/ablations/$(date -u +%Y%m%dT%H%M%SZ)}"
for overlay in full no_lmm no_conflict no_counterfactual no_rl label_only_expert no_memory rgb_only rgb_fc rgb_fc_spectrum rgb_fc_spectrum_attrs; do
  extra=()
  if [[ "$overlay" != no_rl && -n "${AEA_Q_CHECKPOINT:-}" ]]; then
    extra=(--checkpoint "$AEA_Q_CHECKPOINT")
  fi
  "$AEA_PYTHON" -m aea.cli evaluate --config "$config" --override "configs/ablations/$overlay.yaml" \
    --methods aea --out "$output/$overlay" "${extra[@]}" "$@"
done
