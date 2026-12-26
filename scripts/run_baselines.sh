#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
config="${1:-configs/honghu_12_10.yaml}"
if [[ $# -gt 0 ]]; then shift; fi
exec "$AEA_PYTHON" -m aea.cli evaluate --config "$config" --methods hypercasr gcd prism agcd stitched fixed "$@"
