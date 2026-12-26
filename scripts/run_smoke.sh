#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
config="${1:-configs/smoke.yaml}"
if [[ $# -gt 0 ]]; then shift; fi
exec "$AEA_PYTHON" -m aea.cli smoke --config "$config" "$@"
