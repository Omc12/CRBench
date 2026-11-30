#!/usr/bin/env bash
# Runs the SnapKV capture-ablation configs one at a time (about 2 hours on an
# RTX 4070 SUPER). Only one copy may run: two jobs sharing the GPU spill each
# other into host memory and invalidate every timing.
set -u
cd "$(dirname "$0")/../.."
LOCK=benchmarks/ablation_snapkv/.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another run holds $LOCK; exiting"; exit 1; fi
trap 'rmdir "$LOCK"' EXIT
for c in qwen7b_fixed qwen7b_views e4b_views e4b_fixed; do
  echo "=== $c $(date)"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONPATH=. PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 py -m crbench.cli run --config benchmarks/ablation_snapkv/$c.yaml > benchmarks/ablation_snapkv/$c.log 2>&1
  echo "=== $c exit $? $(date)"
done
