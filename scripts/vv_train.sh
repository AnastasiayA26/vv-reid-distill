#!/usr/bin/env bash
# Keep benchmarks isolated, including the teacher run in vv_start.sh.
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
PY="${PYTHON:-vendor/sku-reid/.venv/bin/python}"
mkdir -p configs_exp logs results/vv
stage() {
    echo "$(date -u +%T) $*"
    "$PY" "$@"
}
for model in repvit resnet50; do
    if [ ! -s "results/vv/bench_${model}.json" ]; then stage tools/vv_bench.py "$model"; fi
done
# Encode the teacher once for an exact comparison on the current GPU.
stage tools/eval_v2.py embed --tag teacher --batch 16
stage tools/vv_train.py --seeds 42 43 44 --weights 0 1 10
if [ ! -s results/vv/bench_convnext.json ]; then stage tools/vv_bench.py convnext; fi
if [ ! -s results/vv/bench_resnet50_kd1.json ] && [ -f runs/v2_resnet50_kd1/inference.pt ]; then
    stage tools/vv_bench.py resnet50_kd1
fi
stage tools/vv_embed.py
stage tools/eval_v2.py evaluate
echo "VV_DONE $(date -u +%T)"
