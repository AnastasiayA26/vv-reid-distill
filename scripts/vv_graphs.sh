#!/usr/bin/env bash
# Run only after training / regular benchmarks have finished.
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
PY="${PYTHON:-vendor/sku-reid/.venv/bin/python}"
for model in repvit resnet50_kd1 convnext teacher; do
    if [ ! -s "results/vv/graph_${model}.json" ]; then
        "$PY" tools/vv_bench.py "$model" --graph
    fi
done
echo "GRAPH_DONE $(date -u +%T)"
