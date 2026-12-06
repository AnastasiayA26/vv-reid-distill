#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-$PWD/vendor/sku-reid/.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p cache results logs
case "${1:-}" in
  prepare)
    "$py" tools/prefetch.py
    "$py" tools/distill.py prepare
    "$py" tools/distill.py cpu-test
    "$py" tools/test_protocol.py
    "$py" tools/distill.py teacher
    ;;
  train-v1|train-v2)
    if [[ "$1" == train-v1 ]]; then
      script=tools/distill.py; epochs=30; prefix=''
    else
      script=tools/distill_v2.py; epochs=100; prefix='v2_'
    fi
    "$py" "$script" cache
    for model in repvit_m1_1 resnet50; do
      for weight in 0 1 10; do
        tag="${prefix}${model}_kd${weight}"
        if [[ -f "runs/$tag/inference.pt" ]]; then
          echo "Используются готовые веса $tag"
          continue
        fi
        "$py" "$script" train --model "$model" --weight "$weight" --epochs "$epochs"
      done
    done
    if [[ "$1" == train-v1 ]]; then "$py" tools/distill.py summary; fi
    ;;
  eval)
    "$py" tools/eval_v2.py embed --tag teacher --batch 16
    for prefix in '' v2_; do
      for model in repvit_m1_1 resnet50; do
        for weight in 0 1 10; do
          "$py" tools/eval_v2.py embed --tag "${prefix}${model}_kd${weight}" --batch 64
        done
      done
    done
    "$py" tools/eval_v2.py evaluate
    ;;
  bench)
    "$py" tools/bench.py
    for model in teacher repvit repvit_reparam resnet50; do
      "$py" tools/mem.py "$model"
    done > results/bench/memory.jsonl
    ;;
  analyze) "$py" tools/analyze.py ;;
  *) echo 'Использование: bash scripts/experiment.sh {prepare|train-v1|train-v2|eval|bench|analyze}' >&2; exit 2 ;;
esac
