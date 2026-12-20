#!/usr/bin/env bash
# Portable entry point. Run in a separate experiment directory.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
PY="${PYTHON:-vendor/sku-reid/.venv/bin/python}"
mode="${1:-convnext}"
case "$mode" in
    all|convnext|evaluate) ;;
    *) echo "Usage: bash scripts/vv_start.sh [all|convnext|evaluate]" >&2; exit 2 ;;
esac
if [[ -e results/eval_v2 || -e results/vv || -e results/tables ]]; then
    echo "Use a clean project directory to avoid mixing measurements." >&2
    exit 1
fi
"$PY" - "$mode" <<'PYTHON'
import json
import sys
from pathlib import Path

mode = sys.argv[1]
expected = {Path(p) for p in json.loads(Path("artifacts.json").read_text())["weights"] if p.startswith("runs/")}
if mode == "all":
    expected = set()
elif mode == "convnext":
    expected = {p for p in expected if not p.parent.name.startswith("v2_convnext_")}
actual = set(Path("runs").glob("v2_*/inference.pt"))
if actual != expected:
    raise SystemExit(f"{mode}: check student weights. Missing: {sorted(expected - actual)}, unexpected: {sorted(actual - expected)}")
if mode != "evaluate" and any(Path("runs").glob("v2_*/last.pt")):
    raise SystemExit("Training requires a clean copy without old training checkpoints.")
PYTHON
if [[ "$mode" == evaluate ]]; then
    "$PY" scripts/verify_assets.py
fi
mkdir -p logs results/vv
"$PY" tools/distill.py prepare
"$PY" - <<'PY'
import json
from pathlib import Path
classes=json.loads(Path('splits/checkpoint53_13.json').read_text())['train']
images=[p for c in classes for p in (Path('data/all_stage5_cutouts')/c).glob('*.png')]
assert len(images)==3152 and len(classes)==53
assert len(list(Path('data/all_stage5_cutouts').glob('*/*.png')))==6423
PY
"$PY" tools/vv_bench.py teacher
if [[ "$mode" == evaluate ]]; then
    "$PY" tools/eval_v2.py embed --tag teacher --batch 16
    "$PY" tools/vv_embed.py
    "$PY" tools/eval_v2.py evaluate
    for model in repvit resnet50 resnet50_kd1 convnext; do
        "$PY" tools/vv_bench.py "$model"
    done
    bash scripts/vv_graphs.sh
    "$PY" tools/vv_compare.py --fresh --eval-only
    exit 0
fi
"$PY" tools/distill_v2.py cache --views 16
if [[ "$mode" == all ]]; then
    for arch in repvit_m1_1 resnet50; do
        for seed in 42 43 44; do
            for weight in 0 1 10; do
                "$PY" tools/distill_v2.py train --model "$arch" --seed "$seed" --weight "$weight" --epochs 100
            done
        done
    done
fi
bash scripts/vv_train.sh
bash scripts/vv_graphs.sh
"$PY" tools/vv_compare.py --fresh
