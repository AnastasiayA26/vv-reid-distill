"""Evaluate never-trained SKU identities against a reference gallery."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from .models import SKUEncoder, encoder_from_checkpoint, load_encoder_state
from .train import resolve_device
from .unseen_split import evaluate_unseen, make_unseen_sets


def main():
    ap = argparse.ArgumentParser(description='Evaluate strict unseen SKU holdout')
    ap.add_argument('--checkpoint', required=True, type=Path)
    ap.add_argument('--holdout-json', type=Path, default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--output-csv', type=Path, default=Path('runs/unseen_eval.csv'))
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    dcfg = cfg['data']
    ucfg = cfg.get('unseen_evaluation') or {}
    if not ucfg.get('enabled', False):
        raise ValueError('Checkpoint has no enabled unseen_evaluation configuration')
    split_path = args.holdout_json or args.checkpoint.parent / 'unseen_holdout.json'
    details = json.loads(split_path.read_text(encoding='utf-8'))
    heldout = set(details['heldout_skus'])
    if heldout != set(ckpt.get('unseen_holdout_skus', [])):
        raise ValueError('Holdout file does not match checkpoint identity split')
    if heldout.intersection(ckpt.get('class_to_idx', {})):
        raise ValueError('Holdout contamination: checkpoint trained on unseen identities')
    common = dict(
        manifest=dcfg['manifest'], image_size=int(dcfg.get('image_size', 224)),
        mean=dcfg.get('mean', [0.485, 0.456, 0.406]),
        std=dcfg.get('std', [0.229, 0.224, 0.225]),
        preprocessing=dcfg.get('preprocessing'),
        require_masked=bool(dcfg.get('require_masked', False)),
        reprocess_preprocessed=bool(dcfg.get('reprocess_preprocessed', False)),
    )
    gallery, queries, distractors = make_unseen_sets(
        common, details,
        gallery_manifest=ucfg.get('gallery_manifest', ucfg.get('manifest', dcfg['manifest'])),
        query_manifest=ucfg.get('query_manifest', ucfg.get('manifest', dcfg['manifest'])),
        sources=ucfg.get('sources', ['custom']),
        include_seen_distractors=bool(ucfg.get('include_seen_distractors', True)),
        gallery_max_per_sku=ucfg.get('gallery_max_per_sku', 5),
        seed=int(ucfg.get('seed', cfg.get('seed', 42))),
    )
    model = encoder_from_checkpoint(ckpt)
    load_encoder_state(model, ckpt['model'])
    device = resolve_device(args.device)
    model.to(device).eval()
    metrics, rows = evaluate_unseen(
        model, device, gallery, queries, distractors,
        batch_size=args.batch_size, workers=args.workers,
        top_k=int(ucfg.get('top_k', 5)), backend=ucfg.get('backend', 'exact'),
        threshold=ucfg.get('threshold'),
        positive_annoy_distance_limit=float(ucfg.get('positive_annoy_distance_limit', 0.8)),
        max_annoy_distance=ucfg.get('max_annoy_distance'),
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(metrics, indent=2))
    print(f'Results: {args.output_csv}')


if __name__ == '__main__':
    main()
