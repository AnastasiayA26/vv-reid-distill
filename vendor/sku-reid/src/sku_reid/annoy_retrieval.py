"""Build and evaluate an Annoy SKU gallery after encoder training.

No Annoy-specific neural training is necessary. Index normalized encoder embeddings
using the angular metric; compare approximate against exact retrieval on held-out
query images. Always use checkpoint-specific preprocessing for both sides.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ManifestDataset


def angular_to_cosine(distance: float | np.ndarray):
    """Annoy angular distance on unit vectors -> cosine similarity."""
    return 1.0 - np.asarray(distance) ** 2 / 2.0


def _annoy_class():
    try:
        from annoy import AnnoyIndex
    except ImportError as exc:
        raise RuntimeError('Annoy support requires `uv sync --extra annoy`') from exc
    return AnnoyIndex


def _load_model(checkpoint: Path, requested_device: str):
    from .models import SKUEncoder, encoder_from_checkpoint, load_encoder_state
    from .train import resolve_device
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    device = resolve_device(requested_device)
    model = encoder_from_checkpoint(ckpt)
    load_encoder_state(model, ckpt['model'])
    model = model.to(device).eval()
    cfg = ckpt.get('config', {}).get('data', {})
    return ckpt, cfg, model, device


def _make_dataset(manifest: Path, split: str, cfg: dict):
    return ManifestDataset(
        manifest=manifest, split=split, image_size=int(cfg.get('image_size', 224)),
        train=False, mean=cfg.get('mean', [0.485, 0.456, 0.406]),
        std=cfg.get('std', [0.229, 0.224, 0.225]),
        preprocessing=cfg.get('preprocessing'),
        source_allowlist=cfg.get('source_allowlist'),
        require_masked=bool(cfg.get('require_masked', False)),
        reprocess_preprocessed=bool(cfg.get('reprocess_preprocessed', False)),
    )


@torch.inference_mode()
def _embed(model, device, ds, batch_size: int, workers: int):
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                    pin_memory=(device.type == 'cuda'))
    vectors = []
    for images, _, _, _ in tqdm(dl, desc='encode'):
        z = model(images.to(device, non_blocking=True)).float()
        z = torch.nn.functional.normalize(z, dim=-1)
        vectors.append(z.cpu().numpy().astype(np.float32))
    return np.concatenate(vectors, axis=0)


def build(args):
    AnnoyIndex = _annoy_class()
    ckpt, cfg, model, device = _load_model(args.checkpoint, args.device)
    ds = _make_dataset(args.manifest, args.split, cfg)
    vectors = _embed(model, device, ds, args.batch_size, args.workers)
    index = AnnoyIndex(vectors.shape[1], 'angular')
    for idx, z in enumerate(vectors):
        index.add_item(idx, z.tolist())
    index.build(int(args.trees), n_jobs=int(args.index_workers))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    index.save(str(args.output))
    np.save(args.output.with_suffix('.embeddings.npy'), vectors)
    gallery = ds.df[['sku_id', 'path']].to_dict('records')
    info = {
        'metric': 'angular', 'normalized': True, 'embedding_dim': vectors.shape[1],
        'num_trees': int(args.trees), 'checkpoint': str(args.checkpoint.resolve()),
        'model_name': ckpt['model_name'], 'gallery_manifest': str(args.manifest.resolve()),
        'gallery_split': args.split, 'preprocessing': {
            'image_size': cfg.get('image_size', 224),
            'mean': cfg.get('mean', [0.485, 0.456, 0.406]),
            'std': cfg.get('std', [0.229, 0.224, 0.225]),
            'letterbox': cfg.get('preprocessing'),
        },
        'gallery': gallery,
    }
    args.output.with_suffix('.metadata.json').write_text(json.dumps(info, indent=2))
    print(f'Annoy: {len(gallery)} embeddings / {len(set(g["sku_id"] for g in gallery))} SKUs, '
          f'{args.trees} trees -> {args.output}')


def evaluate(args):
    AnnoyIndex = _annoy_class()
    meta = json.loads(args.index.with_suffix('.metadata.json').read_text())
    ckpt, cfg, model, device = _load_model(args.checkpoint, args.device)
    preproc = {
        'image_size': cfg.get('image_size', 224),
        'mean': cfg.get('mean', [0.485, 0.456, 0.406]),
        'std': cfg.get('std', [0.229, 0.224, 0.225]),
        'letterbox': cfg.get('preprocessing'),
    }
    if preproc != meta['preprocessing'] or ckpt['model_name'] != meta['model_name']:
        raise ValueError('Checkpoint preprocessing or model differs from gallery index! Rebuild index.')
    ds = _make_dataset(args.manifest, args.split, cfg)
    if args.limit and len(ds.df) > args.limit:
        # Deterministic subset for manageable benchmarking; preserve ids/targets.
        sel = np.linspace(0, len(ds.df) - 1, args.limit, dtype=int)
        ds.df = ds.df.iloc[sel].reset_index(drop=True)
        ds.preprocessed_boxes = [ds.preprocessed_boxes[int(i)] for i in sel]
        ds.reprocess_preprocessed = [ds.reprocess_preprocessed[int(i)] for i in sel]
        ds.targets = [ds.targets[int(i)] for i in sel]
        ds.targets = [ds.targets[int(i)] for i in sel]
    queries = _embed(model, device, ds, args.batch_size, args.workers)
    gallery = meta['gallery']
    labels = [g['sku_id'] for g in gallery]
    known = set(labels)
    index = AnnoyIndex(int(meta['embedding_dim']), 'angular')
    if not index.load(str(args.index)):
        raise RuntimeError(f'Cannot load {args.index}')
    ids = ds.df.sku_id.astype(str).tolist()
    exact_vectors = np.load(args.index.with_suffix('.embeddings.npy'), mmap_mode='r')
    good, known_count, unknown_accepted, unknown_count, exact_agreement = 0, 0, 0, 0, 0
    similarities = []
    for q, true_id in tqdm(zip(queries, ids), total=len(ids), desc='annoy eval'):
        closest, dists = index.get_nns_by_vector(q.tolist(), 1, search_k=args.search_k, include_distances=True)
        nearest_id = labels[closest[0]]
        similarity = float(angular_to_cosine(dists[0]))
        similarities.append(similarity)
        accepted = args.cosine_threshold is None or similarity >= args.cosine_threshold
        if true_id in known:
            known_count += 1
            good += int(nearest_id == true_id and accepted)
        else:
            unknown_count += 1
            unknown_accepted += int(accepted)
        if args.exact_comparison:
            sims = exact_vectors @ q
            exact_label = labels[int(np.argmax(sims))]
            exact_agreement += int(exact_label == nearest_id)
    result = {
        'known_queries': known_count,
        'unknown_queries': unknown_count,
        'known_recall_at_1': (good / known_count if known_count else None),
        'unknown_false_accept_rate': (unknown_accepted / unknown_count if unknown_count else None),
        'mean_top1_cosine': float(np.mean(similarities)),
        'threshold': args.cosine_threshold,
        'search_k': args.search_k,
        'annoy_vs_exact_top1_identity_agreement': (exact_agreement / len(ids) if args.exact_comparison else None),
    }
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description='Post-training Annoy retrieval benchmark for masked SKU cutouts')
    subs = parser.add_subparsers(dest='command', required=True)
    b = subs.add_parser('build')
    b.add_argument('--checkpoint', type=Path, required=True)
    b.add_argument('--manifest', type=Path, required=True)
    b.add_argument('--split', default='train')
    b.add_argument('--output', type=Path, default=Path('artifacts/sku.ann'))
    b.add_argument('--trees', type=int, default=50)
    b.add_argument('--index-workers', type=int, default=-1)
    e = subs.add_parser('eval')
    e.add_argument('--index', type=Path, required=True)
    e.add_argument('--checkpoint', type=Path, required=True)
    e.add_argument('--manifest', type=Path, required=True)
    e.add_argument('--split', default='val')
    e.add_argument('--search-k', type=int, default=-1)
    e.add_argument('--cosine-threshold', type=float, default=None)
    e.add_argument('--exact-comparison', action='store_true')
    e.add_argument('--limit', type=int, default=2000, help='Limit evaluation queries (0 = all)')
    for cmd in (b, e):
        cmd.add_argument('--device', default='cuda')
        cmd.add_argument('--workers', type=int, default=4)
        cmd.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if args.command == 'build':
        if args.trees <= 0:
            parser.error('--trees must be positive')
        build(args)
    else:
        if args.cosine_threshold is not None and not (-1 <= args.cosine_threshold <= 1):
            parser.error('--cosine-threshold must be between -1 and 1')
        evaluate(args)


if __name__ == '__main__':
    main()
