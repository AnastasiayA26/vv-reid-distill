"""Evaluate SKU retrieval as deployed: separate reference gallery vs query cutouts.

Unlike val-to-val retrieval, every query is compared against reference/gallery
images, with optional cosine rejection and exact vs Annoy retrieval backends.
All images pass through the checkpoint's saved preprocessing configuration.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ManifestDataset
from .models import SKUEncoder, encoder_from_checkpoint, load_encoder_state
from .train import resolve_device


def _dataset(manifest: Path, split: str, dcfg: dict, sources: list[str] | None):
    return ManifestDataset(
        manifest=manifest,
        split=split,
        image_size=int(dcfg.get('image_size', 224)),
        train=False,
        mean=dcfg.get('mean', [0.485, 0.456, 0.406]),
        std=dcfg.get('std', [0.229, 0.224, 0.225]),
        preprocessing=dcfg.get('preprocessing'),
        source_allowlist=sources if sources is not None else dcfg.get('source_allowlist'),
        require_masked=bool(dcfg.get('require_masked', False)),
        reprocess_preprocessed=bool(dcfg.get('reprocess_preprocessed', False)),
    )


@torch.inference_mode()
def encode_dataset(model, ds: ManifestDataset, device: torch.device, batch_size: int, workers: int) -> np.ndarray:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == 'cuda')
    outputs = []
    model.eval()
    for images, _, _, _ in loader:
        out = model(images.to(device, non_blocking=True)).float()
        outputs.append(torch.nn.functional.normalize(out, dim=-1).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)


def retrieval_report(
    gallery_vec: np.ndarray,
    gallery_ids: list[str],
    query_vec: np.ndarray,
    query_ids: list[str],
    threshold: float | None = None,
    top_k: int = 5,
    backend: str = 'exact',
    annoy_trees: int = 50,
    annoy_search_k: int = -1,
    query_paths: list[str] | None = None,
    query_sources: list[str] | None = None,
    positive_annoy_distance_limit: float = 0.8,
    max_annoy_distance: float | None = None,
) -> tuple[dict, list[dict]]:
    """Gallery/query identity retrieval, deduplicated at SKU level.

    Returns metrics and rows; unknown IDs are used for open-set false accept.
    Both backends aggregate the maximum cosine score per candidate SKU.
    """
    if gallery_vec.ndim != 2 or query_vec.ndim != 2 or gallery_vec.shape[1] != query_vec.shape[1]:
        raise ValueError('gallery and query embeddings must have the same dimension')
    if not len(gallery_vec) or not len(query_vec):
        raise ValueError('gallery and query must not be empty')
    if len(gallery_ids) != len(gallery_vec) or len(query_ids) != len(query_vec):
        raise ValueError('image/identity count mismatch')
    if top_k < 1 or backend not in ('exact', 'annoy'):
        raise ValueError('Invalid top_k or backend')
    if threshold is not None and not -1 <= threshold <= 1:
        raise ValueError('Cosine threshold must be in [-1,1]')
    if not 0 < positive_annoy_distance_limit <= 2:
        raise ValueError('positive_annoy_distance_limit must be in (0, 2]')
    if max_annoy_distance is not None:
        if not 0 < max_annoy_distance <= 2:
            raise ValueError('max_annoy_distance must be in (0, 2]')
        if threshold is not None:
            raise ValueError('Specify either cosine threshold or max_annoy_distance, not both')
        threshold = 1.0 - max_annoy_distance ** 2 / 2.0
    gallery_vec = gallery_vec.astype(np.float32, copy=False)
    query_vec = query_vec.astype(np.float32, copy=False)
    gallery_vec /= np.maximum(np.linalg.norm(gallery_vec, axis=1, keepdims=True), 1e-12)
    query_vec /= np.maximum(np.linalg.norm(query_vec, axis=1, keepdims=True), 1e-12)
    class_names = sorted(set(map(str, gallery_ids)))
    cls_to_idx = {name: i for i, name in enumerate(class_names)}
    labels = np.asarray([cls_to_idx[str(x)] for x in gallery_ids])
    index = None
    if backend == 'annoy':
        try:
            from annoy import AnnoyIndex
        except ImportError as exc:
            raise RuntimeError('Run `uv sync --extra annoy` for Annoy evaluation') from exc
        index = AnnoyIndex(gallery_vec.shape[1], 'angular')
        for i, v in enumerate(gallery_vec):
            index.add_item(i, v.tolist())
        index.build(annoy_trees)

    rows = []
    per_source = defaultdict(lambda: {'correct': 0, 'known': 0})
    topk_hit = 0
    known_count = unknown_count = accepted_known = correct_known = rejected_unknown = 0
    positive_scores, wrong_scores, target_margins = [], [], []
    positive_annoy_distances = []
    positive_within_limit = 0
    correct_within_limit = 0
    for qi, (q, actual) in enumerate(zip(query_vec, query_ids)):
        true_sku = str(actual)
        is_known = true_sku in cls_to_idx
        if backend == 'exact':
            similarities = gallery_vec @ q
            per_class = np.full(len(class_names), -np.inf, dtype=np.float32)
            np.maximum.at(per_class, labels, similarities)
        else:
            # Retrieve more images than SKUs because several gallery images may
            # correspond to the same identity. This is still approximate search.
            search_count = min(len(gallery_ids), max(top_k * 20, 100))
            neighbors, distances = index.get_nns_by_vector(q.tolist(), search_count,
                                                             search_k=annoy_search_k, include_distances=True)
            per_class = np.full(len(class_names), -np.inf, dtype=np.float32)
            if neighbors:
                cosines = 1.0 - np.square(np.asarray(distances, dtype=np.float32)) / 2.0
                np.maximum.at(per_class, labels[np.asarray(neighbors)], cosines)
        k = min(top_k, len(class_names))
        best_idx = np.argpartition(-per_class, k - 1)[:k]
        best_idx = best_idx[np.argsort(-per_class[best_idx], kind='stable')]
        names = [class_names[int(i)] for i in best_idx]
        scores = [float(per_class[i]) for i in best_idx]
        best_score = scores[0]
        accepted = threshold is None or best_score >= threshold
        predicted = names[0] if accepted else None
        correct = predicted == true_sku
        src = str(query_sources[qi]) if query_sources is not None else 'all'
        if is_known:
            known_count += 1
            accepted_known += int(accepted)
            correct_known += int(correct)
            topk_hit += int(true_sku in names)
            per_source[src]['known'] += 1
            per_source[src]['correct'] += int(correct)
            # Exact retrieval has a score for every SKU, including correct
            # identities that do not enter top_k. For Annoy, absent identities
            # are missing observations, not evidence of low cosine.
            pos_score = float(per_class[cls_to_idx[true_sku]])
            other_scores = per_class.copy()
            other_scores[cls_to_idx[true_sku]] = -np.inf
            neg_score = float(np.max(other_scores))
            if np.isfinite(pos_score):
                pos_distance = float(np.sqrt(max(0.0, 2.0 - 2.0 * pos_score)))
                positive_annoy_distances.append(pos_distance)
                passed_distance = pos_distance <= positive_annoy_distance_limit
                positive_within_limit += int(passed_distance)
                correct_within_limit += int(passed_distance and names[0] == true_sku)
            if np.isfinite(pos_score) and np.isfinite(neg_score):
                positive_scores.append(pos_score)
                wrong_scores.append(neg_score)
                target_margins.append(pos_score - neg_score)
        else:
            unknown_count += 1
            rejected_unknown += int(not accepted)
        rows.append({
            'query_path': str(query_paths[qi]) if query_paths is not None else str(qi),
            'source': src, 'true_sku': true_sku, 'present_in_gallery': is_known,
            'predicted_sku': predicted or '', 'accepted': bool(accepted), 'correct': bool(correct),
            'top1_sku': names[0], 'top1_cosine': best_score,
            'top1_annoy_distance': float(np.sqrt(max(0, 2 - 2 * best_score))),
            'true_sku_best_cosine': pos_score if is_known else None,
            'true_sku_best_annoy_distance': (float(np.sqrt(max(0, 2 - 2 * pos_score)))
                                              if is_known and np.isfinite(pos_score) else None),
            'true_sku_within_annoy_limit': (bool(pos_distance <= positive_annoy_distance_limit)
                                             if is_known and np.isfinite(pos_score) else False),
            'top2_sku': names[1] if len(names) > 1 else '',
            'top2_cosine': scores[1] if len(scores) > 1 else None,
            'top1_top2_margin': best_score - scores[1] if len(scores) > 1 else None,
            'topk_skus': json.dumps(names), 'topk_cosines': json.dumps(scores),
        })
    metrics = {
        'backend': backend, 'gallery_images': len(gallery_ids), 'gallery_skus': len(class_names),
        'queries': len(query_ids), 'known_queries': known_count, 'unknown_queries': unknown_count,
        'known_recall_at_1_with_rejection': correct_known / known_count if known_count else None,
        'known_recall_at_k_without_rejection': topk_hit / known_count if known_count else None,
        'known_query_accept_rate': accepted_known / known_count if known_count else None,
        'unknown_false_accept_rate': 1 - rejected_unknown / unknown_count if unknown_count else None,
        'threshold': threshold,
        'known_mean_positive_cosine': float(np.mean(positive_scores)) if positive_scores else None,
        'known_mean_nearest_negative_cosine': float(np.mean(wrong_scores)) if wrong_scores else None,
        'known_mean_cosine_margin': float(np.mean(target_margins)) if target_margins else None,
        'known_cosine_margin_p10': float(np.percentile(target_margins, 10)) if target_margins else None,
        'known_positive_cosine_p10': float(np.percentile(positive_scores, 10)) if positive_scores else None,
        'known_positive_annoy_distance_p50': float(np.percentile(positive_annoy_distances, 50)) if positive_annoy_distances else None,
        'known_positive_annoy_distance_p90': float(np.percentile(positive_annoy_distances, 90)) if positive_annoy_distances else None,
        'known_positive_annoy_distance_p95': float(np.percentile(positive_annoy_distances, 95)) if positive_annoy_distances else None,
        'known_annoy_distance_limit': positive_annoy_distance_limit,
        # Denominators include all known queries, even if Annoy failed to
        # retrieve any candidate for their true identity.
        'known_positive_within_annoy_limit_rate': positive_within_limit / known_count if known_count else None,
        'known_correct_within_annoy_limit_rate': correct_within_limit / known_count if known_count else None,
        'by_query_source': {src: {'known_queries': v['known'],
                                  'recall_at_1_with_rejection': v['correct'] / v['known']}
                            for src, v in per_source.items() if v['known']},
    }
    return metrics, rows


def main():
    p = argparse.ArgumentParser(description='Evaluate real SKU gallery -> queries (not val self-retrieval)')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--gallery-manifest', type=Path, required=True)
    p.add_argument('--query-manifest', type=Path, required=True)
    p.add_argument('--gallery-split', default='train')
    p.add_argument('--query-split', default='val')
    p.add_argument('--gallery-sources', nargs='+', default=None, help='e.g. custom')
    p.add_argument('--query-sources', nargs='+', default=None, help='e.g. custom')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--threshold', type=float, default=None, help='Cosine similarity threshold')
    group.add_argument('--max-annoy-distance', type=float, default=None,
                       help='Reject if top match Annoy angular distance exceeds this (e.g. 0.8)')
    p.add_argument('--positive-annoy-distance-limit', type=float, default=0.8,
                   help='Diagnostic positive-distance target, separate from retrieval rejection')
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--backend', choices=['exact', 'annoy'], default='exact')
    p.add_argument('--annoy-trees', type=int, default=50)
    p.add_argument('--annoy-search-k', type=int, default=-1)
    p.add_argument('--output-csv', type=Path, default=Path('runs/pipeline_eval.csv'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    device = resolve_device(args.device)
    model = encoder_from_checkpoint(ckpt)
    load_encoder_state(model, ckpt['model'])
    model = model.to(device).eval()
    dcfg = ckpt.get('config', {}).get('data', {})
    gallery = _dataset(args.gallery_manifest, args.gallery_split, dcfg, args.gallery_sources)
    queries = _dataset(args.query_manifest, args.query_split, dcfg, args.query_sources)
    # Prevent artificially inflated scores from overlapping reference/query files.
    shared = set(gallery.df['path']) & set(queries.df['path'])
    if shared:
        raise ValueError(f'Gallery and query sets share {len(shared)} image path(s); use disjoint captures')
    gvec = encode_dataset(model, gallery, device, args.batch_size, args.workers)
    qvec = encode_dataset(model, queries, device, args.batch_size, args.workers)
    metrics, rows = retrieval_report(
        gvec, gallery.df.sku_id.astype(str).tolist(), qvec,
        queries.df.sku_id.astype(str).tolist(), threshold=args.threshold, top_k=args.top_k,
        backend=args.backend, annoy_trees=args.annoy_trees, annoy_search_k=args.annoy_search_k,
        query_paths=queries.df.path.astype(str).tolist(),
        query_sources=queries.df.source.astype(str).tolist() if 'source' in queries.df else None,
        positive_annoy_distance_limit=args.positive_annoy_distance_limit,
        max_annoy_distance=args.max_annoy_distance,
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(metrics, indent=2))
    print(f'Per-query retrieval diagnostics: {args.output_csv}')


if __name__ == '__main__':
    main()
