"""Reproducible identity-disjoint SKU evaluation on GT-masked product cutouts.

An unseen SKU is not part of training, training validation, the target-domain
checkpoint evaluator, or the learnable class proxies. The gallery may contain
reference images of unseen identities: this is *instance retrieval* evaluation,
not zero-shot recognition with an empty reference gallery.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
from torch.utils.data import Subset

from .data import ManifestDataset, filter_masked_sources


def select_unseen_skus(
    manifest: str | Path, *, sources: list[str], fraction: float = 0.05,
    seed: int = 42, train_split: str = 'train', query_split: str = 'val',
    require_masked: bool = True, min_gallery_images: int = 1,
    min_query_images: int = 1,
) -> dict:
    """Sample identity labels having disjoint reference/query paths.

    Namespacing/canonical IDs in sku_id are authoritative. The caller must
    resolve genuine cross-source duplicates BEFORE preparing this split.
    """
    if not (0 < fraction < 1):
        raise ValueError('unseen_evaluation.fraction must be between 0 and 1')
    if not sources:
        raise ValueError('unseen_evaluation.sources must specify at least one dataset')
    if min_gallery_images < 1 or min_query_images < 1:
        raise ValueError('unseen_evaluation.min_*_images must be >= 1')
    if train_split == query_split:
        raise ValueError('Unseen gallery and query splits must differ')

    manifest = Path(manifest)
    df = pd.read_csv(manifest, keep_default_na=False, dtype={'sku_id': str, 'source': str})
    df = filter_masked_sources(df, source_allowlist=sources,
                               require_masked=require_masked, manifest=manifest)
    df = df[df['split'].astype(str).isin([train_split, query_split])]
    eligible = []
    for sku, group in df.groupby('sku_id', sort=True):
        refs = set(group[group['split'] == train_split]['path'].astype(str))
        queries = set(group[group['split'] == query_split]['path'].astype(str))
        # Same file may be duplicated under multiple manifest rows or splits.
        if refs & queries:
            continue
        if len(refs) >= min_gallery_images and len(queries) >= min_query_images:
            eligible.append(str(sku))
    if not eligible:
        raise ValueError(
            f'No SKUs in {manifest} ({sources}) have at least {min_gallery_images} '
            f'disjoint {train_split} gallery image(s) and {min_query_images} '
            f'{query_split} query image(s). Import your cutouts with --val-fraction 0.20 '
            'and use SKUs with multiple real photos.'
        )
    rng = random.Random(seed)
    rng.shuffle(eligible)
    n = max(1, round(len(eligible) * fraction))
    chosen = sorted(eligible[:n])
    return {
        'version': 1,
        'manifest': str(manifest),
        'sources': list(sources),
        'fraction_requested': fraction,
        'eligible_skus': len(eligible),
        'heldout_skus': chosen,
        'heldout_count': len(chosen),
        'seed': seed,
        'gallery_split': train_split,
        'query_split': query_split,
        'min_gallery_images': min_gallery_images,
        'min_query_images': min_query_images,
    }


def save_unseen_split(details: dict, destination: str | Path) -> None:
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding='utf-8')


def per_sku_subset(dataset, max_per_sku: int | None, *, seed: int = 42):
    """Deterministically cap reference count per SKU without changing labels."""
    if max_per_sku is None:
        return dataset
    if max_per_sku < 1:
        raise ValueError('gallery_max_per_sku must be >= 1')
    groups = dataset.df.groupby('sku_id', sort=True).indices
    rng = random.Random(seed)
    chosen = []
    for sku in sorted(groups):
        inds = list(map(int, groups[sku]))
        rng.shuffle(inds)
        chosen.extend(sorted(inds[:max_per_sku]))
    return Subset(dataset, sorted(chosen))


def make_unseen_sets(
    common: dict, holdout_details: dict, *,
    gallery_manifest: str | Path,
    query_manifest: str | Path,
    sources: list[str],
    include_seen_distractors: bool = True,
    gallery_max_per_sku: int | None = 5,
    seed: int = 42,
):
    """Return (unseen_gallery, unseen_queries, seen_distractor_gallery).

    The returned datasets use precisely the normal validation preprocessing.
    All queries are unseen identities, even when seen distractors are enabled.
    """
    heldout = set(holdout_details['heldout_skus'])
    base = dict(common)
    base.update(source_allowlist=sources, require_masked=common.get('require_masked', False))
    gallery = ManifestDataset(
        **{**base, 'manifest': gallery_manifest},
        split=holdout_details['gallery_split'], train=False,
        include_sku_ids=heldout,
    )
    queries = ManifestDataset(
        **{**base, 'manifest': query_manifest},
        split=holdout_details['query_split'], train=False,
        include_sku_ids=heldout,
    )
    shared_paths = set(gallery.df.path.astype(str)) & set(queries.df.path.astype(str))
    if shared_paths:
        raise ValueError(f'Unseen gallery/query share {len(shared_paths)} file(s)')
    gallery = per_sku_subset(gallery, gallery_max_per_sku, seed=seed)
    distractors = None
    if include_seen_distractors:
        distractors = ManifestDataset(
            **{**base, 'manifest': gallery_manifest},
            split=holdout_details['gallery_split'], train=False,
            exclude_sku_ids=heldout,
        )
        distractors = per_sku_subset(distractors, gallery_max_per_sku, seed=seed)
    return gallery, queries, distractors


def get_subset_ids(dataset) -> list[str]:
    from torch.utils.data import Subset
    if isinstance(dataset, Subset):
        return [str(dataset.dataset.df.iloc[i].sku_id) for i in dataset.indices]
    return dataset.df.sku_id.astype(str).tolist()


def evaluate_unseen(model, device, gallery, queries, distractors, *,
                    batch_size: int = 128, workers: int = 4, top_k: int = 5,
                    backend: str = 'exact', threshold: float | None = None,
                    positive_annoy_distance_limit: float = 0.8,
                    max_annoy_distance: float | None = None):
    """Reference-to-query evaluation for never-trained SKU identities."""
    from .pipeline_eval import encode_dataset, retrieval_report
    import numpy as np

    gallery_vectors = [encode_dataset(model, gallery, device, batch_size, workers)]
    gallery_ids = [get_subset_ids(gallery)]
    if distractors is not None:
        gallery_vectors.append(encode_dataset(model, distractors, device, batch_size, workers))
        gallery_ids.append(get_subset_ids(distractors))
    qvec = encode_dataset(model, queries, device, batch_size, workers)
    gvec = np.concatenate(gallery_vectors, axis=0)
    gids = [x for seq in gallery_ids for x in seq]
    qids = get_subset_ids(queries)
    report, rows = retrieval_report(gvec, gids, qvec, qids,
                                    top_k=top_k, backend=backend, threshold=threshold,
                                    positive_annoy_distance_limit=positive_annoy_distance_limit,
                                    max_annoy_distance=max_annoy_distance)
    if report['known_queries'] != len(qids):
        raise RuntimeError('Unseen queries lack reference gallery images')
    return {
        'unseen_recall_at_1': report['known_recall_at_1_with_rejection'],
        'unseen_recall_at_k': report['known_recall_at_k_without_rejection'],
        'unseen_num_skus': len(set(qids)),
        'unseen_gallery_skus': report['gallery_skus'],
        'unseen_query_images': len(qids),
        'unseen_mean_positive_cosine': report['known_mean_positive_cosine'],
        'unseen_mean_nearest_negative_cosine': report['known_mean_nearest_negative_cosine'],
        'unseen_mean_cosine_margin': report['known_mean_cosine_margin'],
        'unseen_cosine_margin_p10': report['known_cosine_margin_p10'],
        'unseen_positive_annoy_distance_p90': report['known_positive_annoy_distance_p90'],
        'unseen_positive_annoy_distance_p95': report['known_positive_annoy_distance_p95'],
        'unseen_positive_within_annoy_limit_rate': report['known_positive_within_annoy_limit_rate'],
        'unseen_correct_within_annoy_limit_rate': report['known_correct_within_annoy_limit_rate'],
    }, rows
