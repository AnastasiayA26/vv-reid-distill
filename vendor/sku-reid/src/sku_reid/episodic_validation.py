"""Identity-disjoint loss validation with fixed support and query images.

Held-out identities have no learned loss proxies, so episodic ArcFace uses
support-image prototypes and episodic SoftTriple uses multiple support centers.
Neither metric is numerically interchangeable with the training proxy loss.
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from tqdm import tqdm

from .data import discover_cutout_dataframe, filter_masked_sources


def load_identity_table(*, cutouts_root=None, manifest=None, source_allowlist=None,
                        require_masked=True) -> pd.DataFrame:
    """Match ManifestDataset source filtering, but don't augment or train."""
    if (cutouts_root is None) == (manifest is None):
        raise ValueError('Specify exactly one of cutouts_root or manifest')
    if cutouts_root is not None:
        df = discover_cutout_dataframe(cutouts_root, val_fraction=0)
        source = str(cutouts_root)
    else:
        df = pd.read_csv(manifest, keep_default_na=False,
                         dtype={'sku_id': str, 'source': str})
        source = str(manifest)
    df = filter_masked_sources(df, source_allowlist=source_allowlist,
                               require_masked=require_masked, manifest=source)
    if df.empty:
        raise ValueError('Empty data table for held-out-SKU selection')
    df = df.copy()
    df['sku_id'] = df.sku_id.astype(str)
    df['path'] = df.path.astype(str)
    # A file associated with multiple identities creates label leakage.
    if df.groupby('path').sku_id.nunique().gt(1).any():
        raise ValueError('The same image path is assigned to multiple SKU labels')
    return df


def choose_holdout_skus(table: pd.DataFrame, *, fraction: float, seed: int,
                        support_images: int, min_train_skus: int = 2) -> list[str]:
    if not 0 < fraction < 1:
        raise ValueError('data.val_fraction must be in (0,1) for SKU holdout')
    if support_images < 1:
        raise ValueError('data.val_support_images must be >= 1')
    counts = table.groupby('sku_id').path.nunique()
    eligible = sorted(str(sku) for sku, count in counts.items() if count >= support_images + 1)
    if len(eligible) < 2:
        raise ValueError(f'Need at least 2 SKUs with >= {support_images + 1} distinct images '
                         'to calculate unseen-SKU prototypical ArcFace loss')
    total_classes = table.sku_id.nunique()
    max_holdout = min(len(eligible), int(total_classes) - int(min_train_skus))
    if max_holdout < 2:
        raise ValueError('Not enough remaining SKU classes after identity holdout')
    n = min(max_holdout, max(2, round(total_classes * fraction)))
    return sorted(random.Random(seed).sample(eligible, n))


def support_query_indices(dataset, heldout_skus: list[str], *, support_images: int,
                          seed: int) -> tuple[list[int], list[int], dict]:
    """Choose fixed, disjoint support/query files from a *clean* eval dataset."""
    groups = defaultdict(list)
    for index, row in enumerate(dataset.df.itertuples(index=False)):
        groups[str(row.sku_id)].append((str(row.path), index))
    support, query, manifest = [], [], {}
    for sku in heldout_skus:
        entries = sorted(groups.get(sku, []))
        # Duplicated paths are never independent observations.
        if len({path for path, _ in entries}) != len(entries):
            raise ValueError(f'Held-out SKU {sku!r} has repeated image paths in its manifest')
        if len(entries) < support_images + 1:
            raise ValueError(f'Held-out SKU {sku!r} has only {len(entries)} images; '
                             f'need >= {support_images + 1}')
        digest = hashlib.sha256(f'{seed}:{sku}'.encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], 'big'))
        chosen = set(rng.sample(range(len(entries)), support_images))
        ref_paths, query_paths = [], []
        for pos, (path, index) in enumerate(entries):
            if pos in chosen:
                support.append(index)
                ref_paths.append(path)
            else:
                query.append(index)
                query_paths.append(path)
        manifest[sku] = {'support': sorted(ref_paths), 'query': sorted(query_paths)}
    if len(manifest) < 2 or not query:
        raise ValueError('Unseen-SKU validation requires at least two prototypes and one query')
    return sorted(support), sorted(query), manifest


def make_episodic_loaders(dataset, heldout_skus, *, support_images, seed,
                          batch_size, workers):
    refs, queries, file_map = support_query_indices(
        dataset, heldout_skus, support_images=support_images, seed=seed)
    kwargs = {'batch_size': batch_size, 'shuffle': False,
              'num_workers': workers, 'pin_memory': True,
              'persistent_workers': workers > 0}
    return (DataLoader(Subset(dataset, refs), **kwargs),
            DataLoader(Subset(dataset, queries), **kwargs), file_map)


def arcface_prototype_logits(embeddings: torch.Tensor, prototypes: torch.Tensor,
                             labels: torch.Tensor, *, margin: float, scale: float):
    """Exact ArcFace positive-logit transformation against mean-embedding proxies."""
    cosine = (F.normalize(embeddings.float(), dim=1) @
              F.normalize(prototypes.float(), dim=1).T).clamp(-1 + 1e-7, 1 - 1e-7)
    import math
    sine = (1 - cosine.square()).clamp_min(0).sqrt()
    phi = cosine * math.cos(margin) - sine * math.sin(margin)
    threshold = math.cos(math.pi - margin)
    phi = torch.where(cosine > threshold, phi,
                      cosine - math.sin(math.pi - margin) * margin)
    one_hot = F.one_hot(labels, num_classes=prototypes.shape[0]).to(cosine.dtype)
    return (one_hot * phi + (1 - one_hot) * cosine) * scale


@torch.no_grad()
def evaluate_episodic_arcface_loss(model, support_loader, query_loader, device,
                                   heldout_skus, *, margin: float, scale: float):
    """Return sample-weighted ArcFace-style CE on identity-disjoint query images."""
    model.eval()
    by_sku = defaultdict(list)
    for images, _, _, sku_ids in tqdm(support_loader, desc='held-out SKU support', leave=False):
        z = F.normalize(model(images.to(device, non_blocking=True)).float(), dim=1)
        for item, sku in zip(z, sku_ids):
            by_sku[str(sku)].append(item)
    if set(by_sku) != set(heldout_skus):
        raise ValueError('Held-out-SKU support set missing required identities')
    prototypes = F.normalize(torch.stack([
        torch.stack(by_sku[sku]).mean(dim=0) for sku in heldout_skus]), dim=1)
    label_ids = {name: i for i, name in enumerate(heldout_skus)}
    loss_sum, count = 0.0, 0
    for images, _, _, sku_ids in tqdm(query_loader, desc='held-out SKU ArcFace', leave=False):
        labels = torch.tensor([label_ids[str(sku)] for sku in sku_ids], device=device)
        z = model(images.to(device, non_blocking=True))
        logits = arcface_prototype_logits(z, prototypes, labels, margin=margin, scale=scale)
        loss_sum += F.cross_entropy(logits, labels, reduction='sum').item()
        count += len(labels)
    if count == 0:
        raise ValueError('Held-out-SKU query set is empty')
    return loss_sum / count



def softtriple_prototype_logits(embeddings: torch.Tensor, centers: torch.Tensor,
                                labels: torch.Tensor, *, margin: float, gamma: float,
                                scale: float) -> torch.Tensor:
    """SoftTriple-style logits against [classes, centers, dimension] support prototypes.

    These prototypes come from held-out *support images*, never trained proxies.
    """
    if centers.ndim != 3 or centers.shape[1] < 1:
        raise ValueError('Expected [n_classes, n_centers, embed_dim] support centers')
    if gamma <= 0 or scale <= 0 or not 0 <= margin < 1:
        raise ValueError('Invalid episodic SoftTriple gamma, scale, or margin')
    z = F.normalize(embeddings.float(), dim=1)
    c = F.normalize(centers.float(), dim=-1)
    sims = (z @ c.flatten(0, 1).T).reshape(z.shape[0], c.shape[0], c.shape[1])
    assignment = F.softmax(sims / gamma, dim=-1)
    class_sims = (assignment * sims).sum(dim=-1)
    class_sims = class_sims - F.one_hot(labels.long(), c.shape[0]).to(class_sims.dtype) * margin
    return class_sims * scale


@torch.no_grad()
def evaluate_episodic_softtriple_loss(model, support_loader, query_loader, device,
                                     heldout_skus, *, centers_per_class: int = 3,
                                     margin: float = 0.01, gamma: float = 0.1,
                                     scale: float = 20.0):
    """Unseen-class query loss with multiple deterministic support-derived centers.

    For each class, assign the sorted support embeddings round-robin to K groups;
    mean each group to obtain K fixed prototype centers. Validation always uses
    eval-mode, no augmentation, and does not update parameters.
    """
    if centers_per_class < 1:
        raise ValueError('centers_per_class must be >= 1')
    model.eval()
    by_sku = defaultdict(list)
    for images, _, _, sku_ids in tqdm(support_loader, desc='held-out SoftTriple support', leave=False):
        z = F.normalize(model(images.to(device, non_blocking=True)).float(), dim=1)
        for item, sku in zip(z, sku_ids):
            by_sku[str(sku)].append(item)
    if set(by_sku) != set(heldout_skus):
        raise ValueError('Held-out SoftTriple support set missing required identities')
    n_centers = min(int(centers_per_class), min(map(len, by_sku.values())))
    centers = []
    for sku in heldout_skus:
        groups = [[] for _ in range(n_centers)]
        for i, z in enumerate(by_sku[sku]):
            groups[i % n_centers].append(z)
        centers.append(torch.stack([
            F.normalize(torch.stack(group).mean(0), dim=0) for group in groups]))
    centers = torch.stack(centers)
    label_ids = {sku: index for index, sku in enumerate(heldout_skus)}
    loss_sum, count = 0.0, 0
    for images, _, _, sku_ids in tqdm(query_loader, desc='held-out SoftTriple query', leave=False):
        labels = torch.tensor([label_ids[str(sku)] for sku in sku_ids], device=device)
        z = model(images.to(device, non_blocking=True))
        logits = softtriple_prototype_logits(z, centers, labels, margin=margin,
                                            gamma=gamma, scale=scale)
        loss_sum += F.cross_entropy(logits, labels, reduction='sum').item()
        count += len(labels)
    if count == 0:
        raise ValueError('Held-out SoftTriple query set is empty')
    return loss_sum / count
