"""Evaluate ReID against YOLO *ground-truth segmentation* instances.

NO YOLO model is loaded. Each GT polygon becomes an isolated RGB crop on
black, using the checkpoint's exact resize/letterbox/normalization. YOLO class
names must equal the corresponding custom SKU cutout folder names.

Two evaluations:
  (1) cropped GT instance -> custom SKU reference gallery via exact/Annoy
  (2) per-image target presence/absence using accepted nearest-SKU matches
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from .data import IMG_EXTS
from .inference_check import prepare_image
from .pipeline_eval import _dataset, encode_dataset, retrieval_report
from .models import SKUEncoder, encoder_from_checkpoint, load_encoder_state
from .train import resolve_device


@dataclass(frozen=True)
class Instance:
    image_path: str
    label_path: str
    annotation_index: int
    class_id: int
    sku_id: str
    bbox: tuple[int, int, int, int]
    crop: Image.Image


def yolo_names(raw: object) -> dict[int, str]:
    if isinstance(raw, list):
        items = enumerate(raw)
    elif isinstance(raw, dict):
        items = raw.items()
    else:
        raise ValueError('YOLO data.yaml must have a names list or integer-to-name mapping')
    result = {}
    for idx, name in items:
        if not str(idx).isdigit() or not isinstance(name, (str, int)) or not str(name).strip():
            raise ValueError(f'Invalid YOLO class name entry: {idx!r}: {name!r}')
        key = int(idx)
        if key in result:
            raise ValueError(f'Duplicate YOLO class index {key}')
        result[key] = str(name).strip()
    if not result or len({v.casefold() for v in result.values()}) != len(result):
        raise ValueError('YOLO class names are empty or ambiguous; each name must uniquely identify one SKU')
    return result


def _load_yaml(path: Path) -> dict:
    with path.open(encoding='utf-8') as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f'{path} must contain a YAML mapping')
    return data


def dataset_layout(dataset: Path, split: str, data_yaml: Path | None = None):
    dataset = dataset.resolve()
    meta = (data_yaml or (dataset / 'data.yaml')).resolve()
    if not meta.is_file():
        raise FileNotFoundError(f'Cannot find YOLO class names: {meta} (use --data-yaml)')
    data = _load_yaml(meta)
    names = yolo_names(data.get('names'))
    if split not in ('train', 'val', 'test'):
        raise ValueError('split must be train, val or test')
    spec = data.get(split)
    if isinstance(spec, list):
        if len(spec) != 1:
            raise ValueError('Expected a single YOLO images directory per split')
        spec = spec[0]
    candidates = []
    if spec:
        specified = Path(str(spec))
        if specified.is_absolute():
            candidates.append(specified)
        else:
            base = Path(str(data.get('path', dataset)))
            if not base.is_absolute():
                base = (meta.parent / base).resolve()
            candidates.extend([base / specified, meta.parent / specified, dataset / specified])
            # Some exported Roboflow YAML files use ../valid/images even when
            # their `valid/` directory lives beside data.yaml.
            if str(specified).startswith('../'):
                candidates.append(dataset / str(specified)[3:])
    else:
        candidates.extend([dataset / 'images' / split,
                           dataset / ('valid' if split == 'val' else split) / 'images',
                           dataset / split / 'images'])
    existing = [p.resolve() for p in candidates if p.is_dir()]
    if not existing:
        preview = ', '.join(str(p) for p in candidates)
        raise FileNotFoundError(f'Missing YOLO images split; checked {preview}')
    images = existing[0]
    if images.name == 'images':
        labels = images.parent / 'labels'   # Roboflow train/images, valid/images
    elif images.parent.name == 'images':
        labels = images.parent.parent / 'labels' / images.name  # images/val, labels/val
    else:
        raise ValueError(f'Unsupported YOLO images directory layout: {images}')
    if not labels.is_dir():
        raise FileNotFoundError(f'Missing YOLO GT labels directory: {labels}')
    paths = sorted(p for p in images.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not paths:
        raise ValueError(f'No images under {images}')
    return names, images, labels, paths


def gt_polygon(line: str, *, path: Path, lineno: int) -> tuple[int, list[tuple[float, float]]]:
    parts = line.strip().split()
    if len(parts) == 5:
        raise ValueError(f'{path}:{lineno}: detection-only XYWH box; GT segmentation polygons are required. No YOLO model is used.')
    if len(parts) < 7 or len(parts) % 2 != 1:
        raise ValueError(f'{path}:{lineno}: expected class_id x1 y1 x2 y2 x3 y3 ...')
    try:
        category = int(parts[0])
        xy = [float(x) for x in parts[1:]]
    except ValueError as exc:
        raise ValueError(f'{path}:{lineno}: invalid polygon coordinates or class ID') from exc
    if category < 0 or not all(math.isfinite(x) and 0 <= x <= 1 for x in xy):
        raise ValueError(f'{path}:{lineno}: negative class ID, nonfinite or nonnormalized polygon')
    return category, list(zip(xy[::2], xy[1::2]))


def masked_gt_crop(image: Image.Image, vertices: list[tuple[float, float]]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Use only the annotated polygon, not bbox contents or a predicted mask."""
    original = image.convert('RGB')
    width, height = original.size
    mask = Image.new('L', original.size, 0)
    points = [(min(width - 1, max(0, round(x * width))),
               min(height - 1, max(0, round(y * height)))) for x, y in vertices]
    ImageDraw.Draw(mask).polygon(points, fill=255)
    bbox = mask.getbbox()
    if bbox is None or (bbox[2] - bbox[0]) < 2 or (bbox[3] - bbox[1]) < 2:
        raise ValueError('empty / degenerate YOLO instance segmentation polygon')
    # Apply the true polygon so other products inside the bbox become black.
    product = original.convert('RGBA')
    product.putalpha(mask)
    return product.crop(bbox), bbox


def iter_gt_instances(paths: Iterable[Path], images: Path, labels: Path, names: dict[int, str]):
    """Yield (image_path, [Instance, ...]); includes unlabeled/empty scenes."""
    for image_path in paths:
        label_path = labels / image_path.relative_to(images).with_suffix('.txt')
        instances = []
        if label_path.exists():
            with Image.open(image_path) as opened:
                original = opened.convert('RGB')
            for idx, line in enumerate(label_path.read_text(encoding='utf-8').splitlines()):
                if not line.strip():
                    continue
                category, poly = gt_polygon(line, path=label_path, lineno=idx + 1)
                if category not in names:
                    raise ValueError(f'{label_path}:{idx + 1}: class {category} absent from data.yaml names')
                try:
                    crop, bbox = masked_gt_crop(original, poly)
                except ValueError as exc:
                    raise ValueError(f'{label_path}:{idx + 1}: {exc}') from exc
                instances.append(Instance(str(image_path), str(label_path), idx, category,
                                          'custom::' + names[category], bbox, crop))
        yield image_path, instances


def custom_gallery_files(cutouts: Path) -> tuple[list[Path], list[str]]:
    if not cutouts.is_dir():
        raise FileNotFoundError(f'Missing custom SKU folder: {cutouts}')
    files, classes = [], []
    for directory in sorted(p for p in cutouts.iterdir() if p.is_dir()):
        for path in sorted(directory.rglob('*')):
            if path.is_file() and path.suffix.lower() in IMG_EXTS:
                files.append(path)
                classes.append('custom::' + directory.name)
    if not files:
        raise ValueError(f'No SKU folder/images found under {cutouts}')
    return files, classes


@torch.inference_mode()
def encode_pil(model, images: Iterable[Image.Image], dcfg: dict, device: torch.device,
               batch_size: int) -> np.ndarray:
    """Encode original, non-preprocessed PIL cutouts identically to deployment."""
    model.eval()
    embeddings = []
    batch = []
    def flush():
        if batch:
            x = torch.cat(batch).to(device)
            z = model(x).float()
            embeddings.append(F.normalize(z, dim=-1).cpu().numpy())
            batch.clear()
    for img in images:
        _, tensor = prepare_image(img, dcfg, already_preprocessed=False)
        batch.append(tensor)
        if len(batch) >= batch_size:
            flush()
    flush()
    if not embeddings:
        raise ValueError('No images were encoded')
    return np.concatenate(embeddings).astype(np.float32)


def load_encoder(checkpoint: Path, device_name: str):
    # Only open user-owned/trusted PyTorch checkpoints (pickle can be unsafe).
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    device = resolve_device(device_name)
    model = encoder_from_checkpoint(ckpt)
    load_encoder_state(model, ckpt['model'])
    return model.to(device).eval(), device, ckpt.get('config', {}).get('data', {})


def gallery_embeddings(*, model, device, dcfg: dict, manifest: Path | None,
                       cutouts: Path | None, split: str, batch_size: int, workers: int):
    if manifest is not None:
        ds = _dataset(manifest, split, dcfg, ['custom'])
        gallery = encode_dataset(model, ds, device, batch_size, workers)
        ids = ds.df.sku_id.astype(str).tolist()
        paths = ds.df.path.astype(str).tolist()
        if not all(name.startswith('custom::') for name in ids):
            raise ValueError('Gallery manifest must contain only custom SKU cutouts')
    else:
        paths0, ids = custom_gallery_files(cutouts)
        def load_images():
            for path in paths0:
                with Image.open(path) as image:
                    yield image.copy()
        gallery = encode_pil(model, load_images(), dcfg, device, batch_size)
        paths = list(map(str, paths0))
    return gallery, ids, paths


def scene_presence_report(instances: list[Instance], predictions: list[dict],
                          image_paths: list[Path], candidate_skus: set[str],
                          selected_sku: str | None = None):
    """Check if a target SKU exists in each scene vs accepted GT-crop matches.

    Accepting a wrong item counts as a false positive for that predicted SKU and
    a false negative for the true SKU, matching target-search deployment behavior.
    """
    if selected_sku is not None:
        candidate_skus = {selected_sku}
    true_by_image = defaultdict(set)
    pred_by_image = defaultdict(set)
    localized_by_image = defaultdict(set)
    for item, result in zip(instances, predictions):
        if item.sku_id in candidate_skus:
            true_by_image[item.image_path].add(item.sku_id)
        predicted = result.get('predicted_sku')
        if predicted in candidate_skus and result['accepted']:
            pred_by_image[item.image_path].add(predicted)
            if predicted == item.sku_id:
                localized_by_image[item.image_path].add(predicted)
    per_sku = {sku: Counter({'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}) for sku in candidate_skus}
    scenes = []
    for image in image_paths:
        path = str(image)
        present = true_by_image[path]
        predicted = pred_by_image[path]
        tp, fp, fn = present & predicted, predicted - present, present - predicted
        correctly_localized = localized_by_image[path] & present
        scenes.append({'image_path': path, 'gt_skus': json.dumps(sorted(present)),
                       'predicted_skus': json.dumps(sorted(predicted)),
                       'true_positives': json.dumps(sorted(tp)),
                       'correctly_localized_skus': json.dumps(sorted(correctly_localized)),
                       'false_positives': json.dumps(sorted(fp)),
                       'false_negatives': json.dumps(sorted(fn))})
        for sku in candidate_skus:
            if sku in correctly_localized:
                per_sku[sku]['localized_tp'] += 1
            status = ('tp' if sku in tp else 'fp' if sku in fp else
                      'fn' if sku in fn else 'tn')
            per_sku[sku][status] += 1
    rows = []
    totals = Counter()
    for sku in sorted(candidate_skus):
        c = per_sku[sku]
        totals.update(c)
        rows.append({'sku_id': sku, **c,
                     'precision': c['tp'] / (c['tp'] + c['fp']) if c['tp'] + c['fp'] else None,
                     'recall': c['tp'] / (c['tp'] + c['fn']) if c['tp'] + c['fn'] else None,
                     'localized_recall': c['localized_tp'] / (c['tp'] + c['fn']) if c['tp'] + c['fn'] else None,
                     'absent_false_accept_rate': c['fp'] / (c['fp'] + c['tn']) if c['fp'] + c['tn'] else None})
    summary = {'scenes': len(image_paths), 'evaluated_target_skus': len(candidate_skus),
               'scene_target_tp': totals['tp'], 'scene_target_fp': totals['fp'],
               'scene_target_fn': totals['fn'], 'scene_target_tn': totals['tn'],
               'scene_target_localized_tp': totals['localized_tp'],
               'scene_target_localized_recall': totals['localized_tp'] / (totals['tp'] + totals['fn']) if totals['tp'] + totals['fn'] else None,
               'scene_target_precision': totals['tp'] / (totals['tp'] + totals['fp']) if totals['tp'] + totals['fp'] else None,
               'scene_target_recall': totals['tp'] / (totals['tp'] + totals['fn']) if totals['tp'] + totals['fn'] else None,
               'scene_target_absent_false_accept_rate': totals['fp'] / (totals['fp'] + totals['tn']) if totals['fp'] + totals['tn'] else None}
    return summary, rows, scenes


def _write_csv(path: Path, records: list[dict]):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=sorted({k for r in records for k in r}))
        writer.writeheader()
        writer.writerows(records)


def evaluate(*, checkpoint: Path, dataset: Path, split: str, data_yaml: Path | None,
             gallery_manifest: Path | None, cutouts: Path | None, gallery_split: str,
             backend: str, max_annoy_distance: float, batch_size: int, workers: int,
             device_name: str, top_k: int, trees: int, search_k: int,
             output_dir: Path, target_sku: str | None = None,
             allow_missing_gallery: bool = False, save_failures: int = 32, model_override=None,
             device_override: torch.device | None = None, data_config: dict | None = None):
    names, images_dir, labels_dir, images = dataset_layout(dataset, split, data_yaml)
    if model_override is not None:
        if device_override is None or data_config is None:
            raise ValueError('model_override requires device_override and data_config')
        model, device, dcfg = model_override, device_override, data_config
    else:
        if checkpoint is None:
            raise ValueError('checkpoint is required when no live model is provided')
        model, device, dcfg = load_encoder(checkpoint, device_name)
    gallery, ids, gallery_paths = gallery_embeddings(model=model, device=device, dcfg=dcfg,
        manifest=gallery_manifest, cutouts=cutouts, split=gallery_split,
        batch_size=batch_size, workers=workers)
    # Explicit, safe matching: folder name == YOLO class name (casefold allowed),
    # never fuzzy-merge two visually similar products.
    seen = {}
    for sku in set(ids):
        key = sku.removeprefix('custom::').casefold()
        if key in seen and seen[key] != sku:
            raise ValueError(f'Ambiguous custom folders for SKU {key}: {seen[key]} and {sku}')
        seen[key] = sku
    class_ids = {}
    missing = []
    for i, name in names.items():
        key = name.casefold()
        if key not in seen:
            missing.append(name)
        else:
            class_ids[i] = seen[key]
    if missing and not allow_missing_gallery:
        raise ValueError('YOLO class names without matching custom SKU folders in gallery: ' +
                         ', '.join(missing[:20]) + '. Use --allow-missing-gallery to count them as unknown.')
    if target_sku is not None:
        desired = target_sku.casefold().removeprefix('custom::')
        if desired not in seen:
            raise ValueError(f'Target SKU {target_sku!r} absent from custom gallery')
        target_sku = seen[desired]

    cases, img_paths = [], []
    for path, found in iter_gt_instances(images, images_dir, labels_dir, names):
        img_paths.append(path)
        for obj in found:
            matched_id = class_ids.get(obj.class_id)
            if matched_id is not None:
                # normalize case in `data.yaml` class names to actual folder case
                obj = Instance(obj.image_path, obj.label_path, obj.annotation_index,
                               obj.class_id, matched_id, obj.bbox, obj.crop)
            cases.append(obj)
    if not cases:
        raise ValueError('No YOLO ground-truth segmentation polygons found. Detection boxes are unsupported.')
    # Check data leakage if evaluation images were accidentally reused as refs.
    shared = set(gallery_paths) & {item.image_path for item in cases}
    if shared:
        raise ValueError(f'{len(shared)} validation image(s) also present in reference gallery')
    queries = encode_pil(model, (inst.crop for inst in cases), dcfg, device, batch_size)
    metrics, rows = retrieval_report(gallery.copy(), ids, queries.copy(), [x.sku_id for x in cases],
        max_annoy_distance=max_annoy_distance, top_k=top_k, backend=backend,
        annoy_trees=trees, annoy_search_k=search_k,
        query_paths=[f'{x.image_path}#gt{x.annotation_index}' for x in cases],
        query_sources=['yolo_gt'] * len(cases),
        positive_annoy_distance_limit=max_annoy_distance)
    for obj, row in zip(cases, rows):
        row.update({'image_path': obj.image_path, 'label_path': obj.label_path,
                    'annotation_index': obj.annotation_index, 'gt_class_id': obj.class_id,
                    'gt_class_name': names[obj.class_id],
                    'gt_bbox_xyxy': ','.join(map(str, obj.bbox)),
                    'distance_rejected': not row['accepted']})

    if save_failures < 0:
        raise ValueError('save_failures must be nonnegative')
    failures_saved = 0
    for idx, (obj, row) in enumerate(zip(cases, rows)):
        if row['correct'] or failures_saved >= save_failures:
            continue
        preview, _ = prepare_image(obj.crop, dcfg, already_preprocessed=False)
        outpath = output_dir / 'failures' / f'{idx:06d}.png'
        outpath.parent.mkdir(parents=True, exist_ok=True)
        preview.save(outpath)
        row['failure_preview'] = str(outpath)
        failures_saved += 1
    # Only evaluate scene presence for the YOLO class IDs actually defined in
    # this dataset and supported by the reference gallery.
    candidate_skus = set(class_ids.values())
    scene_metrics, sku_rows, scene_rows = scene_presence_report(cases, rows, img_paths, candidate_skus, target_sku)
    metrics.update(scene_metrics)
    metrics['dataset'] = str(dataset)
    metrics['yolo_split'] = split
    metrics['gt_instances'] = len(cases)
    metrics['missing_gallery_sku_names'] = missing
    metrics['reference_sku_folder_names'] = len(set(ids))
    metrics['failure_previews_saved'] = failures_saved
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / 'gt_instances.csv', rows)
    _write_csv(output_dir / 'scene_presence.csv', scene_rows)
    _write_csv(output_dir / 'per_sku_presence.csv', sku_rows)
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))
    print(f'GT object-level matches: {output_dir / "gt_instances.csv"}')
    print(f'Per-scene targets:       {output_dir / "scene_presence.csv"}')
    print(f'Per-SKU presence:        {output_dir / "per_sku_presence.csv"}')
    return metrics


def main():
    p = argparse.ArgumentParser(description='Validate ReID using YOLO GT segmentation labels; NO YOLO model/inference')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True, help='YOLO dataset root (images/val, labels/val, data.yaml)')
    p.add_argument('--data-yaml', type=Path, help='Explicit YOLO dataset YAML containing names')
    p.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--cutouts', type=Path, help='Original reference cutouts: <folder=class name>/*.png')
    group.add_argument('--gallery-manifest', type=Path, help='Combined manifest; only custom train refs are used')
    p.add_argument('--gallery-split', default='train')
    p.add_argument('--backend', choices=['exact', 'annoy'], default='annoy')
    p.add_argument('--max-annoy-distance', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--trees', type=int, default=50)
    p.add_argument('--search-k', type=int, default=-1)
    p.add_argument('--target-sku', help='Optional single SKU folder name to report scene presence for')
    p.add_argument('--allow-missing-gallery', action='store_true',
                   help='Unknown YOLO names count as unknown queries, not positive matches')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--save-failures', type=int, default=32, help='Save this many wrong/rejected preprocessed GT cutouts; 0 disables')
    p.add_argument('--output-dir', type=Path, default=Path('runs/yolo_gt_eval'))
    a = p.parse_args()
    evaluate(checkpoint=a.checkpoint, dataset=a.dataset, split=a.split,
        data_yaml=a.data_yaml, gallery_manifest=a.gallery_manifest, cutouts=a.cutouts,
        gallery_split=a.gallery_split, backend=a.backend, max_annoy_distance=a.max_annoy_distance,
        batch_size=a.batch_size, workers=a.workers, device_name=a.device,
        top_k=a.top_k, trees=a.trees, search_k=a.search_k, output_dir=a.output_dir,
        target_sku=a.target_sku, allow_missing_gallery=a.allow_missing_gallery,
        save_failures=a.save_failures)


if __name__ == '__main__':
    main()
