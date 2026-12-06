"""Download and prepare several SKU-labeled retail datasets as black-background crops.

Use original annotations as the identity authority; NEVER infer an identity from a
segmentation model, and never merge identities across unrelated datasets.

Public datasets:
  d2s        MVTec D2S: COCO polygon/RLE instance masks (manual licensed download)
  grocery    Klasson's GroceryStoreDataset + Yao et al. binary masks (Zenodo)
  aicity     AI City Track 4: synthetic SKU identity + original binary mask (public Google Drive)
  hope       BOP HOPE: 28 labeled grocery-like objects + visible GT masks (Hugging Face)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .mask_crops import _mask_from_annotation, black_mask_crop, _write_sample, _write_manifest, _resolve_coco_path

EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
GROCERY_IMAGES = 'https://github.com/marcusklasson/GroceryStoreDataset/archive/refs/heads/master.zip'
GROCERY_MASKS = 'https://zenodo.org/records/15581100/files/HierarchicalGroceryStoreDataset%28Segmentation%20Masks%29.zip?download=1'
AICITY_URL = 'https://www.aicitychallenge.org/2023-track4-download/'
AICITY_GDRIVE_FILE_ID = '1mlMnkJ0mBQD0vm6vbLc_zojFTYLNUXB8'
HOPE_REPOSITORY = 'bop-benchmark/hope'
HOPE_VALIDATION_ARCHIVE = 'hope_val_realsense.zip'
D2S_URL = 'https://www.mvtec.com/research-teaching/datasets/mvtec-d2s'


def _extract_zip_safe(archive: Path, destination: Path) -> None:
    marker = destination / f'.extracted_{archive.stem}'
    if marker.exists():
        return
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        base = destination.resolve()
        for member in z.infolist():
            p = (destination / member.filename).resolve()
            if not p.is_relative_to(base):
                raise ValueError(f'Unsafe archive path: {member.filename}')
        z.extractall(destination)
    marker.touch()


def _download_google_drive_archive(file_id: str, destination: Path) -> Path:
    """Download public Drive file to the chosen raw-data folder, never a cache pointer."""
    from gdown import download as gdown_download
    if destination.is_file() and zipfile.is_zipfile(destination):
        print(f'[download] archive already present: {destination}')
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()  # corrupt/incomplete ZIP (gdown can resume its own .part)
    downloaded = gdown_download(id=file_id, output=str(destination), quiet=False, resume=True)
    if not downloaded or not zipfile.is_zipfile(destination):
        raise RuntimeError(
            f'Google Drive download failed or was not a valid zip: {destination}. '
            'Check internet/Drive quotas and retry; no dataset was silently skipped.'
        )
    return destination


def _expand_nested_aicity_zips(root: Path) -> None:
    """Official download can contain train-data archives inside the Track4 ZIP.

    Extract only archives explicitly marked as synthetic/train or segmentation,
    avoiding evaluation/test videos. No inference/predicted masks are generated.
    """
    found = 0
    for archive in sorted(root.rglob('*.zip')):
        if archive.parent == root and archive.name == 'AIC23_Track4_Automated_Checkout.zip':
            continue
        key = archive.name.lower()
        if not any(token in key for token in ('train', 'syn', 'segmentation')):
            continue
        dest = archive.parent / f'{archive.stem}_extracted'
        _extract_zip_safe(archive, dest)
        found += 1
    if found:
        print(f'[aicity] expanded {found} nested synthetic/train archive(s)')


def _download_aicity(folder: Path, *, accept_terms: bool, extract: bool) -> None:
    if not accept_terms:
        raise ValueError(
            'AI City links specify that downloading implies agreement with dataset terms. '
            'Review https://www.aicitychallenge.org/2023-track4-download/ and '
            'repeat with --accept-ai-city-terms to confirm.'
        )
    archive = _download_google_drive_archive(
        AICITY_GDRIVE_FILE_ID, folder / 'AIC23_Track4_Automated_Checkout.zip'
    )
    if extract:
        _extract_zip_safe(archive, folder / 'official')
        _expand_nested_aicity_zips(folder / 'official')


def _download_hope(folder: Path, *, extract: bool) -> None:
    from huggingface_hub import hf_hub_download
    archive = Path(hf_hub_download(
        repo_id=HOPE_REPOSITORY, filename=HOPE_VALIDATION_ARCHIVE,
        repo_type='dataset', local_dir=str(folder),
    ))
    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f'HOPE archive is not a ZIP: {archive}')
    if extract:
        _extract_zip_safe(archive, folder / 'extracted')


def download_retail(names: list[str], root: Path, extract: bool = True, *,
                    accept_ai_city_terms: bool = False) -> None:
    for name in names:
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        print(f'\n[download] {name} -> {folder.resolve()}', flush=True)
        if name == 'aicity':
            _download_aicity(folder, accept_terms=accept_ai_city_terms, extract=extract)
        elif name == 'hope':
            _download_hope(folder, extract=extract)
        elif name == 'd2s':
            raise RuntimeError(
                f'D2S requires access through its official form ({D2S_URL}); '
                'it is excluded from automated downloads. Download it separately '
                'and run sku-retail prepare --dataset d2s.'
            )
        elif name == 'grocery':
            from .download_datasets import download
            imgzip = download(GROCERY_IMAGES, folder / 'GroceryStoreDataset-master.zip')
            maskzip = download(GROCERY_MASKS, folder / 'GroceryStoreDataset-masks.zip')
            if extract:
                _extract_zip_safe(imgzip, folder / 'images_source')
                _extract_zip_safe(maskzip, folder / 'masks_source')
        else:
            raise ValueError(f'Unsupported retail dataset: {name}')


def _black_crop(image: Image.Image, mask: np.ndarray, padding: float, min_pixels: int):
    return black_mask_crop(image, mask, padding=padding, min_pixels=min_pixels)


def prepare_d2s(args, out: Path) -> Path:
    root = args.raw_root / 'd2s'
    ann_candidates = {
        'train': ('D2S_training.json', 'D2S_train.json', 'instances_train.json', 'instances_training.json'),
        'val': ('D2S_validation.json', 'D2S_val.json', 'instances_val.json', 'instances_validation.json'),
    }
    ann_paths: dict[str, Path] = {}
    if args.annotations:
        # Explicit JSON treated as train; use --annotations only for single-split imports.
        ann_paths['train'] = Path(args.annotations)
    else:
        files = [p for p in root.rglob('*.json') if p.is_file()]
        for split, preferred in ann_candidates.items():
            found = next((p for title in preferred for p in files if p.name.lower() == title.lower()), None)
            if found is not None:
                ann_paths[split] = found
    if not ann_paths:
        raise FileNotFoundError(f'No D2S COCO train/validation JSON in {root}. Download and extract from {D2S_URL}')
    all_rows = []
    counts = Counter()
    for split, annotation in ann_paths.items():
        obj = json.loads(annotation.read_text(encoding='utf-8'))
        cats = {int(c['id']): c for c in obj['categories']}
        by_image = defaultdict(list)
        for a in obj['annotations']:
            by_image[int(a['image_id'])].append(a)
        images = root / 'images'
        if not images.is_dir():
            images = root
        for record in obj['images']:
            anns = by_image.get(int(record['id']), [])
            if not anns:
                continue
            filename = _resolve_coco_path(images, str(record['file_name']))
            if filename is None:
                counts['missing_images'] += len(anns)
                continue
            with Image.open(filename) as f:
                rgb = ImageOps.exif_transpose(f).convert('RGB')
            for a in anns:
                if a.get('iscrowd') or int(a['category_id']) not in cats:
                    continue
                cid = int(a['category_id'])
                mask = _mask_from_annotation(a, rgb.width, rgb.height)
                if mask is None:
                    counts['no_mask'] += 1
                    continue
                crop = _black_crop(rgb, mask, args.padding, args.min_pixels)
                if crop is None:
                    counts['small'] += 1
                    continue
                sku = f'd2s::{cid}'
                outfile = _write_sample(crop, args.output_root, filename, sku, a.get('id', 0), 'd2s', 'gt')
                all_rows.append(dict(path=str(outfile), sku_id=sku, source_sku_id=sku,
                                     raw_class_name=str(cats[cid].get('name', cid)), source='d2s', split=split,
                                     mask_source='ground_truth', original_path=str(filename.resolve()),
                                     original_image_id=record['id']))
                counts['converted'] += 1
                if args.limit and counts['converted'] >= args.limit:
                    break
            if args.limit and counts['converted'] >= args.limit:
                break
        if args.limit and counts['converted'] >= args.limit:
            break
    _write_manifest(all_rows, out)
    print('[d2s]', dict(counts))
    return out


def _grocery_dataset_root(root: Path) -> Path:
    # The official image repository includes dataset/{train.txt,val.txt,test.txt}.
    # Always choose the original image archive, not an accidental metadata
    # mirror shipped inside the mask archive.
    img_root = root / 'images_source'
    candidates = [p.parent for p in img_root.rglob('train.txt') if (p.parent / 'classes.csv').is_file()] if img_root.is_dir() else []
    if not candidates:
        candidates = [p.parent for p in root.rglob('train.txt')
                      if (p.parent / 'classes.csv').is_file() and 'masks_source' not in p.parts]
    if not candidates:
        raise FileNotFoundError(f'Missing official GroceryStoreDataset/dataset/train.txt under {img_root}')
    return min(candidates, key=lambda p: len(p.parts))


def _normalize_stem(s: str) -> str:
    """Conservative normalization of conventional image/mask filename suffixes."""
    stem = Path(s).stem.lower().strip()
    prefixes = ('mask_', 'seg_', 'segmentation_', 'label_')
    suffixes = ('_mask', '-mask', '_segmentation', '_seg', '_label', '_binary', '_groundtruth', '_gt')
    for prefix in prefixes:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    # Masks can be named `<image>_gt_mask.png`, with multiple suffixes.
    while any(stem.endswith(suffix) for suffix in suffixes):
        stem = next(stem[:-len(suffix)] for suffix in suffixes if stem.endswith(suffix))
    return stem


def _build_mask_index(root: Path):
    index = defaultdict(list)
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}:
            index[_normalize_stem(p.name)].append(p)
    return index


def _find_grocery_mask(image: Path, index: dict) -> Path | None:
    """Match actual filename first; never guess a mask for a different product.

    Sibling archives often add `_mask` / `_seg` or use PNG instead of JPG.
    Identical stems are only safe if unique or disambiguated by a matching
    category directory. Ambiguous matches are deliberately skipped.
    """
    candidates = index.get(_normalize_stem(image.name), [])
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return None
    image_parts = [x.casefold() for x in image.parts]
    scored = []
    for path in candidates:
        mask_parts = [x.casefold() for x in path.parts]
        score = 0
        for item in image_parts[:-1]:
            if item in mask_parts[:-1]:
                score += 1
        scored.append((score, path))
    high = max(score for score, _ in scored)
    best = [path for score, path in scored if score == high]
    return best[0] if high > 0 and len(best) == 1 else None


def _grocery_diagnostics(root: Path, dataset: Path, masks_root: Path, index: dict, counts: Counter, examples: dict) -> str:
    return (f'[grocery] dataset root: {dataset}\n'
            f'[grocery] mask root: {masks_root}\n'
            f'[grocery] distinct mask stems: {len(index):,}; mask files: {sum(map(len, index.values())):,}\n'
            f'[grocery] counts: {dict(counts)}\n'
            + ''.join(f'[grocery] {key} example: {value}\n' for key, value in examples.items())
            + '[grocery] Only real paired masks are accepted; no predicted segmentation fallback.')


def _binary_grocery_mask(raw_mask: Image.Image, *, invert: bool = False) -> np.ndarray:
    """Read published binary masks, accepting 0/1 or 0/255 encodings.

    Invert when the border is unambiguously marked foreground: it is very
    likely the archive uses white background and black object. The mask still
    comes solely from published GT pixels, never from any prediction.
    """
    if raw_mask.mode in ('1', 'L', 'P'):
        pixels = np.asarray(raw_mask)
    else:
        pixels = np.asarray(raw_mask.convert('L'))
    if pixels.ndim != 2:
        raise ValueError('Expected a single-channel binary GT mask')
    maximum = int(pixels.max())
    candidate = pixels > (0 if maximum <= 1 else 127)
    border = np.concatenate((candidate[0], candidate[-1], candidate[1:-1,0], candidate[1:-1,-1]))
    if border.size and border.mean() > .90 and candidate.mean() < .90:
        candidate = ~candidate
    if invert:
        candidate = ~candidate
    return candidate.astype(bool)


def prepare_grocery(args, out: Path) -> Path:
    root = args.raw_root / 'grocery'
    dataset = _grocery_dataset_root(root)
    masks_root = root / 'masks_source'
    if not masks_root.is_dir():
        raise FileNotFoundError(f'Missing segmentation masks: {masks_root} (sku-retail-download --datasets grocery)')
    mask_idx = _build_mask_index(masks_root)
    if not mask_idx:
        raise RuntimeError(f'No mask image files in {masks_root}')
    class_names = {}
    with (dataset / 'classes.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            try:
                cid = int(row['Class ID (int)'])
                class_names[cid] = row['Class Name (str)']
            except (KeyError, ValueError):
                continue
    counts, rows = Counter(), []
    examples = {}
    for filename, split in (('train.txt','train'), ('val.txt','val'), ('test.txt','val')):
        listing = dataset / filename
        if not listing.is_file():
            continue
        for line in listing.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            cells = [s.strip() for s in line.split(',')]
            relpath, cid = cells[0], int(cells[1])
            if not getattr(args, 'include_produce', False) and 'Packages' not in Path(relpath).parts:
                counts['produce_skipped'] += 1
                continue
            file = dataset / relpath
            if not file.is_file():
                counts['missing_image'] += 1
                examples.setdefault('missing_image', str(file))
                continue
            maskfile = _find_grocery_mask(file, mask_idx)
            if maskfile is None:
                counts['unmatched_mask'] += 1
                examples.setdefault('unmatched_mask', str(file))
                continue
            with Image.open(file) as img, Image.open(maskfile) as raw_mask:
                rgb = ImageOps.exif_transpose(img).convert('RGB')
                mask = raw_mask
                if mask.size != rgb.size:
                    counts['wrong_mask_size'] += 1
                    examples.setdefault('wrong_mask_size', f'{file}: {rgb.size} vs {maskfile}: {mask.size}')
                    continue
                foreground = _binary_grocery_mask(raw_mask, invert=args.invert_masks)
                if foreground.mean() > 0.98 or foreground.mean() < 0.002:
                    counts['degenerate_mask'] += 1
                    examples.setdefault('degenerate_mask', f'{maskfile}: foreground={foreground.mean():.4f}')
                    continue
                crop = _black_crop(rgb, foreground, args.padding, args.min_pixels)
                if crop is None:
                    counts['small_mask'] += 1
                    examples.setdefault('small_mask', str(maskfile))
                    continue
            sku = f'grocery::{cid}'
            outputfile = _write_sample(crop, args.output_root, file, sku, 0, 'grocery', 'gt')
            rows.append(dict(path=str(outputfile), sku_id=sku, source_sku_id=sku,
                             raw_class_name=class_names.get(cid, str(cid)), source='grocery', split=split,
                             mask_source='ground_truth', original_path=str(file.resolve()),
                             mask_path=str(maskfile.resolve())))
            counts['converted'] += 1
            if args.limit and counts['converted'] >= args.limit:
                break
        if args.limit and counts['converted'] >= args.limit:
            break
    diagnostics = _grocery_diagnostics(root, dataset, masks_root, mask_idx, counts, examples)
    print(diagnostics, flush=True)
    if not rows:
        mask_samples = [str(x) for vals in list(mask_idx.values())[:5] for x in vals[:1]]
        raise RuntimeError('Grocery Store yielded zero verified image/mask pairs.\n' + diagnostics +
                           '\n[grocery] sample mask files: ' + repr(mask_samples) +
                           '\nEnsure the original masks correspond to the official 2019 dataset. ' +
                           'No unmasked/bbox crops will be substituted.')
    _write_manifest(rows, out)
    if counts['converted'] < 10 and not args.limit:
        print('[warning] Very few matched masks; inspect the crop preview.', file=sys.stderr)
    return out


def _image_split(path: str, val_fraction: float) -> str:
    # Hash original image name, not annotation id; entire shelf image stays in one split.
    n = int.from_bytes(hashlib.sha256(path.encode('utf-8')).digest()[:8], 'little')
    return 'val' if (n / 2**64) < val_fraction else 'train'


def prepare_aicity(args, out: Path) -> Path:
    """Extract genuine AI City Track-4 segmentation masks.

    Official images: 00001_697.jpg and mask 00001_697_seg.jpg.
    IDs come from the 5-digit product prefix, never inferred from appearance.
    We require a real corresponding mask in the same directory; no bbox/YOLO fallback.
    """
    import re

    root = args.raw_root / 'aicity'
    if not root.is_dir():
        raise FileNotFoundError(f'Missing licensed AI City data under {root}; see {AICITY_URL}')

    images = []
    for p in root.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        if p.stem.lower().endswith(('_seg', '_mask')):
            continue
        m = re.fullmatch(r'(\d{5})_(\d+)', p.stem)
        if m:
            images.append((p, m.group(1)))

    if not images:
        raise FileNotFoundError(f'No AI City source images like 00001_697.jpg under {root}')

    mask_index = defaultdict(list)
    for possible in root.rglob('*'):
        if possible.is_file() and possible.suffix.lower() in EXTS and possible.stem.lower().endswith('_seg'):
            mask_index[possible.stem.lower()].append(possible)

    count, rows = Counter(), []
    per_sku = Counter()
    for src, identity in sorted(images):
        if args.max_per_sku and per_sku[identity] >= args.max_per_sku:
            count['capped'] += 1
            continue
        matches = [src.with_name(src.stem + '_seg' + ext) for ext in
                   ('.jpg', '.jpeg', '.png', '.webp', '.bmp')]
        mask_file = next((x for x in matches if x.is_file()), None)
        if mask_file is None:
            remote = mask_index.get(src.stem.lower() + '_seg', [])
            if len(remote) == 1:
                mask_file = remote[0]
            elif len(remote) > 1:
                count['ambiguous_gt_mask'] += 1
                continue
        if mask_file is None:
            count['missing_gt_mask'] += 1
            continue

        with Image.open(src) as f, Image.open(mask_file) as mf:
            rgb = ImageOps.exif_transpose(f).convert('RGB')
            mask_img = ImageOps.exif_transpose(mf).convert('L')
            if rgb.size != mask_img.size:
                count['size_mismatch'] += 1
                continue
            mask = np.asarray(mask_img) > 127  # white foreground, black background
            coverage = float(mask.mean())
            if coverage < .002 or coverage > .98:
                count['degenerate_mask'] += 1
                continue
            crop = _black_crop(rgb, mask, args.padding, args.min_pixels)
            if crop is None:
                count['small_mask'] += 1
                continue

        sku = f'aicity::{identity}'
        split = _image_split(str(src.relative_to(root)), args.val_fraction)
        outpath = _write_sample(crop, args.output_root, src, sku, 0, 'aicity', 'gt')
        rows.append(dict(path=str(outpath), sku_id=sku, source_sku_id=sku,
                         raw_class_name=identity, source='aicity', split=split,
                         mask_source='ground_truth', original_path=str(src.resolve()),
                         mask_path=str(mask_file.resolve())))
        count['converted'] += 1
        per_sku[identity] += 1
        if args.limit and count['converted'] >= args.limit:
            break

    print('[aicity]', dict(count), f'{len(per_sku)} product identities', flush=True)
    _write_manifest(rows, out)
    return out


def prepare_hope(args, out: Path) -> Path:
    """Use *published* visible instance masks, not a segmentation predictor.

    BOP format: <scene>/scene_gt.json, rgb/<image_id>.png,
    mask_visib/<image_id>_<instance_index>.png. obj_id is identity.
    Splits use the scene name, not individual frames, to avoid scene leakage.
    """
    root = args.raw_root / 'hope'
    scenes = sorted(root.rglob('scene_gt.json'))
    if not scenes:
        raise FileNotFoundError(
            f'No BOP scene_gt.json under {root}; download HOPE validation images '
            'with sku-retail download --datasets hope.'
        )
    counts, rows = Counter(), []
    sku_counts = Counter()
    for scene_json in scenes:
        scene = scene_json.parent
        rgb_dir = scene / 'rgb'
        masks_dir = scene / 'mask_visib'
        if not rgb_dir.is_dir() or not masks_dir.is_dir():
            counts['scene_without_gt_masks'] += 1
            continue
        gt = json.loads(scene_json.read_text(encoding='utf-8'))
        split = _image_split(str(scene.relative_to(root)), args.val_fraction)
        for frame, objects in sorted(gt.items()):
            try:
                frame_index = int(frame)
            except ValueError:
                continue
            rgb = next((x for x in (
                rgb_dir / f'{frame_index:06d}.png',
                rgb_dir / f'{frame_index:06d}.jpg',
                rgb_dir / f'{frame_index:06d}.jpeg',
            ) if x.is_file()), None)
            if rgb is None:
                counts['missing_image'] += 1
                continue
            with Image.open(rgb) as im:
                image = ImageOps.exif_transpose(im).convert('RGB')
            for inst, item in enumerate(objects):
                if 'obj_id' not in item:
                    counts['missing_object_id'] += 1
                    continue
                identity = int(item['obj_id'])
                if args.max_per_sku and sku_counts[identity] >= args.max_per_sku:
                    counts['capped'] += 1
                    continue
                maskfile = masks_dir / f'{frame_index:06d}_{inst:06d}.png'
                if not maskfile.is_file():
                    counts['missing_gt_mask'] += 1
                    continue
                with Image.open(maskfile) as im:
                    mask_im = ImageOps.exif_transpose(im).convert('L')
                if mask_im.size != image.size:
                    counts['size_mismatch'] += 1
                    continue
                mask = np.asarray(mask_im) > 127
                ratio = mask.mean()
                if ratio < .002 or ratio > .98:
                    counts['degenerate_mask'] += 1
                    continue
                crop = _black_crop(image, mask, args.padding, args.min_pixels)
                if crop is None:
                    counts['small_mask'] += 1
                    continue
                sku = f'hope::{identity:06d}'
                file = _write_sample(crop, args.output_root, rgb, sku, inst, 'hope', 'gt')
                rows.append(dict(path=str(file), sku_id=sku, source_sku_id=sku,
                                 raw_class_name=str(identity), source='hope', split=split,
                                 mask_source='ground_truth', original_path=str(rgb.resolve()),
                                 mask_path=str(maskfile.resolve())))
                counts['converted'] += 1
                sku_counts[identity] += 1
                if args.limit and counts['converted'] >= args.limit:
                    break
            if args.limit and counts['converted'] >= args.limit:
                break
        if args.limit and counts['converted'] >= args.limit:
            break
    print('[hope]', dict(counts), f'{len(sku_counts)} object identities', flush=True)
    _write_manifest(rows, out)
    return out


def auto_prepare(args) -> Path:
    """Download -> extract GT-mask crops -> merge into strict training manifest.

    Fails closed. A failed source or zero usable GT crops never yields a purported
    complete dataset. User cutouts remain unmodified and are imported separately.
    """
    datasets = list(dict.fromkeys(args.datasets))
    if any(name not in {'grocery', 'aicity', 'hope'} for name in datasets):
        raise ValueError('Automatic sources are only grocery, aicity, hope. D2S needs official manual access.')
    download_retail(datasets, args.raw_root, accept_ai_city_terms=args.accept_ai_city_terms)
    manifests = []
    for name in datasets:
        config = argparse.Namespace(
            raw_root=args.raw_root, output_root=args.output_root, padding=args.padding,
            min_pixels=args.min_pixels, val_fraction=args.val_fraction,
            max_per_sku=args.max_per_sku, limit=args.limit,
            annotations=None, images=None, invert_masks=False, include_produce=False,
        )
        outfile = args.output_root.parent / f'{name}_manifest.csv'
        {'grocery':prepare_grocery, 'aicity':prepare_aicity, 'hope':prepare_hope}[name](config, outfile)
        manifests.append(outfile)
    if args.custom_manifest and getattr(args, 'cutouts', None):
        raise ValueError('Specify either --cutouts or --custom-manifest, not both')
    if getattr(args, 'cutouts', None):
        from .import_cutouts import main as import_custom_cutouts
        custom_manifest = args.output_root.parent / 'custom_manifest.csv'
        import_custom_cutouts(argparse.Namespace(
            cutouts=args.cutouts, combined_root=args.output_root.parent,
            manifest=custom_manifest, source='custom', split=None,
            val_fraction=args.val_fraction, seed=args.seed,
            mapping_csv=None, config=args.config, image_size=args.image_size,
            padding_px=args.padding_px, no_preprocess=False,
            alpha_background='black',
        ))
        manifests.append(custom_manifest)
    elif args.custom_manifest:
        manifests.append(args.custom_manifest)
    merge_manifests(manifests, args.output_manifest, masked_only=True)
    return args.output_manifest


def merge_manifests(inputs: list[Path], output: Path, masked_only: bool = False) -> None:
    dfs = []
    for p in inputs:
        if not p.is_file():
            raise FileNotFoundError(p)
        d = pd.read_csv(p, keep_default_na=False, dtype={'sku_id': str})
        required = {'path', 'sku_id', 'source', 'split'}
        if not required.issubset(d.columns):
            raise ValueError(f'{p}: missing columns {required.difference(d.columns)}')
        if d.empty:
            raise ValueError(f'{p}: empty manifest')
        dfs.append(d)
    merged = pd.concat(dfs, ignore_index=True)
    if masked_only:
        from .data import filter_masked_sources
        if not set(merged['source']).issubset({'custom', 'd2s', 'grocery', 'aicity', 'hope'}):
            raise ValueError('merge-masked accepts only custom, d2s, grocery, aicity, hope with verified masks.')
        merged = filter_masked_sources(merged, source_allowlist=['custom','d2s','grocery','aicity','hope'],
                                       require_masked=True, manifest='<merge-masked>')
    conflicts = merged.groupby('path')['split'].nunique()
    if (conflicts > 1).any():
        raise ValueError(f'Split leakage: {(conflicts > 1).sum()} image paths occur in multiple splits')
    merged = merged.drop_duplicates(subset=['path','sku_id'], keep='last')
    missing = [p for p in merged.path if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing files; first is {missing[0]}')
    # Same physical crop must never occur in both splits.
    conflicts = merged.groupby('path')['split'].nunique()
    if (conflicts > 1).any():
        raise ValueError(f'Split leakage: {(conflicts > 1).sum()} image paths occur in multiple splits')
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, index=False)
    print(f'[merge] {len(merged):,} images; {merged.sku_id.nunique():,} identities -> {output}')
    print(pd.crosstab(merged.source, merged.split).to_string())


def preview_manifest(manifest: Path, output: Path, count: int = 36) -> None:
    from PIL import ImageDraw
    table = pd.read_csv(manifest, keep_default_na=False)
    if table.empty:
        raise ValueError(f'Empty manifest: {manifest}')
    samples = table.sample(n=min(count, len(table)), random_state=42).to_dict('records')
    cols, size, label_height = 6, 160, 26
    rows = (len(samples) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * size, rows * (size + label_height)), '#151515')
    draw = ImageDraw.Draw(canvas)
    for i, sample in enumerate(samples):
        with Image.open(sample['path']) as file:
            img = ImageOps.contain(file.convert('RGB'), (size, size))
        x = (i % cols) * size
        y = (i // cols) * (size + label_height)
        canvas.paste(img, (x + (size - img.width)//2, y + (size - img.height)//2))
        draw.text((x + 3, y + size + 3), str(sample['sku_id'])[:25], fill='white')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f'[preview] {len(samples)} crops -> {output}')


def main() -> None:
    ap = argparse.ArgumentParser(description='Download and prepare masked SKU ReID datasets')
    sub = ap.add_subparsers(dest='command', required=True)
    dl = sub.add_parser('download')
    dl.add_argument('--root', type=Path, default=Path('data/raw'))
    dl.add_argument('--datasets', nargs='+', choices=['d2s','grocery','aicity','hope'], default=['grocery','hope'])
    dl.add_argument('--no-extract', action='store_true')
    dl.add_argument('--accept-ai-city-terms', action='store_true', help='Confirm acceptance of the published AI City data license; required for AI City download')
    build = sub.add_parser('prepare')
    build.add_argument('--dataset', required=True, choices=['d2s','grocery','aicity','hope'])
    build.add_argument('--raw-root', type=Path, default=Path('data/raw'))
    build.add_argument('--output-root', type=Path, default=Path('data/masked/images'))
    build.add_argument('--output-manifest', type=Path, default=None)
    build.add_argument('--annotations', type=str, default=None)
    build.add_argument('--images', type=str, default=None)
    build.add_argument('--padding', type=float, default=0.08)
    build.add_argument('--min-pixels', type=int, default=256)
    build.add_argument('--min-side', type=int, default=24)
    build.add_argument('--max-per-sku', type=int, default=0, help='Optional cap per SKU for AI City; 0 means unlimited')
    build.add_argument('--val-fraction', type=float, default=0.1)
    build.add_argument('--invert-masks', action='store_true')
    build.add_argument('--include-produce', action='store_true', help='For GroceryStore: include fruit/vegetables, not just packaged products')
    build.add_argument('--limit', type=int, default=0)
    pre = sub.add_parser('preview')
    pre.add_argument('--manifest', type=Path, required=True)
    pre.add_argument('--output', type=Path, default=Path('data/masked/preview.jpg'))
    pre.add_argument('--count', type=int, default=36)
    merge = sub.add_parser('merge')
    merge_masked = sub.add_parser('merge-masked', help='Merge only provided cutouts or ground-truth mask crops; reject predicted-mask sources')
    for m in (merge, merge_masked):
        m.add_argument('--inputs', nargs='+', required=True, type=Path)
        m.add_argument('--output', type=Path, default=Path('data/masked/combined_manifest.csv'))
    auto = sub.add_parser('auto', help='Automatically download, GT-mask, and merge multiple available datasets')
    auto.add_argument('--datasets', nargs='+', choices=['grocery', 'hope', 'aicity'], default=['grocery', 'hope', 'aicity'])
    auto.add_argument('--raw-root', type=Path, default=Path('data/raw'))
    auto.add_argument('--output-root', type=Path, default=Path('data/masked/images'))
    auto.add_argument('--output-manifest', type=Path, default=Path('data/masked/combined_manifest.csv'))
    auto.add_argument('--custom-manifest', type=Path, default=None, help='Existing imported custom-cutout manifest')
    auto.add_argument('--cutouts', type=Path, default=None, help='Also import cutouts/<SKU>/*.png automatically with black letterboxing')
    auto.add_argument('--config', type=Path, default=None, help='Image size / 16px padding from model config (custom cutouts)')
    auto.add_argument('--image-size', type=int, default=None)
    auto.add_argument('--padding-px', type=int, default=None)
    auto.add_argument('--seed', type=int, default=42)
    auto.add_argument('--accept-ai-city-terms', action='store_true')
    auto.add_argument('--padding', type=float, default=0.0)
    auto.add_argument('--min-pixels', type=int, default=256)
    auto.add_argument('--val-fraction', type=float, default=0.20)
    auto.add_argument('--max-per-sku', type=int, default=0)
    auto.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    if args.command == 'download':
        download_retail(args.datasets, args.root, extract=not args.no_extract, accept_ai_city_terms=args.accept_ai_city_terms)
    elif args.command == 'auto':
        auto_prepare(args)
    elif args.command in ('merge', 'merge-masked'):
        merge_manifests(args.inputs, args.output, masked_only=args.command == 'merge-masked')
    elif args.command == 'preview':
        preview_manifest(args.manifest, args.output, args.count)
    else:
        if args.padding < 0 or not (0 <= args.val_fraction < 0.5) or args.min_pixels < 1:
            ap.error('Invalid crop padding, minimum pixels or validation fraction')
        target = args.output_manifest or Path(f'data/masked/{args.dataset}_manifest.csv')
        fn = {'d2s':prepare_d2s,'grocery':prepare_grocery,'aicity':prepare_aicity, 'hope':prepare_hope}[args.dataset]
        fn(args, target)


if __name__ == '__main__':
    main()
