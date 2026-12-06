from __future__ import annotations

import random
import hashlib

import numpy as np
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image
from torchvision import transforms as T
from torch.utils.data import Dataset, Sampler

from .augmentations import make_eval_transform, make_train_transform
from .classifier_augment import SKUTrainTransform
from .preprocessing import normalize_preprocessing, composite_alpha_black
from .alpha_transforms import AlphaEvalTransform, AlphaTrainTransform, to_clean_rgba

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# Trust legacy cutout imports only for the explicitly named `custom` source;
# external raw boxes and other datasets must carry machine-readable evidence.
MASKED_SOURCE_TYPES = {
    'custom': {'provided_cutout', ''},
    'd2s': {'ground_truth'},
    'grocery': {'ground_truth'},
    'aicity': {'ground_truth'},
    'hope': {'ground_truth'},
}


def filter_masked_sources(
    table: pd.DataFrame, source_allowlist: list[str] | None = None,
    require_masked: bool = False, *, manifest: str | Path = '<manifest>',
) -> pd.DataFrame:
    """Only accept user cutouts or crops from published ground-truth masks."""
    if source_allowlist is not None:
        allowed = [str(x) for x in source_allowlist]
        if not allowed:
            raise ValueError('data.source_allowlist must not be empty')
        if 'source' not in table.columns:
            raise ValueError(f'{manifest}: source_allowlist requires a source column')
        if require_masked and any(x not in MASKED_SOURCE_TYPES for x in allowed):
            raise ValueError(f'Only these sources are trusted for masked-only training: {sorted(MASKED_SOURCE_TYPES)}')
        table = table[table['source'].astype(str).isin(allowed)].copy()
    if require_masked:
        if 'source' not in table.columns:
            raise ValueError(f'{manifest}: masked-only mode requires source metadata')
        if 'mask_source' not in table.columns:
            # Backwards-compatible manifest for custom cutouts only.
            if not all(str(x) == 'custom' for x in table['source']):
                raise ValueError(f'{manifest}: masked-only mode requires mask_source metadata for public sources')
            table['mask_source'] = 'provided_cutout'
        types = table['mask_source'].fillna('').astype(str)
        invalid = []
        for row_idx, src, kind in zip(table.index, table.source.astype(str), types):
            if kind not in MASKED_SOURCE_TYPES.get(src, set()):
                invalid.append((row_idx, src, kind))
        if invalid:
            rows = ', '.join(f'row {i} ({src!r}: {kind!r})' for i, src, kind in invalid[:5])
            raise ValueError(
                f'{manifest}: refused {len(invalid)} unsegmented/invalid images: {rows}. '
                'YOLO-generated masks and bbox-only sources are NOT permitted. '
                'Only custom, d2s, grocery, aicity and hope are allowed in masked-only mode.'
            )
    return table.reset_index(drop=True)


def make_transform(
    image_size: int,
    train: bool,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    augmentation: dict | None = None,
    preprocessing: dict | None = None,
):
    if (preprocessing or {}).get('mask_mode', 'none') == 'alpha':
        require_alpha = bool((preprocessing or {}).get('require_alpha', True))
        if train:
            return AlphaTrainTransform(image_size, mean, std, augmentation, require_alpha=require_alpha)
        return AlphaEvalTransform(image_size, mean, std, preprocessing, require_alpha=require_alpha)
    if train and (augmentation or {}).get('backend') == 'classifier':
        # Keep RGBA through the classifier's photometric and geometric augmentations;
        # flatten on black ONLY at the end for the 3-channel baseline.
        return SKUTrainTransform(image_size, mean, std,
                                 (augmentation or {}).get('classifier', {}), return_mask=False)
    if train:
        return make_train_transform(image_size, mean=mean, std=std, augmentation=augmentation, preprocessing=preprocessing)
    return make_eval_transform(image_size, mean=mean, std=std, preprocessing=preprocessing)


def discover_cutout_dataframe(
    root: str | Path, *, val_fraction: float = 0.0, val_seed: int = 42,
) -> pd.DataFrame:
    """Discover exactly the folder structure accepted by vv-sku-classifier.

    root/<sku_id>/<optional-subfolders>/<image> ; no manifest, no split,
    no hidden train/val directories. First-level folders are identities.
    """
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        raise FileNotFoundError(f'Cutouts folder not found: {base}')
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError('data.val_fraction must be in [0, 1)')
    records = []
    classes = 0
    for class_dir in sorted(base.iterdir(), key=lambda d: d.name):
        if not class_dir.is_dir() or class_dir.name.startswith('.'):
            continue
        paths = sorted(p for p in class_dir.rglob('*')
                       if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if paths:
            classes += 1
        # Deterministic per-identity image holdout: each SKU keeps at least one
        # training image. One-shot classes remain train-only, never val-only.
        val_paths: set[Path] = set()
        if val_fraction > 0.0 and len(paths) > 1:
            n_val = min(len(paths) - 1, max(1, round(len(paths) * val_fraction)))
            key = f'{int(val_seed)}:{class_dir.name}'.encode('utf-8')
            class_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')
            val_paths = set(random.Random(class_seed).sample(paths, n_val))
        for image in paths:
            records.append({'sku_id': class_dir.name, 'path': str(image.resolve()),
                            'source': 'custom', 'mask_source': 'provided_cutout',
                            'split': 'val' if image in val_paths else 'train'})
    if classes < 2:
        raise ValueError(f'Expected at least two non-empty class folders in {base}; found {classes}')
    return pd.DataFrame(records)


class ManifestDataset(Dataset):
    def __init__(
        self,
        manifest: str | Path,
        split: str,
        image_size: int,
        train: bool,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        augmentation: dict | None = None,
        preprocessing: dict | None = None,
        source_allowlist: list[str] | None = None,
        require_masked: bool = False,
        reprocess_preprocessed: bool = False,
        include_sku_ids: set[str] | list[str] | None = None,
        exclude_sku_ids: set[str] | list[str] | None = None,
        cutouts_root: str | Path | None = None,
        val_fraction: float = 0.0,
        val_seed: int = 42,
    ):
        if (manifest is None) == (cutouts_root is None):
            raise ValueError('Specify exactly one of data.manifest or data.root')
        df = (discover_cutout_dataframe(cutouts_root, val_fraction=val_fraction, val_seed=val_seed)
              if cutouts_root is not None
              else pd.read_csv(manifest, keep_default_na=False,
                               dtype={'sku_id': str, 'source': str}))
        source_label = f'cutouts root {cutouts_root}' if cutouts_root is not None else str(manifest)
        df = filter_masked_sources(df, source_allowlist=source_allowlist, require_masked=require_masked, manifest=source_label)
        # Training-only ArcFace can consume ALL manifest images instead of
        # silently leaving the holdout split unused. "all" is explicit and
        # never used by the evaluation paths.
        if split != 'all':
            df = df[df["split"].astype(str) == split]
        if include_sku_ids is not None:
            df = df[df["sku_id"].astype(str).isin(set(map(str, include_sku_ids)))]
        if exclude_sku_ids is not None:
            df = df[~df["sku_id"].astype(str).isin(set(map(str, exclude_sku_ids)))]
        df = df.reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No samples for split={split!r} in {manifest}")

        # Manifests store absolute image paths. Fail early with a useful message if a
        # dataset was moved or an old KaggleHub cache path disappeared.
        missing = [str(p) for p in df["path"].astype(str) if not Path(p).exists()]
        if missing:
            preview = "\n  ".join(missing[:5])
            extra = f"\n  ... and {len(missing) - 5} more" if len(missing) > 5 else ""
            raise FileNotFoundError(
                f"Manifest {manifest} contains {len(missing)} missing image path(s).\n"
                f"First missing paths:\n  {preview}{extra}\n"
                "If datasets were moved or RPC was previously downloaded through KaggleHub cache, "
                "re-run sku-build with the correct --raw-root."
            )
        # Custom cutouts may have been imported as final 224x224 letterboxed PNGs.
        # Validation / Annoy must NOT apply letterboxing again. For training,
        # undo only the known *added canvas border* and re-letterbox once after
        # augmentation. Other data sources follow the standard transform path.
        self.preprocessed_boxes: list[tuple[int, int, int, int] | None] = []
        self.reprocess_preprocessed: list[bool] = []
        settings = normalize_preprocessing(preprocessing, image_size)
        self.alpha_mode = (preprocessing or {}).get('mask_mode', 'none') == 'alpha'
        self.keep_rgba_for_augmentation = (train and (augmentation or {}).get('backend') == 'classifier')
        for row in df.to_dict('records'):
            applied = str(row.get('preprocess_applied', '') or '')
            if not applied:
                self.preprocessed_boxes.append(None)
                self.reprocess_preprocessed.append(False)
                continue
            if self.alpha_mode:
                raise ValueError(f"{manifest}: image {row['path']} was already preprocessed onto RGB black. "
                                 "Alpha masks cannot be recovered; re-import original cutouts without preprocessing.")
            if applied != 'letterbox_black':
                raise ValueError(f"{manifest}: unsupported preprocess_applied={applied!r}")
            # Merged CSVs often serialize numeric columns as '224.0' when
            # unprocessed rows in other datasets leave these fields blank.
            try:
                size_float = float(row.get('preprocess_size', 0))
                pad_float = float(row.get('preprocess_padding_px', -1))
                if not size_float.is_integer() or not pad_float.is_integer():
                    raise ValueError('non-integer preprocessing dimensions')
                size, pad = int(size_float), int(pad_float)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{manifest}: bad preprocessing metadata for {row['path']}") from exc
            mismatch = (settings != {'mode': 'letterbox', 'padding_px': pad, 'background': 'black'}
                        or size != image_size)
            if mismatch and not reprocess_preprocessed:
                raise ValueError(
                    f"{manifest}: preprocessed image {row['path']} uses {size}px/{pad}px padding, "
                    f"but model config uses {image_size}px/{settings}. Re-import from ORIGINAL "
                    "cutouts using sku-import-cutouts --config <model.yaml>, or enable "
                    "data.reprocess_preprocessed: true for a lower-quality A/B test."
                )
            try:
                box = tuple(int(v) for v in str(row['preprocess_box']).split(','))
                if len(box) != 4:
                    raise ValueError('expected four box coordinates')
                x0, y0, x1, y1 = box
                if not (0 <= x0 < x1 <= size and 0 <= y0 < y1 <= size and
                        x0 >= pad and y0 >= pad and x1 <= size - pad and y1 <= size - pad):
                    raise ValueError('invalid content rectangle')
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{manifest}: invalid preprocess_box for {row['path']}") from exc
            self.preprocessed_boxes.append(box)
            self.reprocess_preprocessed.append(mismatch)
        if any(self.reprocess_preprocessed):
            print(f"[dataset] reprocessing {sum(self.reprocess_preprocessed)} previously letterboxed "
                  "images from their recorded content rectangles; for final-quality results "
                  "re-import from original unresized cutouts")
        self.train = train
        self.preprocessed_eval_transform = T.Compose([T.ToTensor(), T.Normalize(tuple(mean), tuple(std))])
        self.image_size = int(image_size)
        self.df = df
        counts = df['source'].value_counts().to_dict() if 'source' in df.columns else {'unknown': len(df)}
        print(f'[dataset] split={split}, masked_only={require_masked}, images={len(df):,}, sources={counts}')
        labels = sorted(df["sku_id"].astype(str).unique())
        self.class_to_idx = {c: i for i, c in enumerate(labels)}
        self.targets = [self.class_to_idx[str(x)] for x in df["sku_id"]]
        self.transform = make_transform(
            image_size,
            train=train,
            mean=tuple(mean),
            std=tuple(std),
            augmentation=augmentation,
            preprocessing=preprocessing,
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(row['path']) as opened:
            if self.alpha_mode:
                image = opened.copy()
            elif self.keep_rgba_for_augmentation:
                image = to_clean_rgba(opened, require_alpha=False)
            else:
                image = composite_alpha_black(opened)
        box = self.preprocessed_boxes[idx]
        if box is not None:
            expected_size = int(float(row['preprocess_size']))
            if image.size != (expected_size, expected_size):
                raise ValueError(f"Preprocessed image changed size: {row['path']}")
            if self.train or self.reprocess_preprocessed[idx]:
                # Remove only the border added at import, not the existing black
                # product background. For mismatched configs, apply NEW transform
                # consistently to training, validation and gallery references.
                tensor = self.transform(image.crop(box))
            else:
                # Correctly preprocessed original: do NOT letterbox it twice.
                tensor = self.preprocessed_eval_transform(image)
        else:
            tensor = self.transform(image)
        return tensor, self.targets[idx], str(row["path"]), str(row["sku_id"])


class PKBatchSampler(Sampler[list[int]]):
    def __init__(self, targets: list[int], identities_per_batch: int, instances_per_identity: int,
                 batches_per_epoch: int | None = None, class_weights: dict[int, float] | None = None):
        self.p = identities_per_batch
        self.k = instances_per_identity
        self.by_class = defaultdict(list)
        for i, y in enumerate(targets):
            self.by_class[int(y)].append(i)
        self.classes = list(self.by_class)
        self.class_weights = None
        if class_weights:
            w = np.array([float(class_weights.get(c, 1.0)) for c in self.classes], dtype=np.float64)
            if not np.isfinite(w).all() or (w <= 0).any():
                raise ValueError('Class weights must be positive finite values')
            self.class_weights = w / w.sum()
        if len(self.classes) < self.p:
            raise ValueError(f"Need at least P={self.p} identities; dataset has {len(self.classes)}")
        self.batches_per_epoch = batches_per_epoch or max(1, len(targets) // (self.p * self.k))

    def __len__(self):
        return self.batches_per_epoch

    def __iter__(self):
        for _ in range(self.batches_per_epoch):
            cls = (list(np.random.choice(self.classes, size=self.p, replace=False, p=self.class_weights))
                   if self.class_weights is not None else random.sample(self.classes, self.p))
            batch = []
            for c in cls:
                pool = self.by_class[c]
                if len(pool) >= self.k:
                    batch.extend(random.sample(pool, self.k))
                else:
                    # Repeated one-shot/few-shot samples still receive independent
                    # stochastic augmentations in Dataset.__getitem__.
                    batch.extend(random.choices(pool, k=self.k))
            random.shuffle(batch)
            yield batch
