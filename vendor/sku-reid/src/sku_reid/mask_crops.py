"""Make product-only, black-background SKU training images.

Modes:
  coco: annotated instance segmentation -> SKU crop + manifest

Images are never overwritten. The manifest preserves original SKU identities and
train/validation membership. No bbox-only fallback is accepted for `coco` mode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps


def _safe(value: object) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value))[:64] or "item"


def _mask_from_annotation(ann: dict, width: int, height: int) -> np.ndarray | None:
    seg = ann.get("segmentation")
    if not seg:
        return None
    if isinstance(seg, list):
        # COCO polygons; bbox-only annotations are explicitly skipped.
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2:
                continue
            points = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]
            draw.polygon(points, fill=255)
        return np.asarray(mask) > 0
    if isinstance(seg, dict):
        try:
            from pycocotools import mask as mask_utils
        except ImportError as e:
            raise RuntimeError("COCO RLE segmentation requires `uv sync --extra masks`") from e
        rle = seg
        if isinstance(rle.get("counts"), list):
            rle = mask_utils.frPyObjects(rle, height, width)
        decoded = mask_utils.decode(rle)
        if decoded.ndim == 3:
            decoded = decoded.any(axis=2)
        if decoded.shape != (height, width):
            raise ValueError(f"Mask dimensions {decoded.shape} do not match image {(height, width)}")
        return decoded.astype(bool)
    return None


def black_mask_crop(image: Image.Image, mask: np.ndarray, padding: float = 0.08, min_pixels: int = 256) -> Image.Image | None:
    image = ImageOps.exif_transpose(image).convert("RGB")
    if mask.shape != (image.height, image.width):
        raise ValueError(f"Mask shape {mask.shape} differs from image size {image.size}")
    ys, xs = np.nonzero(mask)
    if xs.size < min_pixels:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    if x1 <= x0 or y1 <= y0:
        return None
    w, h = x1 - x0, y1 - y0
    pad_x, pad_y = round(w * padding), round(h * padding)
    x0, x1 = max(0, x0 - pad_x), min(image.width, x1 + pad_x)
    y0, y1 = max(0, y0 - pad_y), min(image.height, y1 + pad_y)
    arr = np.asarray(image)
    foreground = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    local_mask = mask[y0:y1, x0:x1]
    foreground[local_mask] = arr[y0:y1, x0:x1][local_mask]
    return Image.fromarray(foreground, "RGB")


def _write_sample(crop: Image.Image, root: Path, src: Path, sku_id: str, ann_id: object, source: str, variant: str) -> Path:
    key = f"{src.resolve()}::{ann_id}::{sku_id}::{variant}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:18]
    folder = root / _safe(source) / _safe(variant)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{digest}.png"
    crop.save(path, format="PNG", optimize=True)
    return path.resolve()


def _write_manifest(rows: list[dict], output: Path, append: bool = False) -> None:
    if not rows:
        raise RuntimeError("No ground-truth segmentation crops produced; check image/mask pairing, mask content and paths")
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if append and output.is_file():
        df = pd.concat([pd.read_csv(output, keep_default_na=False), df], ignore_index=True)
    df = df.drop_duplicates(subset=["path", "sku_id"], keep="last")
    df.to_csv(output, index=False)
    print(f"[done] {len(rows):,} new crops / {len({r['sku_id'] for r in rows}):,} SKU identities; {len(df):,} manifest rows -> {output}")


def _resolve_coco_path(root: Path, name: str) -> Path | None:
    path = Path(name)
    if path.is_absolute():
        # Avoid allowing annotations to silently read files outside the given root.
        return None
    candidates = [root / path, root / path.name]
    if len(path.parts) >= 2:
        candidates.append(root / Path(*path.parts[1:]))
    return next((p for p in candidates if p.is_file()), None)


def from_coco(args) -> None:
    obj = json.loads(args.annotations.read_text(encoding="utf-8"))
    cats = {int(c["id"]): c for c in obj["categories"]}
    ann_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in obj["annotations"]:
        ann_by_image[int(ann["image_id"])].append(ann)
    counts = Counter()
    rows = []
    for im in obj["images"]:
        anns = ann_by_image.get(int(im["id"]), [])
        if not anns:
            continue
        file = _resolve_coco_path(args.images, str(im["file_name"]))
        if file is None:
            counts["missing_image"] += len(anns)
            continue
        with Image.open(file) as input_image:
            rgb = ImageOps.exif_transpose(input_image).convert("RGB")
        for ann in anns:
            if ann.get("iscrowd", 0):
                counts["crowd"] += 1
                continue
            cat_id = int(ann["category_id"])
            if cat_id not in cats:
                counts["unknown_category"] += 1
                continue
            if str(cats[cat_id].get("name", "")).lower() in {"unreadable", "unknown_product", "unknown"}:
                counts["unknown_product"] += 1
                continue
            mask = _mask_from_annotation(ann, rgb.width, rgb.height)
            if mask is None:
                counts["no_ground_truth_mask"] += 1
                continue
            crop = black_mask_crop(rgb, mask, args.padding, args.min_pixels)
            if crop is None:
                counts["small_mask"] += 1
                continue
            # Preserve numeric class ID: category names can be ambiguous.
            sku_id = f"{args.source}::{cat_id}"
            outfile = _write_sample(crop, args.output_root, file, sku_id, ann.get("id", 0), args.source, "gt")
            rows.append({"path": str(outfile), "sku_id": sku_id,
                         "source_sku_id": sku_id, "raw_class_name": str(cats[cat_id].get("name", cat_id)),
                         "source": args.source, "split": args.split, "mask_source": "ground_truth",
                         "original_path": str(file.resolve())})
            counts["converted"] += 1
            if args.limit and counts["converted"] >= args.limit:
                break
        if args.limit and counts["converted"] >= args.limit:
            break
    print("[statistics]", dict(counts), flush=True)
    _write_manifest(rows, args.output_manifest, args.append)


def main():
    parser = argparse.ArgumentParser(description="Extract black-background SKU cutouts from published COCO ground-truth instance segmentation masks")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--source", default="d2s")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--output-root", type=Path, default=Path("data/masked/images"))
    parser.add_argument("--output-manifest", type=Path, default=Path("data/masked/manifest.csv"))
    parser.add_argument("--padding", type=float, default=0.0, help="Optional crop-space margin. Final 16px border is applied at ReID preprocessing")
    parser.add_argument("--min-pixels", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.padding <= 1:
        parser.error("--padding must be between 0 and 1")
    from_coco(args)


if __name__ == "__main__":
    main()
