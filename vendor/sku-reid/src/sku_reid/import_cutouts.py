from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from .preprocessing import CutoutLetterbox
from .utils import load_yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALPHA_BACKGROUNDS = ("black", "white", "random", "transparent", "original")


def copy_cutout(src: Path, dst: Path, alpha_background: str = "black") -> bool:
    """Import a cutout; composite alpha against a solid RGB background.

    Returns True when an alpha-bearing image was composited. Images without
    transparency are copied byte-for-byte, avoiding unnecessary recompression.
    """
    if alpha_background not in ALPHA_BACKGROUNDS:
        raise ValueError(f"Invalid alpha background: {alpha_background}")

    # Keep original/transparent modes byte-for-byte identical to source files.
    if alpha_background in ("original", "transparent"):
        shutil.copy2(src, dst)
        return False

    with Image.open(src) as image:
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        if not has_alpha:
            shutil.copy2(src, dst)
            return False

        # Covers RGBA, LA, paletted PNG with tRNS, and transparent WebP.
        foreground = ImageOps.exif_transpose(image).convert("RGBA")
        if alpha_background == "black":
            color = (0, 0, 0, 255)
        elif alpha_background == "white":
            color = (255, 255, 255, 255)
        else:
            # Stable across re-imports, unlike a process-global RNG.
            seed = int(hashlib.sha256(str(src.resolve()).encode()).hexdigest()[:16], 16)
            rng = random.Random(seed)
            color = (rng.randrange(256), rng.randrange(256), rng.randrange(256), 255)

        background = Image.new("RGBA", foreground.size, color)
        output = Image.alpha_composite(background, foreground).convert("RGB")
        save_options = {"lossless": True} if dst.suffix.lower() == ".webp" else {}
        output.save(dst, **save_options)
    return True


def save_preprocessed_cutout(
    src: Path, dst: Path, image_size: int = 224, padding_px: int = 16,
) -> tuple[int, int, int, int]:
    """Save RGB PNG with exact deployment-style 16px black letterboxing.

    Cutouts are already segmented: no thresholding, detection, or second
    foreground crop is performed. Alpha is composited to black. The return
    value records the fitted source-image rectangle on the final canvas.
    """
    if dst.suffix.lower() != ".png":
        raise ValueError("Preprocessed cutouts must be stored losslessly as PNG")
    with Image.open(src) as image:
        processed, content_box = CutoutLetterbox(image_size, padding_px).apply_with_box(image)
    dst.parent.mkdir(parents=True, exist_ok=True)
    processed.save(dst, format="PNG")
    return content_box


def safe_name(x: str):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in x).strip("_") or "sku"


def assign_splits(
    inputs: list[tuple[str, Path]], *, root: Path, val_fraction: float = 0.2,
    seed: int = 42, forced_split: str | None = None,
) -> dict[tuple[str, Path], str]:
    """Reproducible per-SKU split, preventing identities with >=2 views being train-only.

    Hashes relative source paths, so input directory listing order has no effect.
    The same source file never enters both train and val. One-shot identities
    remain train-only; a genuine held-out view is needed for a valid query.
    """
    if not 0 <= val_fraction < 1:
        raise ValueError("--val-fraction must be in [0,1)")
    from collections import defaultdict
    by_sku: dict[str, list[Path]] = defaultdict(list)
    for sku, path in inputs:
        by_sku[str(sku)].append(path)
    assignments: dict[tuple[str, Path], str] = {}
    for sku, paths in by_sku.items():
        paths = sorted(set(paths), key=lambda p: hashlib.sha256(
            f"{seed}|{sku}|{p.relative_to(root) if p.is_relative_to(root) else p.name}".encode("utf-8")
        ).digest())
        n_val = 0 if len(paths) < 2 or val_fraction == 0 else max(1, min(len(paths)-1, round(len(paths) * val_fraction)))
        val_paths = set(paths[:n_val])
        for p in paths:
            assignments[(sku, p)] = forced_split or ("val" if p in val_paths else "train")
    return assignments


def main(args=None):
    ap = argparse.ArgumentParser(description="Copy/preprocess SKU cutouts into the combined dataset with per-SKU train/val splitting.")
    ap.add_argument("--cutouts", type=Path, required=True, help="Expected: cutouts/<SKU_ID>/*.jpg (recursive images supported)")
    ap.add_argument("--combined-root", type=Path, default=Path("data/combined"))
    ap.add_argument("--manifest", type=Path, default=Path("data/combined/manifest.csv"))
    ap.add_argument("--source", default="custom")
    ap.add_argument("--split", choices=["train", "val"], default=None,
                    help="Override the per-SKU split and assign ALL imported images to this split (legacy behavior)")
    ap.add_argument("--val-fraction", type=float, default=0.20,
                    help="Per-SKU validation fraction (default: 0.20); one-image SKUs stay train-only")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mapping-csv", type=Path, default=None, help="CSV with path,sku_id columns for flat layouts")
    ap.add_argument("--config", type=Path, default=None,
                    help="Read data.image_size and data.preprocessing.padding_px from a training YAML")
    ap.add_argument("--image-size", type=int, default=None, help="Saved square RGB image size (default 224)")
    ap.add_argument("--padding-px", type=int, default=None, help="Black border in output pixels (default 16)")
    ap.add_argument("--no-preprocess", action="store_true",
                    help="Legacy: copy cutouts without resizing/letterboxing; model applies preprocessing later")
    ap.add_argument("--alpha-background", default="black", choices=ALPHA_BACKGROUNDS,
                    help="For --no-preprocess only: background for transparent images; default black")
    args = args if args is not None else ap.parse_args()
    if not args.cutouts.is_dir():
        raise SystemExit(f"Missing cutout directory: {args.cutouts}")
    if args.config is not None:
        config = load_yaml(args.config)
        dcfg = config.get("data", {})
        pre = dcfg.get("preprocessing", {})
        if not args.no_preprocess and (pre.get("mode") != "letterbox" or pre.get("background", "black") != "black"):
            raise SystemExit("--config must select data.preprocessing.mode: letterbox and background: black")
        image_size = int(args.image_size if args.image_size is not None else dcfg.get("image_size", 224))
        padding_px = int(args.padding_px if args.padding_px is not None else pre.get("padding_px", 16))
    else:
        image_size = 224 if args.image_size is None else args.image_size
        padding_px = 16 if args.padding_px is None else args.padding_px
    if not args.no_preprocess:
        if args.alpha_background != "black":
            raise SystemExit("Preprocessed cutouts require --alpha-background black; use --no-preprocess for other modes")
        # Early validation of dimensions.
        CutoutLetterbox(image_size, padding_px)

    inputs: list[tuple[str, Path]] = []
    if args.mapping_csv is not None:
        mapping = pd.read_csv(args.mapping_csv, keep_default_na=False)
        if not {"path", "sku_id"}.issubset(mapping.columns):
            raise SystemExit("--mapping-csv must contain path,sku_id columns")
        for _, row in mapping.iterrows():
            src = Path(str(row["path"]))
            if not src.is_absolute():
                src = args.cutouts / src
            inputs.append((str(row["sku_id"]), src))
    else:
        sku_dirs = sorted(p for p in args.cutouts.iterdir() if p.is_dir())
        if not sku_dirs:
            raise SystemExit("No SKU subdirectories found. Expected cutouts/<SKU_ID>/*.jpg, or use --mapping-csv")
        for sku_dir in sku_dirs:
            for src in sorted(sku_dir.rglob("*")):
                if src.is_file() and src.suffix.lower() in IMG_EXTS:
                    inputs.append((sku_dir.name, src))

    valid_inputs = [(sku, src) for sku, src in inputs if src.is_file() and src.suffix.lower() in IMG_EXTS]
    if not valid_inputs:
        raise SystemExit("No supported images found in cutouts/mapping")
    assignments = assign_splits(valid_inputs, root=args.cutouts, val_fraction=args.val_fraction,
                                seed=args.seed, forced_split=args.split)
    rows, superseded_paths = [], set()
    composed = 0
    for sku, src in valid_inputs:
        dst_dir = args.combined_root / "images" / args.source / safe_name(sku)
        dst_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(str(src.resolve()).encode()).hexdigest()[:8]
        stem = f"{safe_name(src.stem)}_{digest}"
        dst = dst_dir / (f"{stem}.png" if not args.no_preprocess else f"{stem}{src.suffix.lower()}")
        # Remove the previous version from the manifest on re-import, including
        # paths created before standardized PNG conversion was introduced.
        superseded_paths.update(str((dst_dir / (stem + ext)).resolve()) for ext in IMG_EXTS)
        metadata = {}
        if not args.no_preprocess:
            box = save_preprocessed_cutout(src, dst, image_size, padding_px)
            metadata = {
                "preprocess_applied": "letterbox_black",
                "preprocess_size": image_size,
                "preprocess_padding_px": padding_px,
                "preprocess_box": ",".join(str(v) for v in box),
            }
            with Image.open(src) as image:
                composed += int("A" in image.getbands() or "transparency" in image.info)
        else:
            composed += int(copy_cutout(src, dst, args.alpha_background))
        source_sku_id = f"{args.source}::{sku}"
        rows.append({
            "path": str(dst.resolve()),
            "sku_id": source_sku_id,
            "source_sku_id": source_sku_id,
            "raw_class_name": str(sku),
            "source": args.source,
            "mask_source": "provided_cutout",
            "split": assignments[(sku, src)],
            **metadata,
        })

    new = pd.DataFrame(rows)
    if args.manifest.exists():
        old = pd.read_csv(args.manifest, keep_default_na=False)
        if "path" in old.columns:
            old = old[~old["path"].astype(str).isin(superseded_paths)]
        new = pd.concat([old, new], ignore_index=True).drop_duplicates(subset=["path", "sku_id"], keep="last")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(args.manifest, index=False)
    counts = new[(new['source'] == args.source) & (new['path'].isin([r['path'] for r in rows]))]['split'].value_counts().to_dict()
    print(f"Imported {len(rows):,} images across {len(set(r['sku_id'] for r in rows)):,} SKU identities; "
          f"train={counts.get('train', 0):,} val={counts.get('val', 0):,}; "
          f"preprocessed={not args.no_preprocess} (size={image_size}, pad={padding_px}); "
          f"composited alpha in {composed:,} images; manifest now has {len(new):,} rows.")
    print("[note] SKUs with one image cannot contribute a genuine held-out validation view.")


if __name__ == "__main__":
    main()
