from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def imgs(root: Path):
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]


def find_dir(root: Path, *names: str):
    wanted = {x.lower() for x in names}
    for p in [root, *root.rglob("*")]:
        if p.is_dir() and p.name.lower() in wanted:
            return p
    return None


def folder_samples(root: Path, source: str, split="train", min_parent_images=2):
    records = []
    for p in imgs(root):
        siblings = sum(1 for x in p.parent.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXTS)
        if siblings < min_parent_images:
            continue
        records.append({"path": str(p.resolve()), "sku_id": f"{source}::{p.parent.name}", "source": source, "split": split})
    return records


def rp2k(root: Path):
    all_dir = find_dir(root, "all")
    if not all_dir:
        raise FileNotFoundError("RP2K: could not find all/{train,test}/")
    out = []
    for source_split, split in (("train", "train"), ("test", "val")):
        d = all_dir / source_split
        if not d.exists():
            continue
        for c in sorted(x for x in d.iterdir() if x.is_dir()):
            for p in imgs(c):
                out.append({"path": str(p.resolve()), "sku_id": f"rp2k::{c.name}", "source": "rp2k", "split": split})
    return out


def products10k(root: Path):
    csvs = list(root.rglob("train.csv"))
    if not csvs:
        return folder_samples(root, "products10k")
    csv = csvs[0]
    df = pd.read_csv(csv)
    if "name" not in df or "class" not in df:
        raise ValueError(f"Products10K unexpected columns: {list(df.columns)}")
    image_roots = [csv.parent / "train", csv.parent]
    out = []
    for _, row in df.iterrows():
        name = str(row["name"])
        cls = str(row["class"])
        p = next((r / name for r in image_roots if (r / name).exists()), None)
        if p is None:
            matches = list(csv.parent.rglob(Path(name).name))
            p = matches[0] if matches else None
        if p:
            out.append({"path": str(p.resolve()), "sku_id": f"products10k::{cls}", "source": "products10k", "split": "train"})
    return out


def rpc(root: Path):
    # Prefer files physically stored under --raw-root/rpc. Older project versions
    # wrote KAGGLE_PATH.txt pointing into /root/.cache/kagglehub; use that only as
    # a backwards-compatible fallback when the requested folder has no RPC data.
    ann = next(iter(root.rglob("instances_train2019.json")), None)
    if ann is None:
        pointer = root / "KAGGLE_PATH.txt"
        if pointer.exists():
            legacy_root = Path(pointer.read_text(encoding="utf-8").strip())
            if legacy_root.exists():
                print(f"[legacy] RPC not found under {root}; falling back to {legacy_root}")
                root = legacy_root
                ann = next(iter(root.rglob("instances_train2019.json")), None)
    if ann is None:
        raise FileNotFoundError(
            f"RPC: instances_train2019.json not found under preferred dataset folder {root}. "
            "Run sku-download --root <your-root> --datasets rpc, then rebuild the manifest."
        )
    obj = json.loads(ann.read_text(encoding="utf-8"))
    cat = {int(x["id"]): str(x.get("name", x["id"])) for x in obj["categories"]}
    by_img = {}
    for a in obj["annotations"]:
        by_img.setdefault(int(a["image_id"]), []).append(a)
    img_dir = next((p for p in root.rglob("train2019") if p.is_dir()), ann.parent.parent / "train2019")
    out = []
    for im in obj["images"]:
        anns = by_img.get(int(im["id"]), [])
        if not anns:
            continue
        # Train images are exemplars; if malformed/multiple, use the largest annotation.
        a = max(anns, key=lambda x: float(x.get("area", 0)))
        p = img_dir / im["file_name"]
        if p.exists():
            out.append({"path": str(p.resolve()), "sku_id": f"rpc::{cat[int(a['category_id'])]}", "source": "rpc", "split": "train"})
    return out


def grozi120(root: Path):
    # Prefer in-vitro folders. Class id is the first numeric ancestor if present, else parent folder.
    vitro = find_dir(root, "invitro", "inVitro") or root
    out = []
    for p in imgs(vitro):
        cls = None
        for parent in p.parents:
            if parent == root.parent:
                break
            if parent.name.isdigit():
                cls = parent.name
                break
        cls = cls or p.parent.name
        out.append({"path": str(p.resolve()), "sku_id": f"grozi120::{cls}", "source": "grozi120", "split": "train"})
    return out


def unique_reference_images(root: Path, source: str):
    """For one-shot galleries (GroZi-3.2K/Unitail): each gallery image becomes an identity.
    This is useful for augmentation-based metric learning and gallery evaluation. If a label CSV/JSON
    is available, prefer importing it via --generic-root or extend this adapter.
    """
    candidates = imgs(root)
    # Favor directories with gallery/reference/invitro names.
    favored = [p for p in candidates if any(k in str(p.parent).lower() for k in ("gallery", "invitro", "reference"))]
    use = favored if favored else candidates
    out = []
    seen = set()
    for p in use:
        key = p.stem
        if key in seen:
            key = str(p.relative_to(root)).replace(os.sep, "__")
        seen.add(key)
        out.append({"path": str(p.resolve()), "sku_id": f"{source}::{key}", "source": source, "split": "train"})
    return out


def add_val_split(records, val_fraction: float, seed: int):
    """Create validation samples only for sources that do not already provide a val split."""
    rnd = random.Random(seed)
    sources_with_val = {r["source"] for r in records if r["split"] == "val"}
    by = {}
    for i, r in enumerate(records):
        if r["split"] == "train" and r["source"] not in sources_with_val:
            by.setdefault(r["sku_id"], []).append(i)
    for idxs in by.values():
        if len(idxs) < 2:
            continue
        n = max(1, int(round(len(idxs) * val_fraction)))
        n = min(n, len(idxs) - 1)
        for i in rnd.sample(idxs, n):
            records[i]["split"] = "val"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    ap.add_argument("--output", type=Path, default=Path("data/combined/manifest.csv"))
    ap.add_argument("--datasets", nargs="+", default=["rp2k", "rpc", "products10k", "grozi120"])
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--generic-root", type=Path, action="append", default=[], help="Extra folder-per-SKU dataset root; can be repeated")
    ap.add_argument(
        "--aliases-csv",
        type=Path,
        default=None,
        help="Optional verified mapping CSV with sku_id,canonical_sku_id. Use this to merge the same physical SKU across sources.",
    )
    args = ap.parse_args()

    adapters = {
        "rp2k": rp2k,
        "rpc": rpc,
        "products10k": products10k,
        "grozi120": grozi120,
        "grozi32k": lambda r: unique_reference_images(r, "grozi32k"),
        "unitail": lambda r: unique_reference_images(r, "unitail"),
    }
    records = []
    for name in args.datasets:
        root = args.raw_root / name
        if not root.exists():
            print(f"[skip] {name}: {root} does not exist")
            continue
        try:
            part = adapters[name](root)
            print(f"{name}: {len(part):,} samples")
            records.extend(part)
        except Exception as e:
            print(f"[warning] {name}: {e}")

    for i, root in enumerate(args.generic_root):
        part = folder_samples(root, f"generic{i}")
        print(f"generic{i}: {len(part):,} samples")
        records.extend(part)

    if not records:
        raise SystemExit("No samples found.")
    # Preserve the original source-local identity even if a canonical mapping is later applied.
    for r in records:
        r.setdefault("source_sku_id", r["sku_id"])
        r.setdefault("raw_class_name", str(r["sku_id"]).split("::", 1)[-1])

    # Optional explicit merging of identities that are known to be the same physical SKU.
    # We intentionally do not fuzzy-merge names automatically: size/flavor/packaging revisions matter for SKU ReID.
    if args.aliases_csv is not None:
        aliases = pd.read_csv(args.aliases_csv)
        required = {"sku_id", "canonical_sku_id"}
        if not required.issubset(aliases.columns):
            raise SystemExit(f"--aliases-csv must contain columns {sorted(required)}")
        mapping = dict(zip(aliases["sku_id"].astype(str), aliases["canonical_sku_id"].astype(str)))
        for r in records:
            source_id = str(r["source_sku_id"])
            current_id = str(r["sku_id"])
            if source_id in mapping:
                r["sku_id"] = mapping[source_id]
            elif current_id in mapping:
                r["sku_id"] = mapping[current_id]

    # Preserve official RP2K validation; create validation samples for train-only datasets.
    add_val_split(records, args.val_fraction, args.seed)
    df = pd.DataFrame(records).drop_duplicates(subset=["path", "sku_id"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df):,} samples, {df.sku_id.nunique():,} identities -> {args.output}")
    print(df.groupby(["source", "split"]).size())

if __name__ == "__main__":
    main()
