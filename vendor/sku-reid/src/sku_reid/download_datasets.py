from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import gdown
import requests
from tqdm import tqdm

DATASETS = ("rp2k", "grozi120", "grozi32k", "unitail", "rpc", "products10k")

RP2K_URL = "https://blob-nips2020-rp2k-dataset.obs.cn-east-3.myhuaweicloud.com/rp2k_dataset.zip"
GROZI120_URLS = {
    "inVitro.zip": "http://grozi.calit2.net/GroZi-120/inVitro.zip",
    "inSitu.zip": "http://grozi.calit2.net/GroZi-120/inSitu.zip",
}
GROZI32K_GDRIVE_ID = "1vvB1hvKhr4pE8zUpPImlogA6kof-kLVN"
UNITAIL_GDRIVE_ID = "1d71BFph0e0OCvkD_Cnogyp9DUz-wwZG6"


def download(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {dst}")
        return dst
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = dst.with_suffix(dst.suffix + ".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dst.name) as bar:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        tmp.replace(dst)
    return dst


def extract_zip(path: Path, dst: Path):
    marker = dst / ".extracted"
    if marker.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(dst)
    marker.touch()


def extract_7z(path: Path, dst: Path):
    import py7zr
    marker = dst / ".extracted"
    if marker.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(path, mode="r") as archive:
        archive.extractall(dst)
    marker.touch()


def gdrive(file_id: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {dst}")
        return dst
    out = gdown.download(id=file_id, output=str(dst), quiet=False, fuzzy=True)
    if not out:
        raise RuntimeError(f"Google Drive download failed for {dst.name}")
    return dst


def download_rp2k(root: Path):
    base = root / "rp2k"
    arc = download(RP2K_URL, base / "rp2k_dataset.zip")
    extract_zip(arc, base)


def download_grozi120(root: Path):
    base = root / "grozi120"
    for name, url in GROZI120_URLS.items():
        try:
            arc = download(url, base / name)
            extract_zip(arc, base / name.replace(".zip", ""))
        except Exception as e:
            print(f"[warning] GroZi-120 legacy host failed for {name}: {e}")
            print("          Download manually from http://grozi.calit2.net/grozi.html and place it under raw/grozi120/.")


def download_grozi32k(root: Path):
    base = root / "grozi32k"
    arc = gdrive(GROZI32K_GDRIVE_ID, base / "Grocery_products.7z")
    extract_7z(arc, base / "extracted")


def download_unitail(root: Path):
    base = root / "unitail"
    arc = gdrive(UNITAIL_GDRIVE_ID, base / "unitail-ocr-v2.zip")
    extract_zip(arc, base / "extracted")


def download_rpc(root: Path):
    base = root / "rpc"
    base.parent.mkdir(parents=True, exist_ok=True)

    # If RPC is already present in the requested dataset root, keep it there and do not
    # involve KaggleHub's global cache.
    if base.exists() and any(base.rglob("instances_train2019.json")):
        print(f"[skip] RPC already present in requested folder: {base.resolve()}")
        return

    try:
        import kagglehub

        # kagglehub>=0.4.3 supports output_dir, which bypasses ~/.cache/kagglehub.
        # This makes --root actually control where RPC is stored.
        path = Path(
            kagglehub.dataset_download(
                "diyer22/retail-product-checkout-dataset",
                output_dir=str(base),
            )
        )
        legacy_pointer = base / "KAGGLE_PATH.txt"
        if legacy_pointer.exists():
            legacy_pointer.unlink()
        print(f"RPC downloaded to requested folder: {path.resolve()}")
    except Exception as e:
        print(f"[warning] automatic RPC Kaggle download failed: {e}")
        print("Install the kaggle extra and authenticate, or download 'diyer22/retail-product-checkout-dataset' manually under <root>/rpc/.")


def download_products10k(root: Path):
    base = root / "products10k"
    base.mkdir(parents=True, exist_ok=True)
    # The competition API provides metadata; image archives may require accepting competition terms.
    kaggle = shutil.which("kaggle")
    if kaggle:
        try:
            subprocess.run([kaggle, "competitions", "download", "-c", "products-10k", "-p", str(base)], check=True)
            print("Products-10K competition files downloaded. If image archives are not included, use the official OneDrive link in README.")
            return
        except Exception as e:
            print(f"[warning] Kaggle competition download failed: {e}")
    print("Products-10K requires its dataset terms/host download. See README; place train/, train.csv under raw/products10k/.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--datasets", nargs="+", default=["rp2k", "rpc", "grozi120", "grozi32k", "unitail", "products10k"], choices=DATASETS)
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    fns = {
        "rp2k": download_rp2k,
        "grozi120": download_grozi120,
        "grozi32k": download_grozi32k,
        "unitail": download_unitail,
        "rpc": download_rpc,
        "products10k": download_products10k,
    }
    for name in args.datasets:
        print(f"\n=== {name} ===")
        try:
            fns[name](args.root)
        except Exception as e:
            print(f"[error] {name}: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
