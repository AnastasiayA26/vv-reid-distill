"""Check the unpacked cutout inventory and SHA-256 digests of the available weights."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify(dataset_zip, legacy=False):
    name = "artifacts-v2.json" if legacy else "artifacts.json"
    manifest = json.loads((ROOT / name).read_text())
    dataset = manifest["dataset_archive"]
    if dataset_zip and digest(dataset_zip) != dataset["sha256"]:
        raise ValueError("Dataset archive checksum differs")
    images = list((ROOT / "data/all_stage5_cutouts").glob("*/*.png"))
    if (
        len(images) != dataset["images"]
        or len({p.parent.name for p in images}) != dataset["classes"]
    ):
        raise ValueError("Dataset inventory differs from manifest")
    for name, expected in manifest["weights"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Weight checksum differs: {name}")
    print(f"{len(images)} images and {len(manifest['weights'])} weight files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-zip", type=Path)
    parser.add_argument(
        "--legacy", action="store_true", help="Use the first series manifest"
    )
    args = parser.parse_args()
    verify(args.dataset_zip, args.legacy)
