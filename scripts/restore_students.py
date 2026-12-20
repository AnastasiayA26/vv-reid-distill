"""Install the 12 archived student weights into runs/ after SHA-256 verification."""

import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from verify_assets import ROOT, digest


def restore(archive_path):
    weights = json.loads((ROOT / "artifacts-v2.json").read_text())["weights"]
    with ZipFile(archive_path) as archive:
        for name, checksum in weights.items():
            if not name.startswith("runs/"):
                continue
            target = ROOT / name
            if target.exists():
                if digest(target) != checksum:
                    raise ValueError(f"Existing weights differ: {name}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                temp = Path(out.name)
            try:
                with (
                    archive.open("vv_reid_distill/" + name) as src,
                    temp.open("wb") as out,
                ):
                    while chunk := src.read(1024 * 1024):
                        out.write(chunk)
                if digest(temp) != checksum:
                    raise ValueError(f"Archive checksum differs: {name}")
                try:
                    target.hardlink_to(temp)
                except FileExistsError:
                    if digest(target) != checksum:
                        raise ValueError(f"Concurrent write differs: {name}")
            finally:
                temp.unlink(missing_ok=True)
            print(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    restore(parser.parse_args().archive)
