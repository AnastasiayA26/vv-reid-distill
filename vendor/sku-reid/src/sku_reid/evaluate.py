from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ManifestDataset
from .metrics import retrieval_metrics
from .models import SKUEncoder, encoder_from_checkpoint, load_encoder_state


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    dcfg = cfg.get("data", {})
    image_size = int(dcfg.get("image_size", 224))
    mean = dcfg.get("mean", [0.485, 0.456, 0.406])
    std = dcfg.get("std", [0.229, 0.224, 0.225])
    ds = ManifestDataset(args.manifest, args.split, image_size=image_size, train=False,
                         mean=mean, std=std, preprocessing=dcfg.get("preprocessing"),
                         reprocess_preprocessed=bool(dcfg.get("reprocess_preprocessed", False)),
                         source_allowlist=dcfg.get("source_allowlist"),
                         require_masked=bool(dcfg.get("require_masked", False)))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = encoder_from_checkpoint(ckpt)
    load_encoder_state(model, ckpt['model'])
    model.to(device).eval()

    embs, labels = [], []
    for x, _, _, sku in tqdm(dl):
        embs.append(model(x.to(device)).cpu().numpy())
        labels.extend(sku)
    m = retrieval_metrics(np.concatenate(embs), np.asarray(labels), ks=(1, 3, 5, 10))
    for k, v in m.items():
        print(f"{k}: {v:.6f}")

if __name__ == "__main__":
    main()
