"""Encode all students on exactly the same preprocessed, unaugmented test images."""

import json
import time

import distill as D
import eval_v2 as E
import numpy as np
import torch
from bench_clean import reparam
from torch.nn import functional as F


@torch.inference_mode()
def encode():
    torch.set_num_threads(4)
    idx = json.loads((E.OUT / "index.json").read_text())
    ds = D.dataset(D.checkpoint(), sorted(set(idx["labels"])), size=224)
    assert [str(p) for p in ds.df.path] == idx["paths"]
    assert [str(s) for s in ds.df.sku_id] == idx["labels"]
    batches = [x.cuda() for x, *_ in D.DataLoader(ds, batch_size=64, num_workers=6)]
    assert sum(map(len, batches)) == 6423
    for ck in sorted((D.ROOT / "runs").glob("v2_*/inference.pt")):
        tag = ck.parent.name
        dest = E.OUT / f"emb_{tag}.npy"
        start = time.perf_counter()
        m, size = E.load_model(tag)
        assert size == 224
        m = m.eval().cuda()
        with D.amp():
            z = torch.cat([F.normalize(m(x).float(), dim=-1) for x in batches])
        assert z.shape == (6423, 512) and torch.isfinite(z).all()

        def save(path, emb):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".partial").open("wb") as f:
                np.save(f, emb.cpu().numpy())
            path.with_suffix(".partial").replace(path)

        save(dest, z)
        if tag in (
            "v2_repvit_m1_1_kd1",
            "v2_resnet50_kd1",
            "v2_resnet50_kd0",
            "v2_convnext_tiny_kd1",
        ):
            if "repvit" in tag:
                m = reparam(m)
            m = m.eval().half().to(memory_format=torch.channels_last)
            u = torch.cat(
                [
                    F.normalize(
                        m(x.half().to(memory_format=torch.channels_last)).float(),
                        dim=-1,
                    )
                    for x in batches
                ]
            )
            assert u.shape == z.shape and torch.isfinite(u).all()
            print(
                "Deploy vs AMP avg cosine",
                tag,
                F.cosine_similarity(u, z).mean().item(),
                flush=True,
            )
            save(D.ROOT / "results/vv" / f"deploy_{tag}.npy", u)
        print(
            "EMBED",
            tag,
            z.shape,
            round(time.perf_counter() - start, 1),
            "s",
            flush=True,
        )
        del m, z


if __name__ == "__main__":
    encode()
