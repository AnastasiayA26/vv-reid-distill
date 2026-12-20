"""v2: 16 fixed augmented views per train image (uint8, batched teacher), longer training. Same protocol otherwise."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import distill as D

CACHE = ROOT / "cache/train_views_v2"


class AugViews(Dataset):
    """Flat index n -> (image i, view v); every view seeded by n, so the cache is reproducible."""

    def __init__(self, ds, views):
        self.ds, self.v = ds, views

    def __len__(self):
        return len(self.ds) * self.v

    def __getitem__(self, n):
        random.seed(42 + n)
        np.random.seed((42 + n) % 2**32)
        torch.manual_seed(42 + n)
        x, y, _, _ = self.ds[n // self.v]
        return x, int(self.ds.targets[n // self.v]), n


def cache(views=16, batch=32):
    c = D.checkpoint()
    split = json.loads((ROOT / "splits/checkpoint53_13.json").read_text())
    ds = D.dataset(c, split["train"], train=True)
    m = D.teacher(c).cuda()
    CACHE.mkdir(parents=True, exist_ok=True)
    av = AugViews(ds, views)
    todo = [n for n in range(len(av)) if not (CACHE / f"{n:06d}.pt").exists()]
    print("CACHE2 todo", len(todo), "of", len(av), flush=True)
    t = time.time()
    dl = DataLoader(
        torch.utils.data.Subset(av, todo),
        batch_size=batch,
        num_workers=12,
        shuffle=False,
    )
    with torch.inference_mode():
        for b, (x, y, n) in enumerate(dl):
            with D.amp():
                z = F.normalize(m(x.cuda()).float(), dim=-1).cpu()
            small = F.interpolate(
                x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True
            )
            small = (small.clamp(0, 1) * 255).round().to(torch.uint8)
            for k in range(len(n)):
                D.atomic_save(
                    dict(image=small[k].clone(), target=z[k].clone()),
                    CACHE / f"{int(n[k]):06d}.pt",
                )
            if b % 50 == 0:
                print(
                    "CACHE2",
                    b * batch,
                    "/",
                    len(todo),
                    f"{time.time() - t:.0f}s",
                    flush=True,
                )
    rows = [
        dict(
            file=f"{n:06d}.pt",
            label=int(ds.targets[n // views]),
            sku=str(ds.df.iloc[n // views].sku_id),
        )
        for n in range(len(av))
    ]
    D.save_json(
        CACHE / "manifest.json",
        dict(
            rows=rows,
            classes=ds.class_to_idx,
            views=views,
            images=len(ds),
            protocol=f"{views} fixed strong augmented views/image seeded by flat index; teacher 384 on the same view; student input = antialiased 224 resize stored uint8; train classes only",
        ),
    )
    print("CACHE2 done", f"{time.time() - t:.0f}s", flush=True)


class Cached2(Dataset):
    def __init__(self):
        self.meta = json.loads((CACHE / "manifest.json").read_text())
        self.rows = self.meta["rows"]
        self.targets = [r["label"] for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = torch.load(
            CACHE / self.rows[i]["file"], weights_only=True, map_location="cpu"
        )
        return x["image"].float() / 255, self.rows[i]["label"], x["target"]


def run_tag(name, weight, seed=42):
    """Seed 42 keeps the original run names; other seeds get a `_s<seed>` suffix."""
    return f"v2_{name}_kd{weight:g}" + ("" if seed == 42 else f"_s{seed}")


def epoch_seed(seed, epoch):
    """Seed 42 reproduces the original 42+epoch; other seeds get disjoint, non-shifted streams."""
    return (seed - 42) * 100003 + 42 + epoch


def train(name, weight, epochs, seed=42):
    D.seed(seed)
    ds = Cached2()
    tag = run_tag(name, weight, seed)
    folder = ROOT / "runs" / tag
    folder.mkdir(parents=True, exist_ok=True)
    sampler = D.PKBatchSampler(
        ds.targets, 8, 4, batches_per_epoch=max(1, ds.meta["images"] // 32)
    )
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=6,
        pin_memory=True,
        persistent_workers=True,
    )
    exists = (folder / "last.pt").exists()
    m = D.Student(name, pretrained=not exists).cuda()
    loss_fn = D.ArcFaceLoss(512, len(ds.meta["classes"]), 32, 0.3).cuda()
    params = list(m.parameters()) + list(loss_fn.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    start = 0
    if exists:
        c = torch.load(folder / "last.pt", weights_only=True, map_location="cpu")
        m.load_state_dict(c["model"])
        loss_fn.load_state_dict(c["arcface"])
        opt.load_state_dict(c["optimizer"])
        sched.load_state_dict(c["scheduler"])
        scaler.load_state_dict(c["scaler"])
        start = c["epoch"] + 1
    config = dict(
        model=name,
        kd_weight=weight,
        epochs=epochs,
        seed=seed,
        batch=32,
        P=8,
        K=4,
        lr=1e-4,
        wd=1e-4,
        input=224,
        teacher_input=384,
        fixed_views=ds.meta["views"],
        batches_per_epoch=len(sampler),
        selection="last epoch, no heldout tuning",
        version="v2",
        split=str(ROOT / "splits/checkpoint53_13.json"),
    )
    D.save_json(ROOT / "configs_exp" / f"{tag}.json", config)
    for epoch in range(start, epochs):
        D.seed(epoch_seed(seed, epoch))
        m.train()
        t = time.monotonic()
        tot = np.zeros(3)
        for x, y, zt in loader:
            x, y, zt = (
                x.cuda(non_blocking=True),
                y.cuda(non_blocking=True),
                zt.cuda(non_blocking=True),
            )
            opt.zero_grad(set_to_none=True)
            with D.amp():
                zs = m(x)
            arc = loss_fn(zs.float(), y)
            kd = (1 - F.cosine_similarity(zs.float(), zt.float(), dim=-1)).mean()
            loss = arc + weight * kd
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            tot += [loss.item(), arc.item(), kd.item()]
        sched.step()
        D.atomic_save(
            dict(
                model=m.state_dict(),
                arcface=loss_fn.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                config=config,
            ),
            folder / "last.pt",
        )
        rec = dict(
            epoch=epoch + 1,
            seconds=time.monotonic() - t,
            loss=tot[0] / len(loader),
            arcface=tot[1] / len(loader),
            kd=tot[2] / len(loader),
        )
        with (folder / "history.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(tag, rec, flush=True)
    D.atomic_save(dict(model=m.state_dict(), config=config), folder / "inference.pt")
    print("TRAIN2 done", tag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["cache", "train"])
    p.add_argument("--model", default="repvit_m1_1")
    p.add_argument("--weight", type=float, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--views", type=int, default=16)
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="training seed (init, PK sampling); the augmented-view cache is shared by all seeds",
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    cache(a.views) if a.stage == "cache" else train(a.model, a.weight, a.epochs, a.seed)
