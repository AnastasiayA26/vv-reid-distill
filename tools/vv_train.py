"""Paired ConvNeXt-Tiny v2 runs with the exact same 16-view cache and PK sampling.

Keep images as NHWC uint8 in GPU memory. Only the sampled batch is cast to
floating point. A checkpoint every 10 epochs makes interrupted runs resumable.
"""

import argparse
import gc
import hashlib
import json
import time

import distill as D
import torch
from distill_v2 import CACHE, epoch_seed, run_tag
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


class Uint8Views(Dataset):
    def __init__(self):
        self.meta = json.loads((CACHE / "manifest.json").read_text())
        self.rows = self.meta["rows"]
        assert len(self.rows) == 50432 and self.meta["images"] == 3152
        assert self.meta["views"] == 16 and len(self.meta["classes"]) == 53
        split = json.loads((D.ROOT / "splits/checkpoint53_13.json").read_text())
        assert set(split["train"]) == {r["sku"] for r in self.rows}
        self.targets = [r["label"] for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        sample = torch.load(
            CACHE / self.rows[i]["file"], map_location="cpu", weights_only=True
        )
        return sample["image"], sample["target"]


def load_data():
    ds = Uint8Views()
    images = torch.empty((len(ds), 224, 224, 3), device="cuda", dtype=torch.uint8)
    teacher = torch.empty((len(ds), 512), device="cuda")
    labels = torch.tensor(ds.targets, device="cuda")
    offset = 0
    for x, z in DataLoader(ds, batch_size=128, num_workers=5, pin_memory=True):
        assert x.dtype == torch.uint8 and x.shape[1:] == (3, 224, 224)
        images[offset : offset + len(x)].copy_(x.permute(0, 2, 3, 1), non_blocking=True)
        teacher[offset : offset + len(x)].copy_(z, non_blocking=True)
        offset += len(x)
    assert offset == len(ds) and torch.isfinite(teacher).all()
    assert (teacher.norm(dim=-1) - 1).abs().max() < 1e-4
    sampler = D.PKBatchSampler(
        ds.targets, 8, 4, batches_per_epoch=ds.meta["images"] // 32
    )
    print("GPU cache ready", len(ds), "views, batches/epoch", len(sampler), flush=True)
    return images, labels, teacher, sampler


def train(data, seed, weight, epochs=100):
    images, labels, teacher, sampler = data
    tag = run_tag("convnext_tiny", weight, seed)
    folder = D.ROOT / "runs" / tag
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "inference.pt").exists():
        print("Already trained", tag)
        return
    D.seed(seed)
    m = D.Student("convnext_tiny", pretrained=True).to(
        device="cuda", memory_format=torch.channels_last
    )
    arc = D.ArcFaceLoss(512, 53, 32, 0.3).cuda()
    params = list(m.parameters()) + list(arc.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    config = {
        "model": "convnext_tiny",
        "backbone": "convnext_tiny.fb_in22k_ft_in1k",
        "kd_weight": weight,
        "epochs": epochs,
        "seed": seed,
        "batch": 32,
        "P": 8,
        "K": 4,
        "lr": 1e-4,
        "wd": 1e-4,
        "input": 224,
        "teacher_input": 384,
        "fixed_views": 16,
        "batches_per_epoch": len(sampler),
        "selection": "last epoch",
        "version": "v2",
        "split": "splits/checkpoint53_13.json",
        "optimizer": "fused AdamW",
        "precision": "AMP FP16",
        "init_head_sha256": hashlib.sha256(
            m.encoder.embedding.weight.detach().cpu().numpy().tobytes()
        ).hexdigest(),
    }
    D.save_json(D.ROOT / "configs_exp" / f"{tag}.json", config)
    start = 0
    checkpoint = folder / "last.pt"
    hist = folder / "history.jsonl"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["config"] == config
        for key, mod in [
            ("model", m),
            ("arc", arc),
            ("optimizer", opt),
            ("scheduler", sched),
            ("scale", scaler),
        ]:
            mod.load_state_dict(state[key])
        start = state["epoch"]
        del state
    if hist.exists():
        lines = hist.read_text().splitlines()[:start]
        assert len(lines) == start
        hist.write_text("".join(line + "\n" for line in lines))
    print("Starting", tag, "at epoch", start, flush=True)
    torch.cuda.reset_peak_memory_stats()
    for ep in range(start, epochs):
        D.seed(epoch_seed(seed, ep))
        m.train()
        then = time.perf_counter()
        indices = torch.tensor(list(sampler), device="cuda")
        scores = torch.zeros(3, device="cuda", dtype=torch.float64)
        for i in indices.unbind():
            x = images.index_select(0, i).permute(0, 3, 1, 2).float().div_(255)
            y = labels.index_select(0, i)
            target = teacher.index_select(0, i)
            opt.zero_grad(set_to_none=True)
            with D.amp():
                z = m(x)
            a = arc(z.float(), y)
            kd = (1 - F.cosine_similarity(z.float(), target, dim=-1)).mean()
            loss = a + weight * kd
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            scores += torch.stack([loss.detach(), a.detach(), kd.detach()])
        if not torch.isfinite(scores).all():
            raise ValueError(f"Non-finite score at epoch {ep}")
        sched.step()
        avg = (scores / len(sampler)).tolist()
        rec = {
            "epoch": ep + 1,
            "loss": avg[0],
            "arcface": avg[1],
            "kd": avg[2],
            "seconds": time.perf_counter() - then,
            "peak_training_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "batches_sha256": hashlib.sha256(
                indices.cpu().numpy().tobytes()
            ).hexdigest(),
        }
        with hist.open("a") as f:
            print(json.dumps(rec), file=f)
        print(
            tag,
            ep + 1,
            f"loss={avg[0]:.5f} arc={avg[1]:.5f} kd={avg[2]:.5f}",
            round(rec["seconds"], 2),
            "s",
            flush=True,
        )
        if (ep + 1) % 10 == 0 and ep + 1 < epochs:
            D.atomic_save(
                {
                    "epoch": ep + 1,
                    "config": config,
                    "model": m.state_dict(),
                    "arc": arc.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "scale": scaler.state_dict(),
                },
                checkpoint,
            )
    D.atomic_save({"model": m.state_dict(), "config": config}, folder / "inference.pt")
    print("COMPLETE", tag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--weights", type=int, nargs="+", default=[0, 1])
    args = p.parse_args()
    torch.set_num_threads(4)
    data = load_data()
    for seed in args.seeds:
        for weight in args.weights:
            train(data, seed, weight)
            gc.collect()
            torch.cuda.empty_cache()
