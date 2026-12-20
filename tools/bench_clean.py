"""Idle GPU checks, deployment preparation and synchronized timing for vv_bench."""

import copy
import os
import subprocess
import time
from pathlib import Path

import distill as D
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
IDLE_UTIL = 10
MAX_WAIT_S = 60


def smi(args):
    return subprocess.check_output(["nvidia-smi", "-i", "0"] + args, text=True).strip()


def gpu_state():
    q = smi(
        [
            "--query-gpu=utilization.gpu,memory.used,memory.total,clocks.sm,clocks.max.sm,temperature.gpu,power.draw,pstate",
            "--format=csv,noheader,nounits",
        ]
    )
    u, mu, mt, clk, clkmax, temp, pw, ps = [x.strip() for x in q.split(",")]
    apps = smi(
        [
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    foreign = []
    for line in filter(None, apps.splitlines()):
        pid, pname, mem = [x.strip() for x in line.split(",")]
        if int(pid) != os.getpid():
            foreign.append(dict(pid=int(pid), name=pname, used_MiB=mem))
    return dict(
        util=int(u),
        mem_used_MiB=int(mu),
        mem_total_MiB=int(mt),
        sm_clock_MHz=int(clk),
        sm_clock_max_MHz=int(clkmax),
        temp_C=int(temp),
        power_W=float(pw) if pw.replace(".", "", 1).isdigit() else None,
        pstate=ps,
        foreign=foreign,
        own_reserved_MiB=torch.cuda.memory_reserved() / 2**20,
        loadavg=os.getloadavg(),
        t=time.time(),
    )


def wait_idle(log):
    """Pause 1 s with our process idle, then require no foreign processes and low utilization."""
    t0 = time.time()
    while True:
        torch.cuda.synchronize()
        time.sleep(1.0)
        s = gpu_state()
        clean = not s["foreign"] and s["util"] < IDLE_UTIL
        if clean or time.time() - t0 > MAX_WAIT_S:
            s.update(clean=clean, waited_s=time.time() - t0)
            log.append(s)
            return s
        print("GPU busy, waiting:", s["util"], "%", s["foreign"], flush=True)
        time.sleep(30)


def load_student(tag):
    ck = torch.load(
        ROOT / "runs" / tag / "inference.pt", map_location="cpu", weights_only=True
    )
    m = D.Student(ck["config"]["model"], pretrained=False)
    m.load_state_dict(ck["model"])
    return m.eval(), ck["config"]["model"]


def reparam(m):
    from timm.utils.model import reparameterize_model

    r = copy.deepcopy(m)
    bb = r.encoder.backbone
    bb.stem = reparameterize_model(bb.stem)
    bb.stages = reparameterize_model(bb.stages)
    return r


def times(fn, warm, iters, cuda=True):
    for _ in range(warm):
        fn()
    if cuda:
        torch.cuda.synchronize()
    t = []
    for _ in range(iters):
        s = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        t.append((time.perf_counter() - s) * 1000)
    return t


def stats(t, bs):
    t = np.asarray(t)
    med = float(np.median(t))
    return dict(
        median_ms=med,
        mean_ms=float(t.mean()),
        std_ms=float(t.std(ddof=1)),
        p5_ms=float(np.percentile(t, 5)),
        p95_ms=float(np.percentile(t, 95)),
        min_ms=float(t.min()),
        n=int(len(t)),
        per_image_ms=med / bs,
        imgs_per_s=1000 * bs / med,
    )
