"""One model per process, with isolated wall-time/VRAM measurements and raw repeats."""

import argparse
import statistics
from pathlib import Path

import bench_clean as B
import distill as D
import torch
from bench_graphs import build

CASES = {
    "teacher": "teacher",
    "repvit": "v2_repvit_m1_1_kd1",
    "resnet50": "v2_resnet50_kd0",
    "resnet50_kd1": "v2_resnet50_kd1",
    "convnext": "v2_convnext_tiny_kd1",
}


def run(name, graph=False):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    state = B.gpu_state()
    print("Initial GPU state", state, flush=True)
    tag = CASES[name]
    if name == "teacher":
        model = D.teacher(D.checkpoint())
        size = 384
    else:
        model, _ = B.load_student(tag)
        if name == "repvit":
            model = B.reparam(model)
        size = 224
        model = model.half().to(memory_format=torch.channels_last)
    model = model.eval().cuda()
    data = {
        "name": name,
        "tag": tag,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "params": sum(p.numel() for p in model.parameters()),
        "input": size,
        "weights_MiB": torch.cuda.memory_allocated() / 2**20,
        "rows": [],
        "idle_checks": [],
        "precision": "FP32 + autocast, RADIO internal autocast"
        if name == "teacher"
        else "FP16",
        "time": "eager, synchronized forward only, perf_counter, input already on GPU",
    }
    if graph:
        data["time"] = (
            "CUDA Graph replay, synchronized forward only, perf_counter, static input and output on GPU"
        )
    for bs in [1, 32]:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.rand(bs, 3, size, size, device="cuda")
        if name != "teacher":
            x = x.half().to(memory_format=torch.channels_last)

        def call(x=x):
            if name == "teacher":
                with torch.autocast(
                    "cuda", dtype=torch.float16, cache_enabled=not graph
                ):
                    return model(x)
            return model(x)

        n = (100 if bs == 1 else 50) if name == "teacher" else (300 if bs == 1 else 200)
        runs = []
        with torch.inference_mode():
            compare = None
            if graph:
                expected = call().float()
                g, y = build(call, x)
                g.replay()
                torch.cuda.synchronize()
                compare = float(
                    torch.nn.functional.cosine_similarity(
                        expected, y.float(), dim=-1
                    ).min()
                )
                assert compare > 0.9999
                del expected
                timed = g.replay
            else:
                timed = call
            for _ in range(3):
                state = B.wait_idle(data["idle_checks"])
                if not state["clean"]:
                    raise RuntimeError("Idle GPU required")
                times = B.times(timed, 20 if name == "teacher" else 50, n)
                assert torch.isfinite(call()).all() and call().shape == (bs, 512)
                runs.append(times)
        peak = torch.cuda.max_memory_allocated() / 2**20
        means = [statistics.mean(t) for t in runs]
        row = {
            "batch": bs,
            "peak_MiB": peak,
            "run_means_ms": means,
            "mean_ms": statistics.mean(means),
            "between_run_sd_ms": statistics.stdev(means),
            "all_iterations": B.stats([v for rep in runs for v in rep], bs),
            "raw_ms": runs,
        }
        if graph:
            row["min_cosine_vs_eager"] = compare
            del g, y
        del timed
        data["rows"].append(row)
        print(name, bs, means, peak, flush=True)
        del call, x
    mode = "graph" if graph else "bench"
    D.save_json(Path(D.ROOT) / "results" / "vv" / f"{mode}_{name}.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=CASES)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    run(args.name, args.graph)
