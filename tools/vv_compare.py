"""Recompute the VV comparison from saved JSON and embeddings. Requires only NumPy."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/rtx4090"
BUNDLE = ROOT / "results/rtx4090"
RAW = BUNDLE / "eval_v2"
ORIG = ROOT / "results/eval_v2"
MAIN = "open107_video5"
SEEDS = (42, 43, 44)
NAMES = {
    "teacher": "C-RADIOv4-H",
    "repvit_m1_1": "RepViT-M1.1",
    "resnet50": "ResNet-50",
    "convnext_tiny": "ConvNeXt-Tiny",
}
CASES = {
    "teacher": [""],
    "repvit_m1_1": [0, 1, 10],
    "resnet50": [0, 1, 10],
    "convnext_tiny": [0, 1, 10],
}


def tag(a, w, s):
    return (
        "teacher" if a == "teacher" else f"v2_{a}_kd{w}" + (f"_s{s}" if s != 42 else "")
    )


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def latency(mode="bench"):
    rows = []
    for case, arch in [
        ("teacher", "teacher"),
        ("repvit", "repvit_m1_1"),
        ("resnet50_kd1", "resnet50"),
        ("convnext", "convnext_tiny"),
        ("resnet50", "resnet50"),
    ]:
        if mode == "graph" and case == "resnet50":
            continue
        v = read(BUNDLE / "vv" / f"{mode}_{case}.json")
        assert len(v["idle_checks"]) == 6
        if ORIG:
            assert "4090" in v["device"]
        assert all(
            c["clean"] and c["util"] < 10 and not c["foreign"] for c in v["idle_checks"]
        )
        if case == "teacher":
            params = v["params"]
            base = {r["batch"]: r["mean_ms"] for r in v["rows"]}
        for r in v["rows"]:
            if mode == "graph":
                assert r["min_cosine_vs_eager"] > 0.9999
            bs = r["batch"]
            means = [mean(ts) for ts in r["raw_ms"]]
            assert len(means) == 3 and np.allclose(means, r["run_means_ms"])
            total = r["all_iterations"]
            times = np.asarray(r["raw_ms"]).ravel()
            assert np.allclose(
                [
                    mean(means),
                    stdev(means),
                    times.std(ddof=1),
                    np.percentile(times, 95),
                ],
                [
                    r["mean_ms"],
                    r["between_run_sd_ms"],
                    total["std_ms"],
                    total["p95_ms"],
                ],
            )
            assert np.isfinite(times).all() and (times > 0).all()
            rows.append(
                {
                    "model": NAMES[arch],
                    "run": v["tag"],
                    "batch": bs,
                    "params": v["params"],
                    "fewer_params_pct": 100 * (1 - v["params"] / params),
                    "fp32_MiB": v["params"] * 4 / 2**20,
                    "actual_model_MiB": v["weights_MiB"],
                    "peak_MiB": r["peak_MiB"],
                    "run1_ms": means[0],
                    "run2_ms": means[1],
                    "run3_ms": means[2],
                    "mean_ms": mean(means),
                    "sd_between_runs_ms": stdev(means),
                    "sd_all_ms": total["std_ms"],
                    "p95_ms": total["p95_ms"],
                    "n": len(times),
                    "per_image_ms": mean(means) / bs,
                    "speedup": base[bs] / mean(means),
                    "input_px": v["input"],
                    "min_cos_vs_eager": r.get("min_cosine_vs_eager", ""),
                    "precision": v["precision"],
                }
            )
    save("inference.csv" if mode == "bench" else "graphs.csv", rows)
    return rows


def training():
    rows = []
    for seed in SEEDS:
        for w in CASES["convnext_tiny"]:
            run = tag("convnext_tiny", w, seed)
            cfg = read(ROOT / "configs_exp" / f"{run}.json")
            hist = [
                json.loads(line)
                for line in (ROOT / "runs" / run / "history.jsonl")
                .read_text()
                .splitlines()
            ]
            assert len(hist) == cfg["epochs"] == 100 and all(
                r["epoch"] == i + 1 for i, r in enumerate(hist)
            )
            assert all(
                np.isfinite(r["loss"])
                and abs(r["arcface"] + w * r["kd"] - r["loss"]) < 0.00001
                for r in hist
            )
            signature = (cfg["init_head_sha256"], [r["batches_sha256"] for r in hist])
            if w == 0:
                baseline = signature
            else:
                assert signature == baseline
            rows.append(
                {
                    "run": run,
                    "seed": seed,
                    "kd": w,
                    "epochs": len(hist),
                    "steps": cfg["batches_per_epoch"] * len(hist),
                    "arcface": hist[-1]["arcface"],
                    "KD": hist[-1]["kd"],
                    "train_seconds": sum(r["seconds"] for r in hist),
                    "peak_train_MiB": max(r["peak_training_MiB"] for r in hist),
                    "head_sha256": cfg["init_head_sha256"],
                }
            )
    assert len({r["head_sha256"] for r in rows}) == 3
    assert len(rows) == len(SEEDS) * len(CASES["convnext_tiny"])
    save("training.csv", rows)
    return rows


def suffix(p):
    return "/".join(Path(p).parts[-2:])


def pred_for(m, labels, qs, ss):
    truth = labels[qs]
    idx = {q: i for i, q in enumerate(qs)}
    pred = truth.copy()
    for e in m["errors"]:
        i = idx[e["query"]]
        assert (
            pred[i] == truth[i] == e["true"]
            and e["top1"] in ss
            and labels[e["top1"]] == e["pred"] != e["true"]
        )
        pred[i] = e["pred"]
    assert np.sum(pred != truth) == len(m["errors"]) == m["errors_at_1"]
    assert np.isclose(np.mean(pred == truth), m["recall_at_1"])
    return pred


def video_index(paths, labels):
    vids = defaultdict(lambda: defaultdict(list))
    for i, (p, c) in enumerate(zip(paths, labels, strict=True)):
        name = Path(p).name
        m = re.search(r"(\d{6}-\d+Z__[0-9a-f]+)_mp4_frame_(\d+)", name) or re.search(
            r"^(.*?)_frame_(\d+)_(\d+)", name
        )
        v, f = (m[1], int(m[2])) if m else ("single", 0)
        vids[c][v].append((f, i))
    return {
        sku: [[i for _, i in sorted(g[v])] for v in sorted(g)]
        for sku, g in vids.items()
    }


def kshot(vids, classes, k):
    sup, qry = [], []
    for sku in sorted(vids):
        v = vids[sku]
        first = v[0]
        if len(v) > 1:
            pos = (
                np.linspace(0, len(first) - 1, k).round().astype(int)
                if k > 1
                else [len(first) // 2]
            )
            sup.extend(first[j] for j in pos)
            if sku in classes:
                qry.extend(i for vs in v[1:] for i in vs)
        else:
            sup.extend(first[:k])
            if sku in classes:
                qry.extend(first[25:])
    assert len(qry) == 1800 and not set(sup) & set(qry)
    return sup, qry


def average_group(group, keys):
    out = {}
    for key in keys:
        v = [float(r[key]) for r in group]
        out[key] = mean(v)
        out[key + "_sd"] = stdev(v) if len(v) > 1 else ""
    return out


def evaluate():
    now = read(RAW / "index.json")
    paths = [suffix(p) for p in now["paths"]]
    if ORIG:
        old = read(ORIG / "index.json")
        assert (
            paths == [suffix(p) for p in old["paths"]]
            and now["labels"] == old["labels"]
        )
    assert len(set(paths)) == 6423
    labels = np.array(now["labels"])
    positions = {p: i for i, p in enumerate(paths)}
    protocols = read(RAW / "protocols.json")
    assert len(protocols) == 7
    if ORIG:
        archive = read(ORIG / "protocols.json")
        assert protocols.keys() == archive.keys()
        for name in protocols:
            for field in ("query", "support"):
                assert [suffix(p) for p in protocols[name][field]] == [
                    suffix(p) for p in archive[name][field]
                ]
    q = [positions[suffix(p)] for p in protocols[MAIN]["query"]]
    sup = [positions[suffix(p)] for p in protocols[MAIN]["support"]]
    assert (
        len(set(q)) == len(q) == 1862
        and len(set(sup)) == len(sup) == 535
        and not set(q) & set(sup)
    )
    assert protocols[MAIN]["query"] == protocols["held54_video5"]["query"]
    truth = labels[q]
    classes = sorted(set(truth))
    assert len(classes) == 54 and not set(classes) & set(
        read(ROOT / "splits/checkpoint53_13.json")["train"]
    )
    assert set(Counter(labels[sup]).values()) == {5}
    vids = video_index(paths, labels)
    ks = (1, 2, 3, 5, 10, 20)
    shots = {k: kshot(vids, classes, k) for k in ks}
    assert all(shots[k][1] == shots[1][1] for k in ks)
    for k in ks[:-1]:
        assert len(set(shots[k][0])) == 107 * k
    multiplicity = np.array([np.sum(truth == c) for c in classes])
    # Paired cluster bootstrap, reusing whole SKUs and the same three seeds.
    bootstrap = np.random.default_rng(42).integers(
        0, len(classes), size=(10000, len(classes))
    )
    preds = {}
    per_run = []
    products = []
    confusions = []
    deploy = []
    summary = []
    recheck = []
    errors = []
    for arch, weights in CASES.items():
        for w in weights:
            group = []
            name = NAMES[arch]
            for seed in (42,) if arch == "teacher" else SEEDS:
                run = tag(arch, w, seed)
                stats = read(RAW / f"metrics_{run}.json")
                m = stats[MAIN]
                z = np.load(RAW / f"emb_{run}.npy")
                assert (
                    z.shape == (6423, 512)
                    and np.isfinite(z).all()
                    and np.max(np.abs(np.linalg.norm(z, axis=1) - 1)) < 1e-4
                )
                pred = pred_for(m, labels, q, sup)
                preds[run] = pred
                if arch == "teacher":
                    teacher = z[q].astype("float64")
                op = ORIG / f"metrics_{run}.json" if ORIG else None
                if op and op.exists():
                    prev = read(op)[MAIN]
                    oldpred = pred_for(prev, labels, q, sup)
                    recheck.append(
                        {
                            "run": run,
                            "old_R1_pct": 100 * prev["recall_at_1"],
                            "new_R1_pct": 100 * m["recall_at_1"],
                            "changed_top1": int(np.sum(pred != oldpred)),
                            "delta_pp": 100 * (m["recall_at_1"] - prev["recall_at_1"]),
                        }
                    )
                base = preds[tag(arch, 0, seed)]
                ref = preds["teacher"]
                good = pred == truth
                gain = int(np.sum(good & (base != truth)))
                lost = int(np.sum(~good & (base == truth)))
                difference = int(np.sum(pred != ref))
                only_student = int(np.sum(good & (ref != truth)))
                only_teacher = int(np.sum(~good & (ref == truth)))
                assert np.isclose(
                    good.mean() - np.mean(base == truth), (gain - lost) / len(q)
                )
                sc = z[q] @ z[sup].T
                gallery = labels[sup]
                exact = gallery[sc.argmax(1)]
                if not np.array_equal(exact, pred):
                    # Stable sorting can differ on nearly tied neighbours across BLAS libraries.
                    for i in np.flatnonzero(exact != pred):
                        assert sc[i].max() - np.max(sc[i][gallery == pred[i]]) < 2e-5
                same = truth[:, None] == gallery[None, :]
                margin = np.where(same, sc, -2).max(1) - np.where(same, -2, sc).max(1)
                info = {
                    "model": name,
                    "kd": w,
                    "seed": seed if arch != "teacher" else "",
                    "run": run,
                    "R1_pct": 100 * m["recall_at_1"],
                    "R5_pct": 100 * m["recall_at_5"],
                    "mAP": m["mAP"],
                    "macro_R1_pct": 100 * mean(m["per_class_recall_at_1"].values()),
                    "delta_pp": 100 * (gain - lost) / len(q),
                    "fixed": gain,
                    "lost": lost,
                    "vs_teacher_pp": 100 * (only_student - only_teacher) / len(q),
                    "different": difference,
                    "disagree_pct": 100 * difference / len(q),
                    "only_student": only_student,
                    "only_teacher": only_teacher,
                    "both_wrong_diff": difference - only_student - only_teacher,
                    "relative_L2_pct": 100
                    * np.linalg.norm(z[q] - teacher)
                    / np.linalg.norm(teacher),
                    "cosine": float(np.mean(np.sum(z[q] * teacher, axis=1))),
                    "margin": float(margin.mean()),
                    "pos_sim": float(np.where(same, sc, -2).max(1).mean()),
                    "neg_sim": float(np.where(same, -2, sc).max(1).mean()),
                    "R1_54_pct": 100 * stats["held54_video5"]["recall_at_1"],
                    "extra_gallery_pp": 100
                    * (m["recall_at_1"] - stats["held54_video5"]["recall_at_1"]),
                }
                for k, (s0, q0) in shots.items():
                    info[f"k{k}_pct"] = 100 * np.mean(
                        labels[s0][(z[q0] @ z[s0].T).argmax(1)] == labels[q0]
                    )
                group.append(info)
                per_run.append(info)
                for e in m["errors"]:
                    errors.append(
                        {
                            "run": run,
                            "query_index": e["query"],
                            "true": e["true"],
                            "pred": e["pred"],
                            "score": e["score"],
                        }
                    )
                fp = BUNDLE / "vv" / f"deploy_{run}.npy"
                if fp.exists():
                    y = np.load(fp)
                    pred2 = gallery[(y[q] @ y[sup].T).argmax(1)]
                    deploy.append(
                        {
                            "run": run,
                            "amp_R1_pct": 100 * good.mean(),
                            "fp16_R1_pct": 100 * np.mean(pred2 == truth),
                            "changed_vs_amp": int(np.sum(pred != pred2)),
                            "fp16_disagree_teacher_pct": 100 * np.mean(pred2 != ref),
                            "cosine_amp_fp16": np.mean(np.sum(z[q] * y[q], axis=1)),
                        }
                    )
            agg = {
                "model": name,
                "kd": w,
                "n": len(group),
                "positive_seeds": sum(x["delta_pp"] > 0 for x in group),
            }
            agg.update(average_group(group, list(group[0])[4:]))
            summary.append(agg)
            stack = np.stack([preds[g["run"]] for g in group])
            base = np.stack([preds[tag(arch, 0, g["seed"])] for g in group])
            delta = (stack == truth).astype(float) - (base == truth).astype(float)
            class_gain = np.array(
                [delta[:, truth == c].sum(axis=1).mean() for c in classes]
            )
            estimate = (
                100 * class_gain[bootstrap].sum(1) / multiplicity[bootstrap].sum(1)
            )
            assert np.isclose(100 * class_gain.sum() / len(q), agg["delta_pp"])
            agg["paired_class_lo_pp"], agg["paired_class_hi_pp"] = np.percentile(
                estimate, [2.5, 97.5]
            )
            agg["sku_improved"] = int((class_gain > 0).sum())
            agg["sku_declined"] = int((class_gain < 0).sum())
            for c in classes:
                mask = truth == c
                targets = stack[:, mask]
                hit = (targets == c).mean(1) * 100
                missed = Counter(str(p) for p in targets.ravel() if p != c)
                main, total = missed.most_common(1)[0] if missed else ("", 0)
                for p, n in missed.most_common():
                    confusions.append(
                        {
                            "model": name,
                            "kd": w,
                            "sku": c,
                            "pred": p,
                            "errors": n,
                            "out_of": targets.size,
                            "share_pct": 100 * n / targets.size,
                        }
                    )
                products.append(
                    {
                        "model": name,
                        "kd": w,
                        "sku": c,
                        "n_queries": int(mask.sum()),
                        "n_runs": len(group),
                        "R1_pct": hit.mean(),
                        "sd_pct": hit.std(ddof=1) if len(hit) > 1 else "",
                        "delta_pp": hit.mean() - 100 * (base[:, mask] == c).mean(),
                        "teacher_R1_pct": 100 * (ref[mask] == c).mean(),
                        "diff_vs_teacher_pct": 100 * np.mean(targets != ref[mask]),
                        "most_confused": main,
                        "count": total,
                        "total_errors": sum(missed.values()),
                    }
                )
    assert (
        len(per_run) == 28
        and len(recheck) == (19 if ORIG else 0)
        and len(products) == 54 * len(summary)
        and len(deploy) == 4
    )
    for filename, data in [
        ("seeds", per_run),
        ("summary", summary),
        ("products", products),
        ("confusions", confusions),
        ("errors", errors),
        ("precision", deploy),
        ("recheck", recheck),
    ]:
        if data:
            save(filename + ".csv", data)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Read a new run from results/ and write results/tables/ without the original archive",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip ConvNeXt training histories for a new evaluation of existing weights",
    )
    args = parser.parse_args()
    if args.eval_only and not args.fresh:
        parser.error("--eval-only requires --fresh")
    if args.fresh:
        BUNDLE = ROOT / "results"
        RAW = BUNDLE / "eval_v2"
        OUT = BUNDLE / "tables"
        ORIG = None
    latency()
    latency("graph")
    if not args.eval_only:
        training()
    for r in evaluate():
        print(r["model"], r["kd"], round(r["R1_pct"], 2), round(r["delta_pp"], 2))
