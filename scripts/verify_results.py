"""Cross-check the published retrieval and latency tables using Python's standard library."""

import csv
import json
from collections import Counter, defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "rtx4090"
N = 1862
SEEDS = (42, 43, 44)
MODELS = {
    "repvit_m1_1": "RepViT-M1.1",
    "resnet50": "ResNet-50",
    "convnext_tiny": "ConvNeXt-Tiny",
}


def read(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent data: {label}")


def close(x, y, label):
    require(isclose(float(x), float(y), abs_tol=1e-7), f"{label}: {x} vs {y}")


def index(name, *fields):
    rows = read(name)
    keyed = {tuple(row[f] for f in fields): row for row in rows}
    require(len(keyed) == len(rows), f"{name}: duplicate key")
    return keyed


def verify_quality():
    runs = {r["run"]: r for r in read("seeds")}
    manifest = json.loads((ROOT / "artifacts.json").read_text())["weights"]
    expected = {"weights/radio_reid.pt"}
    for model, weight, seed in product(MODELS, (0, 1, 10), SEEDS):
        tag = f"v2_{model}_kd{weight}" + (f"_s{seed}" if seed != 42 else "")
        expected.add(f"runs/{tag}/inference.pt")
        cfg = json.loads((ROOT / "configs_exp" / f"{tag}.json").read_text())
        require(
            (cfg["model"], cfg["kd_weight"], cfg["seed"]) == (model, weight, seed), tag
        )
        require(cfg["epochs"] * cfg["batches_per_epoch"] == 9800, tag)
        row = runs[tag]
        require(
            (row["model"], int(row["kd"]), int(row["seed"]))
            == (MODELS[model], weight, seed),
            tag,
        )
    require(
        set(manifest) == expected and len(runs) == len(read("seeds")) == 28, "manifest"
    )
    protocols = index("protocols", "run", "protocol")
    names = {f"held13_{s}" for s in ("random5", "video5")}
    names.update(f"held54_{s}" for s in ("random5", "video5", "video1"))
    names.update(("open107_video1", "open107_video5"))
    require(set(protocols) == set(product(runs, names)), "protocol matrix")
    for key, r in protocols.items():
        close(r["R1"], 1 - int(r["errors"]) / int(r["queries"]), key)
        require(
            0 <= float(r["R1"]) <= float(r["R5"]) <= 1 and 0 <= float(r["mAP"]) <= 1,
            key,
        )

    counts, pairs, errors = Counter(), Counter(), defaultdict(dict)
    for e in read("errors"):
        tag, query = e["run"], int(e["query_index"])
        require(
            tag in runs and query not in errors[tag] and e["true"] != e["pred"],
            (tag, query),
        )
        errors[tag][query] = e["pred"]
        group = runs[tag]["model"], runs[tag]["kd"]
        counts[group + (e["true"],)] += 1
        pairs[group + (e["true"], e["pred"])] += 1
    matrix = index("confusions", "model", "kd", "sku", "pred")
    require(
        dict(pairs) == {k: int(v["errors"]) for k, v in matrix.items()},
        "confusion counts",
    )

    groups = defaultdict(list)
    for tag, r in runs.items():
        groups[r["model"], r["kd"]].append(r)
        main = protocols[tag, "open107_video5"]
        require(int(main["queries"]) == N and int(main["gallery_classes"]) == 107, tag)
        require(len(errors[tag]) == int(main["errors"]), tag)
        for k in ("R1", "R5"):
            close(r[k + "_pct"], 100 * float(main[k]), (tag, k))
        close(r["mAP"], main["mAP"], tag)
        close(r["R1_54_pct"], 100 * float(protocols[tag, "held54_video5"]["R1"]), tag)
        baseline = tag.replace(f"_kd{r['kd']}", "_kd0")
        fixed = len(errors[baseline].keys() - errors[tag].keys())
        lost = len(errors[tag].keys() - errors[baseline].keys())
        require((fixed, lost) == (int(r["fixed"]), int(r["lost"])), tag)
        close(r["delta_pp"], 100 * (fixed - lost) / N, tag)
        changed = sum(
            errors[tag].get(q) != errors["teacher"].get(q)
            for q in errors[tag].keys() | errors["teacher"].keys()
        )
        close(r["disagree_pct"], 100 * changed / N, tag)

    summary = index("summary", "model", "kd")
    products = index("products", "model", "kd", "sku")
    require(
        set(summary) == set(groups) and len(products) == 540,
        "configurations and products",
    )
    for key, rows in groups.items():
        s = summary[key]
        require(len(rows) == int(s["n"]), key)
        require(
            sum(float(r["delta_pp"]) > 0 for r in rows) == int(s["positive_seeds"]), key
        )
        for col in list(rows[0])[4:]:
            values = [float(r[col]) for r in rows]
            close(s[col], mean(values), (key, col))
            if len(values) > 1:
                close(s[col + "_sd"], stdev(values), (key, col, "sd"))
        sku = [r for k, r in products.items() if k[:2] == key]
        require(len(sku) == 54 and sum(int(r["n_queries"]) for r in sku) == N, key)
        for r in sku:
            k = key + (r["sku"],)
            require(counts[k] == int(r["total_errors"]), k)
            close(
                r["R1_pct"],
                100 * (1 - counts[k] / (int(r["n_queries"]) * len(rows))),
                k,
            )
        close(
            s["R1_pct"],
            sum(int(r["n_queries"]) * float(r["R1_pct"]) for r in sku) / N,
            key,
        )
    training = index("training", "run")
    require(
        set(training) == {(tag,) for tag in runs if tag.startswith("v2_convnext")},
        "training",
    )
    for (tag,), row in training.items():
        cfg = json.loads((ROOT / "configs_exp" / f"{tag}.json").read_text())
        require(
            int(row["steps"]) == 9800 and row["head_sha256"] == cfg["init_head_sha256"],
            tag,
        )
    print("OK: 28 models, 196 protocol scores, 540 product rows and paired errors")


def verify_benchmarks():
    for prefix, table, count in (("bench", "inference", 5), ("graph", "graphs", 4)):
        rows = index(table, "run", "batch")
        checked = set()
        for file in (OUT / "benchmarks").glob(f"{prefix}_*.json"):
            data = json.loads(file.read_text())
            checks = data["idle_checks"]
            require(
                len(checks) == 6
                and all(
                    c["clean"] and c["util"] < 10 and not c["foreign"] for c in checks
                ),
                file.name,
            )
            for batch in data["rows"]:
                key = data["tag"], str(batch["batch"])
                checked.add(key)
                r = rows[key]
                times = batch["raw_ms"]
                require(len(times) == 3 and sum(map(len, times)) == int(r["n"]), key)
                means = [mean(series) for series in times]
                for i, t in enumerate(means, 1):
                    close(r[f"run{i}_ms"], t, key)
                close(r["mean_ms"], mean(means), key)
                close(r["sd_between_runs_ms"], stdev(means), key)
                close(r["peak_MiB"], batch["peak_MiB"], key)
                close(r["params"], data["params"], key)
                close(
                    r["speedup"],
                    float(rows["teacher", key[1]]["mean_ms"]) / mean(means),
                    key,
                )
        require(checked == set(rows) and len(rows) == 2 * count, table)
    print("OK: 18 latency measurements, three repeats each")


if __name__ == "__main__":
    verify_quality()
    verify_benchmarks()
