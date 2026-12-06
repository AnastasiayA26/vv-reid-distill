from __future__ import annotations

import numpy as np


def retrieval_metrics(emb: np.ndarray, labels: np.ndarray, ks=(1, 3, 5)):
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1)
    out = {}
    for k in ks:
        top = labels[order[:, :k]]
        out[f"recall@{k}"] = float((top == labels[:, None]).any(axis=1).mean())
    nearest = order[:, 0]
    out["top1_accuracy"] = float((labels[nearest] == labels).mean())

    pos_sims, neg_sims = [], []
    for i in range(len(labels)):
        pos = (labels == labels[i])
        pos[i] = False
        neg = ~pos
        neg[i] = False
        if pos.any():
            pos_sims.append(float(np.max(sim[i, pos])))
        if neg.any():
            neg_sims.append(float(np.max(sim[i, neg])))
    out["mean_best_positive_cosine"] = float(np.mean(pos_sims)) if pos_sims else float("nan")
    out["mean_nearest_negative_cosine"] = float(np.mean(neg_sims)) if neg_sims else float("nan")
    out["mean_positive_negative_margin"] = out["mean_best_positive_cosine"] - out["mean_nearest_negative_cosine"]
    return out
