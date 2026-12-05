# -*- coding: utf-8 -*-
"""Shared data plumbing and metrics for the shakwa model bench.

Every candidate model is measured on exactly the same inputs: the same
held-out cases, the same random subset of findings at each size, the same
seed. Nothing here trains anything.
"""
import json
import os

import numpy as np
import scipy.sparse as sp

DATA, BENCH = "data", "artifacts/bench"
KS = (1, 2, 3, 5, 8, 12, 20)
N_CLASSES = 49


def ensure():
    os.makedirs(BENCH, exist_ok=True)


def meta():
    with open(os.path.join(DATA, "feature_names.json"), encoding="utf-8") as f:
        return json.load(f)


def load_split(split_id):
    """0 = train, 1 = validate, 2 = test. Returns CSR findings, y, age, sex."""
    d = np.load(os.path.join(DATA, "features.npz"))
    n, p = int(d["n_cases"]), int(d["n_features"])
    X = sp.csr_matrix(
        (np.ones(len(d["indices"]), np.float32), d["indices"], d["indptr"]), shape=(n, p)
    )
    m = d["split"] == split_id
    return (
        X[m].tocsr(),
        d["y"][m].astype(np.int64),
        d["age"][m].astype(np.float32),
        d["sex"][m].astype(np.float32),
    )


def take_k(X, k_array, rng):
    """Keep at most k findings per row, chosen uniformly at random.

    Exact, vectorised: sort each row's findings by a random key and keep the
    first k. k_array is per row, so the same code serves the evaluation sweep
    and the training-time augmentation.
    """
    counts = np.diff(X.indptr)
    kk = np.minimum(np.asarray(k_array, dtype=np.int64), counts)
    n = X.shape[0]
    rows = np.repeat(np.arange(n), counts)
    order = np.lexsort((rng.random(X.nnz), rows))
    starts = np.concatenate([[0], np.cumsum(counts)])
    sorted_rows = rows[order]
    rank = np.arange(X.nnz) - starts[sorted_rows]
    sel = order[rank < kk[sorted_rows]]
    idx = X.indices[sel].astype(np.int32)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows[sel], minlength=n))]).astype(np.int64)
    return sp.csr_matrix((np.ones(len(idx), np.float32), idx, indptr), shape=X.shape)


def prep_test(seed=7):
    """Cache the fixed evaluation subsets for validate and test."""
    ensure()
    for split_id, tag in ((2, "test"), (1, "val")):
        X, y, age, sex = load_split(split_id)
        rng = np.random.default_rng(seed)
        counts = np.diff(X.indptr)
        np.savez(os.path.join(BENCH, f"{tag}_meta.npz"), y=y, age=age, sex=sex,
                 n_findings=counts.astype(np.int32))
        sp.save_npz(os.path.join(BENCH, f"{tag}_full.npz"), X)
        for k in KS:
            Xk = take_k(X, np.full(X.shape[0], k), rng)
            sp.save_npz(os.path.join(BENCH, f"{tag}_k{k}.npz"), Xk)
        print(f"{tag}: {X.shape[0]:,} cases, {len(KS)} subsets cached", flush=True)


def load_subsets(tag):
    """{'full': X, 1: X, 2: X, ...} plus y/age/sex."""
    m = np.load(os.path.join(BENCH, f"{tag}_meta.npz"))
    out = {"y": m["y"], "age": m["age"], "sex": m["sex"], "n_findings": m["n_findings"]}
    out["full"] = sp.load_npz(os.path.join(BENCH, f"{tag}_full.npz"))
    for k in KS:
        out[k] = sp.load_npz(os.path.join(BENCH, f"{tag}_k{k}.npz"))
    return out


def prep_train_aug(base=400000, replicas=4, seed=13, tag="aug"):
    """Training matrix where every replica shows a different number of findings.

    This is the fix for the low-evidence end of the curve: the old protocol
    kept 30/60/100% of findings, which on average still leaves several, so a
    one-finding query was out of distribution.
    """
    ensure()
    X, y, age, sex = load_split(0)
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], min(base, X.shape[0]), replace=False)
    Xb, yb, ab, sb = X[idx], y[idx], age[idx], sex[idx]
    counts = np.diff(Xb.indptr)
    parts = [take_k(Xb, rng.integers(1, counts + 1), rng) for _ in range(replicas)]
    Xa = sp.vstack(parts, format="csr")
    np.savez(
        os.path.join(BENCH, f"train_{tag}.npz"),
        indices=Xa.indices, indptr=Xa.indptr,
        y=np.concatenate([yb] * replicas),
        age=np.concatenate([ab] * replicas),
        sex=np.concatenate([sb] * replicas),
        n_features=np.int32(Xa.shape[1]),
    )
    print(f"train_{tag}: {Xa.shape[0]:,} rows x {Xa.shape[1]} features", flush=True)


def prep_train_old(base=300000, seed=42):
    """The v1 protocol: 300k rows, three copies at 30/60/100% of findings."""
    ensure()
    X, y, age, sex = load_split(0)
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], min(base, X.shape[0]), replace=False)
    Xb, yb, ab, sb = X[idx], y[idx], age[idx], sex[idx]
    counts = np.diff(Xb.indptr)
    parts = [take_k(Xb, np.maximum(1, np.round(counts * f)).astype(np.int64), rng)
             for f in (0.3, 0.6, 1.0)]
    Xa = sp.vstack(parts, format="csr")
    np.savez(
        os.path.join(BENCH, "train_old.npz"),
        indices=Xa.indices, indptr=Xa.indptr,
        y=np.concatenate([yb] * 3),
        age=np.concatenate([ab] * 3),
        sex=np.concatenate([sb] * 3),
        n_features=np.int32(Xa.shape[1]),
    )
    print(f"train_old: {Xa.shape[0]:,} rows x {Xa.shape[1]} features", flush=True)


def load_train(tag="aug"):
    d = np.load(os.path.join(BENCH, f"train_{tag}.npz"))
    p = int(d["n_features"])
    X = sp.csr_matrix((np.ones(len(d["indices"]), np.float32), d["indices"], d["indptr"]),
                      shape=(len(d["y"]), p))
    return X, d["y"].astype(np.int64), d["age"], d["sex"]


# ---------------------------------------------------------------- metrics
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def topk_hit(P, y, k):
    if k >= P.shape[1]:
        return 1.0
    top = np.argpartition(-P, k - 1, axis=1)[:, :k]
    return float(np.mean((top == y[:, None]).any(axis=1)))


def ece(P, y, bins=15):
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def summarize(P, y):
    lp = np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None))
    return {
        "n": int(len(y)),
        "top1": topk_hit(P, y, 1),
        "top3": topk_hit(P, y, 3),
        "top5": topk_hit(P, y, 5),
        "log_loss": float(-lp.mean()),
        "ece": ece(P, y),
        "mean_conf": float(P.max(axis=1).mean()),
    }
