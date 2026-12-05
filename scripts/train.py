#!/usr/bin/env python3
"""Train and evaluate the symptom -> condition model.

  python scripts/train.py --stage fit     # trains, calibrates, saves artifacts/model.npz
  python scripts/train.py --stage eval    # metrics on the held-out test split

Model: multinomial logistic regression over the multi-hot findings, plus age and
sex. Trained with evidence dropout (each case is seen at several completeness
levels) so the same model is usable when a user has entered only a few findings.
"""
import argparse, json, os, time
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

ART = "artifacts"


def load(split=None):
    d = np.load("data/features.npz")
    n, p = int(d["n_cases"]), int(d["n_features"])
    X = sp.csr_matrix((np.ones(len(d["indices"]), dtype=np.float32), d["indices"], d["indptr"]),
                      shape=(n, p))
    meta = json.load(open("data/feature_names.json"))
    extra = sp.csr_matrix(np.column_stack([d["age"] / 100.0, d["sex"].astype(np.float32)]))
    X = sp.hstack([X, extra], format="csr")
    y = d["y"]
    s = d["split"]
    if split is not None:
        mask = s == split
        X, y = X[mask], y[mask]
    return X, y, meta


def dropout_copy(X, rng, keep):
    """Randomly hide findings inside each row; age/sex live in the last 2 columns."""
    Xt = X[:, :-2].tocsr()
    extra = X[:, -2:].toarray()
    counts = np.diff(Xt.indptr)
    mask = rng.random(Xt.nnz) < keep
    new_counts = np.bincount(np.repeat(np.arange(Xt.shape[0]), counts)[mask],
                             minlength=Xt.shape[0])
    indptr = np.concatenate([[0], np.cumsum(new_counts)])
    Xd = sp.csr_matrix((Xt.data[mask], Xt.indices[mask], indptr), shape=Xt.shape)
    return sp.hstack([Xd, sp.csr_matrix(extra)], format="csr")


def fit(args):
    t0 = time.time()
    X, y, meta = load(0)
    n_base = min(args.sample, X.shape[0])
    rng = np.random.default_rng(42)
    rows = rng.choice(X.shape[0], n_base, replace=False)
    Xb, yb = X[rows], y[rows]
    parts_X, parts_y = [], []
    for keep in (0.3, 0.6, 1.0):
        parts_X.append(dropout_copy(Xb, rng, keep))
        parts_y.append(yb)
    Xtr = sp.vstack(parts_X, format="csr")
    ytr = np.concatenate(parts_y)
    print(f"training on {Xtr.shape[0]:,} rows x {Xtr.shape[1]} features", flush=True)
    clf = LogisticRegression(C=args.C, max_iter=args.iters, solver="lbfgs")
    clf.fit(Xtr, ytr)
    print(f"fit in {time.time()-t0:.0f}s", flush=True)

    # temperature scaling on the validation split
    Xv, yv, _ = load(1)
    iv = rng.choice(Xv.shape[0], min(60000, Xv.shape[0]), replace=False)
    Xv, yv = Xv[iv], yv[iv]
    logits = clf.decision_function(Xv)
    T = tune_temperature(logits, yv)
    print(f"temperature = {T:.3f}", flush=True)

    os.makedirs(ART, exist_ok=True)
    np.savez_compressed(os.path.join(ART, "model.npz"),
                        coef=clf.coef_.astype(np.float32),
                        intercept=clf.intercept_.astype(np.float32),
                        classes=clf.classes_.astype(np.int16),
                        temperature=np.float32(T))
    json.dump({"features": meta["features"] + [
                   {"name": "age", "label_en": "age", "kind": "numeric", "n_cases": 0},
                   {"name": "sex", "label_en": "sex (1 = male)", "kind": "binary", "n_cases": 0}],
               "conditions": meta["conditions"],
               "trained_on_rows": int(Xtr.shape[0]),
               "sample_rows": int(n_base),
               "C": args.C,
               "temperature": T}, open(os.path.join(ART, "model_meta.json"), "w"))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def tune_temperature(logits, y, grid=np.arange(0.5, 3.01, 0.05)):
    best, best_ll = 1.0, np.inf
    for T in grid:
        p = softmax(logits / T)
        ll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()
        if ll < best_ll:
            best, best_ll = float(T), ll
    return best


def ece(proba, y, bins=15):
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            total += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(total)


def eval_model(args):
    from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                                 confusion_matrix, log_loss)
    d = np.load(os.path.join(ART, "model.npz"))
    coef, intercept, classes, T = d["coef"], d["intercept"], d["classes"], float(d["temperature"])
    meta = json.load(open(os.path.join(ART, "model_meta.json")))
    names = [c["name"] for c in meta["conditions"]]

    def predict(X):
        z = np.asarray(X @ coef.T) + intercept
        return softmax(z / T)

    X, y, _ = load(2)
    rng = np.random.default_rng(7)
    n = X.shape[0]
    results = {}

    # ---- full evidence
    t0 = time.time()
    P = predict(X)
    pred = P.argmax(1)
    top3 = np.argsort(-P, 1)[:, :3]
    top5 = np.argsort(-P, 1)[:, :5]
    results["full"] = {
        "n": int(n),
        "top1": float(accuracy_score(y, pred)),
        "top3": float(np.mean([y[i] in top3[i] for i in range(n)])),
        "top5": float(np.mean([y[i] in top5[i] for i in range(n)])),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "log_loss": float(log_loss(y, P, labels=list(range(len(names))))),
        "ece": ece(P, y),
    }
    print("full evidence:", {k: round(v, 4) for k, v in results["full"].items() if k != "n"}, flush=True)

    # ---- accuracy by how many findings are known
    curve = {}
    Xc = X.tocsr()
    counts = np.diff(Xc.indptr)
    for k in (1, 2, 3, 5, 8, 12, 20):
        indptr = [0]
        idx = []
        for i in range(n):
            row = Xc.indices[Xc.indptr[i]:Xc.indptr[i + 1]]
            sym = row[row < Xc.shape[1] - 2]
            pick = sym if len(sym) <= k else rng.choice(sym, k, replace=False)
            idx.extend(pick.tolist())
            idx.extend(row[row >= Xc.shape[1] - 2].tolist())
            indptr.append(len(idx))
        Xk = sp.csr_matrix((np.ones(len(idx), dtype=np.float32), np.asarray(idx),
                            np.asarray(indptr)), shape=Xc.shape)
        Pk = predict(Xk)
        pk = Pk.argmax(1)
        t3 = np.argsort(-Pk, 1)[:, :3]
        curve[k] = {"top1": float(accuracy_score(y, pk)),
                    "top3": float(np.mean([y[i] in t3[i] for i in range(n)])),
                    "mean_confidence": float(Pk.max(1).mean())}
        print(f"k={k}: top1={curve[k]['top1']:.3f} top3={curve[k]['top3']:.3f}", flush=True)
    results["by_findings"] = curve

    # ---- per class + confusions
    p, r, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(len(names))),
                                                    zero_division=0)
    per_class = [{"condition": names[i], "support": int(sup[i]), "precision": float(p[i]),
                  "recall": float(r[i]), "f1": float(f1[i]),
                  "top3_recall": float(np.mean([y[j] in top3[j] for j in np.where(y == i)[0]]))
                  if sup[i] else None} for i in range(len(names))]
    cm = confusion_matrix(y, pred, labels=list(range(len(names))))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = []
    for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:15], off.shape)):
        pairs.append({"true": names[i], "predicted": names[j], "count": int(off[i, j])})
    results["per_class"] = sorted(per_class, key=lambda d: d["f1"])
    results["top_confusions"] = pairs
    results["baseline_majority_top1"] = float(sup.max() / n)

    os.makedirs("reports", exist_ok=True)
    json.dump(results, open("reports/metrics.json", "w"), indent=1)
    np.save("reports/confusion_matrix.npy", cm)
    import csv as _csv
    with open("reports/per_class.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(per_class[0]))
        w.writeheader()
        w.writerows(per_class)
    print("wrote reports/metrics.json, per_class.csv, confusion_matrix.npy", flush=True)
    print("weakest classes:", [(c["condition"], round(c["f1"], 2), c["support"]) for c in results["per_class"][:5]])
    print("top confusions:", [(c["true"], c["predicted"], c["count"]) for c in pairs[:6]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["fit", "eval"])
    ap.add_argument("--sample", type=int, default=300000)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=150)
    a = ap.parse_args()
    fit(a) if a.stage == "fit" else eval_model(a)
