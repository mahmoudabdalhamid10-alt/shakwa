# -*- coding: utf-8 -*-
"""Turn the winning bench models into the shipped artifacts.

  python scripts/finalize.py

Writes
  demo/model.json        the blend, compact enough to inline in one HTML page
  reports/metrics.json   every number the README quotes
  reports/per_class.csv  per-condition precision / recall / F1
  reports/confusion_matrix.npy

The shipped model is the blend of the per-evidence log-odds model and the
embedding MLP. It was chosen on the validation split (mean top-1 across
1, 2, 3, 5 and 8 findings) and then confirmed once on the test split.
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import bench_common as bc
from bench_models import MLP, PEB
from labels_ar import COND_AR, arabic_for
from text_layer import build as build_lexicon

BENCH = bc.BENCH
W = 0.5


def _r(a, nd=4):
    """Round to a fixed number of decimals as real Python floats.

    Rounding a float32 and calling tolist() gives the shortest repr that
    round-trips the float32, which is 17 digits long and triples the file.
    """
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def blend_probs(peb, mlp, X, age, sex):
    a = bc.softmax(peb.logits(X, age, sex))
    b = bc.softmax(mlp.logits(X, age, sex))
    return W * a + (1 - W) * b


def tune_T(P, y, grid=np.arange(0.4, 2.01, 0.02)):
    best, best_ll = 1.0, np.inf
    for T in grid:
        Q = np.power(np.clip(P, 1e-12, None), 1.0 / T)
        Q /= Q.sum(1, keepdims=True)
        ll = -np.log(np.clip(Q[np.arange(len(y)), y], 1e-12, None)).mean()
        if ll < best_ll:
            best, best_ll = float(T), ll
    return best


def sharpen(P, T):
    Q = np.power(np.clip(P, 1e-12, None), 1.0 / T)
    return Q / Q.sum(1, keepdims=True)



def _clean_en(label):
    """Make raw DDXPlus evidence labels readable: 'pain somewhere? = top of the head'
    becomes 'Pain somewhere: top of the head', and yes/no answers read as words."""
    s = re.sub(r"\?\s*=\s*", ": ", label)
    s = s.replace(" = ", ": ")
    s = re.sub(r":\s*Y$", ": Yes", s)
    s = re.sub(r":\s*N$", ": No", s)
    return s[:1].upper() + s[1:] if s else s

def main():
    peb = PEB.load(os.path.join(BENCH, "state", "peb"))
    mlp = MLP.load(os.path.join(BENCH, "state", "mlp"))
    meta = bc.meta()
    conds = meta["conditions"]
    names = [c["name"] for c in conds]

    val = bc.load_subsets("val")
    test = bc.load_subsets("test")

    # --- one temperature for the blend, fitted on validate over the whole range
    zs, ys = [], []
    for k in [1, 2, 3, 5, 8, "full"]:
        X = val[k]
        zs.append(blend_probs(peb, mlp, X, val["age"], val["sex"])[:20000])
        ys.append(val["y"][:20000])
    T = tune_T(np.vstack(zs), np.concatenate(ys))
    print(f"blend temperature = {T:.2f}")

    # --- test metrics
    by_k = {}
    Pfull = None
    for k in ["full"] + list(bc.KS):
        P = sharpen(blend_probs(peb, mlp, test[k], test["age"], test["sex"]), T)
        s = bc.summarize(P, test["y"])
        by_k[str(k)] = s
        if k == "full":
            Pfull = P
    y = test["y"]
    full = by_k.pop("full")

    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    pred = Pfull.argmax(1)
    p, r, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(len(names))),
                                                    zero_division=0)
    top3 = np.argpartition(-Pfull, 2, axis=1)[:, :3]
    per_class = [{"condition": names[i], "support": int(sup[i]), "precision": float(p[i]),
                  "recall": float(r[i]), "f1": float(f1[i]),
                  "top3_recall": float(np.mean((top3[y == i] == i).any(1)))
                  if sup[i] else None} for i in range(len(names))]
    cm = confusion_matrix(y, pred, labels=list(range(len(names))))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = []
    for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:15], off.shape)):
        pairs.append({"true": names[i], "predicted": names[j], "count": int(off[i, j])})

    v1 = json.load(open("reports/v1_metrics.json"))
    sel = json.load(open(os.path.join(BENCH, "selection.json")))
    lgb = json.load(open(os.path.join(BENCH, "direct_lgbm.json"))) if os.path.exists(
        os.path.join(BENCH, "direct_lgbm.json")) else None

    metrics = {
        "model": {
            "shipped": "blend: per-evidence log-odds (0.5) + embedding MLP (0.5)",
            "blend_weight_peb": W,
            "temperature": T,
            "selection_rule": "highest mean top-1 on the validation split across "
                              "1, 2, 3, 5 and 8 findings, then confirmed on test",
            "candidates": {
                "per-evidence log-odds": sel["peb"]["test"],
                "embedding MLP": sel["mlp"]["test"],
                "blend": sel.get("blend0.5", {}).get("test"),
            },
            "validation": {"per-evidence log-odds": sel["peb"]["val"],
                           "embedding MLP": sel["mlp"]["val"],
                           "blend": sel.get("blend0.5", {}).get("val")},
            "gradient_boosting": ({"by_findings": lgb["by_findings"],
                                   "note": "60 rounds, 200k-row training subsample, "
                                           "15 leaves: the time budget on one CPU"}
                                  if lgb else None),
        },
        "full": full,
        "by_findings": by_k,
        "per_class": sorted(per_class, key=lambda d: d["f1"]),
        "top_confusions": pairs,
        "baseline_majority_top1": float(sup.max() / len(y)),
        "v1": {"full": v1["full"], "by_findings": v1["by_findings"]},
    }
    os.makedirs("reports", exist_ok=True)
    json.dump(metrics, open("reports/metrics.json", "w"), indent=1)
    np.save("reports/confusion_matrix.npy", cm)
    import csv as _csv
    with open("reports/per_class.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(per_class[0]))
        w.writeheader()
        w.writerows(per_class)
    print("full:", {k: round(v, 4) for k, v in full.items() if k != "n"})
    for k, v in by_k.items():
        print(f"  k={k}: top1={v['top1']:.3f} top3={v['top3']:.3f}")

    # --- ship it
    feats = meta["features"]
    prior = np.bincount(np.load(os.path.join(bc.BENCH, "test_meta.npz"))["y"],
                        minlength=len(names)).astype(float)
    payload = {
        "model": {
            "type": "blend of per-evidence log-odds and embedding MLP",
            "blend": W,
            "temperature": T,
            "n_features": len(feats),
            "n_conditions": len(conds),
            "trained_on": "DDXPlus train split, 400k cases x 4 completeness levels",
        },
        "features": [{"name": f["name"], "en": _clean_en(f.get("label_en", f["name"])),
                      "ar": arabic_for(f) if f.get("code") else None,
                      "kind": f.get("kind", "binary"), "n": int(f.get("n_cases", 0)),
                      "ant": bool(f.get("is_antecedent", False))} for f in feats],
        "conditions": [{"name": c["name"], "ar": COND_AR.get(c["name"], c["name"]),
                        "icd10": c["icd10"], "severity": c["severity"],
                        "prior": round(float(prior[i] / prior.sum()), 5)}
                       for i, c in enumerate(conds)],
        "peb": {"L": _r(peb.L), "w": _r(peb.w), "b": _r(peb.b)},
        "mlp": {k: _r(v) for k, v in mlp.P.items()},
        "lexicon": [{"f": e["f"], "en": e["en"], "ar": e["ar"]}
                    for e in build_lexicon({f["name"]: i for i, f in enumerate(feats)})],
        "metrics": {"full_top1": full["top1"], "full_top3": full["top3"],
                    "by_findings": {k: {"top1": v["top1"], "top3": v["top3"]}
                                    for k, v in by_k.items()}},
    }
    os.makedirs("demo", exist_ok=True)
    with open("demo/model.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote demo/model.json ({os.path.getsize('demo/model.json')/1024:.0f} KB)")
    missing = sum(1 for f in payload["features"] if not f["ar"])
    print(f"{missing} features without an Arabic label")


if __name__ == "__main__":
    main()
