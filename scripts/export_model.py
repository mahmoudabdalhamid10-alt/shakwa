#!/usr/bin/env python3
"""Export the trained model as one JSON file the browser can run.

The demo does the arithmetic itself: z = x @ W^T + b, softmax(z / T).
49 conditions x 518 features is small enough to ship as JSON (~250 KB).
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from labels_ar import COND_AR, arabic_for  # noqa: E402

ART, OUT = "artifacts", os.path.join("demo", "model.json")


def main():
    m = np.load(os.path.join(ART, "model.npz"))
    meta = json.load(open(os.path.join(ART, "model_meta.json")))
    coef, intercept = m["coef"], m["intercept"]
    T = float(m["temperature"])
    feats = meta["features"]
    conds = meta["conditions"]

    # condition priors from the training split, for a "no information" fallback
    d = np.load("data/features.npz")
    prior = np.bincount(d["y"][d["split"] == 0], minlength=len(conds)).astype(float)
    prior /= prior.sum()

    out_feats = []
    for i, f in enumerate(feats):
        item = {"name": f["name"], "en": f.get("label_en", f["name"]),
                "ar": arabic_for(f) if f.get("code") else None,
                "kind": f.get("kind", "binary"), "n": int(f.get("n_cases", 0)),
                "ant": bool(f.get("is_antecedent", False))}
        out_feats.append(item)

    out_conds = []
    for i, c in enumerate(conds):
        out_conds.append({"name": c["name"], "ar": COND_AR.get(c["name"], c["name"]),
                          "icd10": c["icd10"], "severity": c["severity"],
                          "prior": round(float(prior[i]), 5)})

    payload = {
        "model": {"type": "multinomial logistic regression", "temperature": T,
                  "trained_rows": meta["trained_on_rows"], "C": meta["C"],
                  "n_features": len(out_feats), "n_conditions": len(out_conds)},
        "features": out_feats,
        "conditions": out_conds,
        "coef": np.round(coef, 4).tolist(),
        "intercept": np.round(intercept, 4).tolist(),
    }
    os.makedirs("demo", exist_ok=True)
    json.dump(payload, open(OUT, "w"), ensure_ascii=False, separators=(",", ":"))
    missing_ar = sum(1 for f in out_feats if not f["ar"])
    print(f"wrote {OUT} ({os.path.getsize(OUT)/1024:.0f} KB); "
          f"{len(out_feats)} features, {len(out_conds)} conditions, "
          f"{missing_ar} features without an Arabic label")


if __name__ == "__main__":
    main()
