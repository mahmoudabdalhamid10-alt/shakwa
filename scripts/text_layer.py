# -*- coding: utf-8 -*-
"""Score the free-text layer on the two real-language corpora.

  python scripts/text_layer.py

Writes reports/text_metrics.json.

What is measured, per source and never merged:
  coverage        share of real patient descriptions where the lexicon finds at
                  least one finding the model can use
  findings/row    how many findings a typical complaint activates
  end-to-end      top-1 accuracy of the full pipeline (text -> findings -> the
                  49-condition model) on the rows whose label exists in DDXPlus
  text-only       a TF-IDF + logistic regression classifier trained and scored
                  inside that source alone. Different label space (22 or 24
                  conditions), so it is a reference point, not a merge.

The honest headline: neither corpus shares DDXPlus's label space beyond a
couple of conditions, so they cannot raise the accuracy number. They measure
whether a typed complaint is understood at all.
"""
import csv
import json
import os
import re
import sys
import unicodedata

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import bench_common as bc
from lexicon import NEGATIONS, PLACES, SYMPTOMS

RAW = os.path.join("data", "raw", "text")

AR_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه",
                        "ؤ": "و", "ئ": "ي", "ـ": ""})
TASHKEEL = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")

EXACT = {"pneumonia": "Pneumonia",
         "gastroesophageal reflux disease": "GERD"}
LOOSE = {"common cold": "URTI",
         "bronchial asthma": "Bronchospasm / acute asthma exacerbation"}


def norm(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = TASHKEEL.sub("", text)
    text = text.translate(AR_MAP)
    text = re.sub(r"\b(but|however|although)\b|لكن|بس ", " | ", text)
    text = re.sub(r"[.,!?;؛،:]+", " | ", text)
    text = re.sub(r"[^\w\u0600-\u06ff|]+", " ", text)
    return " " + re.sub(r"\s+", " ", text).strip() + " "


def build(feature_index):
    """[(feature ids, compiled regex per language)] for every lexicon entry."""
    entries = []
    for feats, en, ar in SYMPTOMS + PLACES:
        ids = [feature_index[f] for f in feats if f in feature_index]
        if not ids:
            continue
        pats = []
        for phrases in (en, ar):
            alts = "|".join(re.escape(norm(p).strip()) for p in sorted(phrases, key=len,
                                                                      reverse=True))
            if not alts:
                continue
            # Arabic attaches "and"/"so" to the following word, so the left
            # boundary must accept them; Latin keeps a plain space boundary
            is_ar = any("\u0600" <= ch <= "\u06ff" for ch in "".join(phrases))
            pats.append(re.compile(("(?:^|[\sوف])" if is_ar else "(?:^| )") + "(?:" + alts + ")"))
        entries.append({"f": ids, "en": en, "ar": ar, "pats": pats})
    return entries


def extract(entries, text):
    """Return the list of feature ids a complaint activates, negations dropped."""
    t = norm(text)
    hits = []
    for e in entries:
        for pat in e["pats"]:
            m = pat.search(t)
            if not m:
                continue
            window = t[max(0, m.start() - 26):m.start() + 1]   # keep the separating space
            window = window.rsplit("|", 1)[-1]   # a negation does not cross a clause break
            if any(n in window for n in NEGATIONS):
                continue
            hits.extend(e["f"])
            break
    seen, out = set(), []
    for i in hits:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def load_corpora():
    g = []
    for split in ("train", "test"):
        p = os.path.join(RAW, f"gretel_{split}.jsonl")
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            g.append({"text": r["input_text"], "label": r["output_text"].strip().lower(),
                      "split": split})
    s = []
    with open(os.path.join(RAW, "symptom2disease.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s.append({"text": r["text"], "label": r["label"].strip().lower(),
                      "split": "all"})
    return {"gretel": g, "symptom2disease": s}


def pipeline_predict(rows, entries, feature_names, cond_index, model_dir):
    """Run the exported browser model on the extracted findings."""
    d = json.load(open(os.path.join(model_dir, "model.json"), encoding="utf-8"))
    import numpy as np
    L = np.asarray(d["peb"]["L"], np.float32)
    w = np.asarray(d["peb"]["w"], np.float32)
    b = np.asarray(d["peb"]["b"], np.float32)
    mp = {k: np.asarray(v, np.float32) for k, v in d["mlp"].items()}
    n_f = len(feature_names)
    out = []
    for r in rows:
        ids = extract(entries, r["text"])
        x = np.zeros(n_f + 9, np.float32)
        x[ids] = 1.0
        x[n_f + 3] = 1.0        # age bucket 30-39, the neutral middle
        x[n_f + 8] = 1.0        # sex = male placeholder, constant for all rows
        z1 = L.T @ (x * w) + b
        p1 = np.exp(z1 - z1.max())
        p1 /= p1.sum()
        cnt = float(len(ids))
        inv = 1.0 / np.sqrt(max(cnt, 1.0))
        e = mp["E"][ids].sum(0) * inv if ids else np.zeros(mp["E"].shape[1], np.float32)
        z0 = np.concatenate([e, [0.35, 1.0, np.log1p(cnt)]]).astype(np.float32)
        h1 = np.maximum(z0 @ mp["W1"] + mp["b1"], 0)
        h2 = np.maximum(h1 @ mp["W2"] + mp["b2"], 0)
        z2 = h2 @ mp["W3"] + mp["b3"] + (x[:n_f] @ mp["V"])
        p2 = np.exp(z2 - z2.max())
        p2 /= p2.sum()
        p = 0.5 * p1 + 0.5 * p2
        out.append((ids, p))
    return out


def text_only(rows):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    X = [norm(r["text"]) for r in rows]
    y = [r["label"] for r in rows]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    Xv = vec.fit_transform(X)
    clf = LogisticRegression(max_iter=1000, C=5.0)
    scores = cross_val_score(clf, Xv, y, cv=5, scoring="accuracy")
    return float(scores.mean()), float(scores.std())


def main():
    meta = bc.meta()
    feats = meta["features"]
    fname = [f["name"] for f in feats]
    findex = {n: i for i, n in enumerate(fname)}
    conds = [c["name"] for c in meta["conditions"]]
    cindex = {c: i for i, c in enumerate(conds)}
    entries = build(findex)
    print(f"lexicon: {len(entries)} entries, "
          f"{sum(len(e['f']) for e in entries)} feature links")

    corpora = load_corpora()
    result = {"lexicon": {"entries": len(entries),
                          "feature_links": sum(len(e["f"]) for e in entries)},
              "sources": {}}
    for name, rows in corpora.items():
        hits = [extract(entries, r["text"]) for r in rows]
        cov = float(np.mean([len(h) > 0 for h in hits]))
        result["sources"][name] = {
            "rows": len(rows),
            "labels": len({r["label"] for r in rows}),
            "coverage": cov,
            "mean_findings": float(np.mean([len(h) for h in hits])),
            "examples_without_findings": [r["text"][:120] for r, h in zip(rows, hits)
                                          if not h][:5],
        }
        print(f"{name}: {len(rows)} rows, coverage {cov*100:.1f}%, "
              f"{result['sources'][name]['mean_findings']:.2f} findings/row")

        # end-to-end on the rows whose label really exists in DDXPlus
        for label, target in EXACT.items():
            sub = [r for r in rows if r["label"] == label]
            if not sub:
                continue
            preds = pipeline_predict(sub, entries, fname, cindex, "demo")
            y = cindex[target]
            top1 = np.mean([p.argmax() == y for _, p in preds])
            top3 = np.mean([y in np.argsort(-p)[:3] for _, p in preds])
            key = f"end_to_end:{label}->{target}"
            result["sources"][name][key] = {"rows": len(sub), "top1": float(top1),
                                            "top3": float(top3)}
            print(f"  {label} -> {target}: n={len(sub)} top1={top1*100:.0f}% "
                  f"top3={top3*100:.0f}%")
        loose = {}
        for label, target in LOOSE.items():
            sub = [r for r in rows if r["label"] == label]
            if sub:
                loose[f"{label}->{target}"] = len(sub)
        if loose:
            result["sources"][name]["loose_label_overlap_not_counted"] = loose

        acc, sd = text_only(rows)
        result["sources"][name]["text_only_classifier"] = {
            "accuracy_5fold": acc, "std": sd,
            "note": "trained inside this source alone; its label space is not DDXPlus's"}
        print(f"  text-only classifier inside {name}: {acc*100:.1f}% (+-{sd*100:.1f})")

    json.dump(result, open(os.path.join("reports", "text_metrics.json"), "w"), indent=1)
    print("wrote reports/text_metrics.json")


if __name__ == "__main__":
    main()
