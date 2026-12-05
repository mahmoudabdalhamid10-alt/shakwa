#!/usr/bin/env python3
"""Turn the raw DDXPlus files into a clean, documented dataset.

Stages (run_all.py calls these in order, each one fits a small machine):
  python scripts/build_dataset.py --stage cases  --splits train
  python scripts/build_dataset.py --stage cases  --splits validate,test --append
  python scripts/build_dataset.py --stage matrix

Outputs
  data/cases.csv.gz        one row per case, findings in plain English
  data/features.npz        model-ready multi-hot matrix + labels
  data/feature_names.json  feature space definition (order matters)
  data/sample_cases.csv    5,000 rows for browsing
  docs/DATA_DICTIONARY.md  every column and every feature explained
"""
import argparse, collections, csv, gzip, json, os, random, sys
import numpy as np

csv.field_size_limit(10 ** 7)
SPLITS = {"train": "release_train_patients",
          "validate": "release_validate_patients",
          "test": "release_test_patients"}
SPLIT_ID = {"train": 0, "validate": 1, "test": 2}


def parse_list(s):
    """'[\'E_48\', \'E_50\']' -> ['E_48', 'E_50'].  Fast path, no eval()."""
    s = s.strip()
    if not s:
        return []
    if s[0] == "[":
        s = s[1:-1]
    return [x.strip().strip("'\"") for x in s.split(",") if x.strip()]


def build_feature_space(evidences):
    feats = []
    for code, ev in evidences.items():
        if ev["data_type"] == "B":
            feats.append({"code": code, "value": None, "kind": "binary",
                          "question_en": ev["question_en"],
                          "is_antecedent": bool(ev["is_antecedent"])})
        else:
            for v in ev["possible-values"]:
                meaning = ev.get("value_meaning", {}).get(str(v), {})
                feats.append({"code": code, "value": str(v),
                              "kind": "categorical" if ev["data_type"] == "C" else "multi",
                              "question_en": ev["question_en"],
                              "value_en": meaning.get("en"),
                              "is_antecedent": bool(ev["is_antecedent"])})
    for f in feats:
        f["name"] = f["code"] if f["value"] is None else f"{f['code']}_@_{f['value']}"
        if f["value"] is None:
            f["label_en"] = f["question_en"]
        elif f["value_en"] in (None, "", "NA"):
            f["label_en"] = f"{f['question_en']} ({f['value']})"
        else:
            f["label_en"] = f"{f['question_en']} = {f['value_en']}"
    return feats


def load_meta(raw):
    evidences = json.load(open(os.path.join(raw, "release_evidences.json")))
    conditions = json.load(open(os.path.join(raw, "release_conditions.json")))
    return evidences, conditions, build_feature_space(evidences)


def stage_cases(raw, out, splits, append):
    evidences, conditions, feats = load_meta(raw)
    tok_index = {f["name"]: i for i, f in enumerate(feats)}
    label_by_tok = [f["label_en"] for f in feats]
    path = os.path.join(out, "cases.csv.gz")
    n0 = 0
    if append and os.path.exists(path):
        with gzip.open(path, "rt") as f:
            n0 = sum(1 for _ in f) - 1
    mode = "at" if append else "wt"
    with gzip.open(path, mode, newline="", compresslevel=3) as cf:
        w = csv.writer(cf)
        if not append:
            w.writerow(["case_id", "split", "age", "sex", "condition", "icd10",
                        "severity", "n_findings", "initial_finding", "findings",
                        "findings_text"])
        n = 0
        for split in splits:
            with open(os.path.join(raw, SPLITS[split]), newline="") as f:
                for row in csv.DictReader(f):
                    ev = parse_list(row["EVIDENCES"])
                    cond = row["PATHOLOGY"]
                    n += 1
                    w.writerow([f"c{n0 + n:07d}", split, row["AGE"], row["SEX"], cond,
                                conditions[cond]["icd10-id"], conditions[cond]["severity"],
                                len(ev), row["INITIAL_EVIDENCE"], ";".join(ev),
                                ";".join(label_by_tok[tok_index[t]] for t in ev if t in tok_index)])
            print(f"  {split}: {n:,} rows so far", flush=True)
    print(f"wrote {path} ({n0 + n:,} cases)")


def stage_matrix(raw, out):
    evidences, conditions, feats = load_meta(raw)
    tok_index = {f["name"]: i for i, f in enumerate(feats)}
    label_names = sorted(conditions)
    label_index = {c: i for i, c in enumerate(label_names)}
    indices, indptr, labels, ages, sexes, splits = [], [0], [], [], [], []
    freq = collections.Counter()
    for split, fname in SPLITS.items():
        with open(os.path.join(raw, fname), newline="") as f:
            for row in csv.DictReader(f):
                ids = [tok_index[t] for t in parse_list(row["EVIDENCES"]) if t in tok_index]
                indices.extend(ids)
                indptr.append(len(indices))
                for i in ids:
                    freq[i] += 1
                labels.append(label_index[row["PATHOLOGY"]])
                ages.append(min(int(float(row["AGE"])), 120))
                sexes.append(1 if row["SEX"] == "M" else 0)
                splits.append(SPLIT_ID[split])
        print(f"  {split} done ({len(labels):,})", flush=True)

    used = [i for i in range(len(feats)) if freq[i] > 0]
    remap = {old: new for new, old in enumerate(used)}
    indices = np.asarray([remap[i] for i in indices], dtype=np.int32)
    feature_names = [feats[i] for i in used]
    for i, ft in zip(used, feature_names):
        ft["n_cases"] = int(freq[i])
    np.savez_compressed(os.path.join(out, "features.npz"),
                        indices=indices, indptr=np.asarray(indptr, dtype=np.int64),
                        y=np.asarray(labels, dtype=np.int8),
                        age=np.asarray(ages, dtype=np.uint8),
                        sex=np.asarray(sexes, dtype=np.int8),
                        split=np.asarray(splits, dtype=np.int8),
                        n_features=np.int32(len(feature_names)),
                        n_cases=np.int32(len(labels)))
    json.dump({"features": feature_names,
               "conditions": [{"name": c, "icd10": conditions[c]["icd10-id"],
                               "severity": conditions[c]["severity"]} for c in label_names]},
              open(os.path.join(out, "feature_names.json"), "w"), indent=1)
    print(f"wrote features.npz: {len(labels):,} cases x {len(feature_names)} features")
    return feature_names, conditions, label_names


def stage_docs(raw, out):
    evidences, conditions, feats = load_meta(raw)
    meta = json.load(open(os.path.join(out, "feature_names.json")))
    feats = meta["features"]
    counts = collections.Counter()
    with gzip.open(os.path.join(out, "cases.csv.gz"), "rt") as f:
        for row in csv.DictReader(f):
            counts[row["split"]] += 1
    make_sample(os.path.join(out, "cases.csv.gz"), os.path.join(out, "sample_cases.csv"), 5000)
    write_dictionary(feats, conditions, [c["name"] for c in meta["conditions"]],
                     counts, os.path.join("docs", "DATA_DICTIONARY.md"))


def make_sample(src, dst, n):
    rng = random.Random(7)
    rows = []
    with gzip.open(src, "rt", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        for row in r:
            if len(rows) < n:
                rows.append(row)
            else:
                j = rng.randrange(len(rows) + 1)
                if j < len(rows):
                    rows[j] = row
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(sorted(rows, key=lambda r: (r[4], r[1])))
    print("wrote", dst, len(rows), "rows")


def write_dictionary(feats, conditions, label_names, counts, path):
    total = sum(counts.values())
    with open(path, "w") as f:
        f.write("# Data dictionary - shakwa / DDXPlus\n\n")
        f.write("Source: **DDXPlus** (English variant), Tchango, Valders, Kengne, Goulet, "
                "Bottemanne, Toussaint, Dallaire, Babin, Bacon, Nadeau, Bouthillier, "
                "and Vincent, *NeurIPS 2022 Datasets & Benchmarks*.\n")
        f.write("DOI [10.6084/m9.figshare.22687585](https://doi.org/10.6084/m9.figshare.22687585), "
                "licence **CC-BY 4.0**.\n\n")
        f.write(f"{total:,} synthetic patient cases, {len(feats)} features, "
                f"{len(label_names)} conditions.\n\n")
        f.write("Every case is generated by a medical knowledge base and a rule-based "
                "diagnosis engine. Nothing here comes from real patients.\n\n")
        f.write("## Splits\n\n| split | cases |\n|---|---|\n")
        for k in ("train", "validate", "test"):
            f.write(f"| {k} | {counts.get(k, 0):,} |\n")
        f.write("\n## Columns of `cases.csv.gz`\n\n| column | meaning |\n|---|---|\n")
        for c, m in [
            ("case_id", "row id, stable within a build"),
            ("split", "train / validate / test, as shipped by DDXPlus"),
            ("age", "patient age in years (0-120)"),
            ("sex", "M or F"),
            ("condition", "ground-truth diagnosis - the label"),
            ("icd10", "ICD-10 code of that condition"),
            ("severity", "DDXPlus severity, 1 = most severe ... 5 = least severe"),
            ("n_findings", "how many symptoms/antecedents the case reports"),
            ("initial_finding", "the single finding the patient opens with (raw code)"),
            ("findings", "all findings as raw DDXPlus codes, ';'-separated"),
            ("findings_text", "the same findings in plain English, ';'-separated"),
        ]:
            f.write(f"| `{c}` | {m} |\n")
        f.write("\n## Columns of `features.npz`\n\nSparse multi-hot matrix, one row per "
                "case, in the same order as `cases.csv.gz`.\n\n")
        for c, m in [
            ("indices / indptr", "CSR structure; build with "
             "`scipy.sparse.csr_matrix((ones, indices, indptr))`"),
            ("y", "condition index into `feature_names.json` -> conditions"),
            ("age", "age in years (cap 120)"),
            ("sex", "1 = male, 0 = female"),
            ("split", "0 = train, 1 = validate, 2 = test"),
            ("n_features / n_cases", "matrix shape"),
        ]:
            f.write(f"| `{c}` | {m} |\n")
        f.write("\n## Features\n\nOne feature per evidence-value pair. Binary symptoms are "
                "a single column; categorical and multi-choice findings get one column "
                "per value, so one patient can carry several values of the same question.\n\n"
                "`n_cases` is how many cases report that finding. Features that never "
                "occur in the data are dropped from the matrix.\n\n")
        f.write("| # | code | kind | n_cases | what it means |\n|---|---|---|---|---|\n")
        for i, ft in enumerate(feats):
            f.write(f"| {i} | `{ft['name']}` | {ft['kind']} | {ft.get('n_cases', 0):,} | "
                    f"{ft['label_en'].replace('|', '/')} |\n")
        f.write("\n## Conditions (labels)\n\n| # | condition | ICD-10 | severity |\n|---|---|---|---|\n")
        for i, c in enumerate(label_names):
            f.write(f"| {i} | {c} | {conditions[c]['icd10-id']} | {conditions[c]['severity']} |\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cases", "matrix", "docs"])
    ap.add_argument("--raw", default=os.path.join("data", "raw"))
    ap.add_argument("--out", default="data")
    ap.add_argument("--splits", default="train,validate,test")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    if args.stage == "cases":
        stage_cases(args.raw, args.out, args.splits.split(","), args.append)
    elif args.stage == "matrix":
        stage_matrix(args.raw, args.out)
    else:
        stage_docs(args.raw, args.out)


if __name__ == "__main__":
    main()
