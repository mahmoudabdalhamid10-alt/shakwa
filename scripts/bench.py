# -*- coding: utf-8 -*-
"""Driver for the shakwa model bench.

  python scripts/bench.py prep --stage subsets|old|aug
  python scripts/bench.py fit <model> --train aug --minutes 1.5
  python scripts/bench.py predict <model>
  python scripts/bench.py report

`fit` exits 3 while the model still has work left, 0 when it is finished, so a
shell loop can keep handing it the remaining time.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import bench_common as bc
from bench_models import MODELS

STATE = os.path.join(bc.BENCH, "state")


def state_path(name):
    os.makedirs(STATE, exist_ok=True)
    return os.path.join(STATE, name)


def cmd_prep(a):
    if a.stage == "subsets":
        bc.prep_test()
    elif a.stage == "old":
        bc.prep_train_old()
    else:
        bc.prep_train_aug(base=a.base, replicas=a.replicas)


def cmd_fit(a):
    cls = MODELS[a.model.split("_")[0]]
    path = state_path(a.model)
    if os.path.exists(path + ".npz") or os.path.exists(path + ".txt"):
        m = cls.load(path)
    else:
        m = cls()
    m.train_tag = a.train
    if a.tol is not None:
        m.tol = a.tol
        if getattr(m, "clf", None) is not None:
            m.clf.tol = a.tol
    if a.total:
        m.total = a.total
    if a.chunk:
        m.chunk = a.chunk
        if getattr(m, "clf", None) is not None:
            m.clf.max_iter = a.chunk
    done = m.fit_chunk(a.minutes)
    m.save(path)
    print("DONE" if done else "MORE", flush=True)
    sys.exit(0 if done else 3)


def tune_temperature(logits, y, grid=np.arange(0.3, 4.01, 0.02)):
    best, best_ll = 1.0, np.inf
    for T in grid:
        p = bc.softmax(logits / T)
        ll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()
        if ll < best_ll:
            best, best_ll = float(T), ll
    return best


def _logits_chunked(m, X, age, sex, chunk=20000):
    outs = []
    for s in range(0, X.shape[0], chunk):
        outs.append(m.logits(X[s:s + chunk], age[s:s + chunk], sex[s:s + chunk]))
    return np.vstack(outs).astype(np.float32)


def cmd_predict(a):
    m = MODELS[a.model.split("_")[0]].load(state_path(a.model))
    out = {}
    T = None
    for tag in ("val", "test"):
        S = bc.load_subsets(tag)
        y = S["y"]
        probs = {}
        keys = ["full"] + [k for k in bc.KS]
        for k in keys:
            z = _logits_chunked(m, S[k], S["age"], S["sex"])
            probs[k] = z.astype(np.float32)
        if T is None:
            # one temperature for the whole operating range, fitted on validate
            pool_z = np.vstack([probs[k][:20000] for k in [1, 2, 3, 5, 8, "full"]])
            pool_y = np.concatenate([y[:20000]] * 6)
            T = tune_temperature(pool_z, pool_y)
            print(f"temperature = {T:.2f}", flush=True)
        for k in keys:
            probs[k] = bc.softmax(probs[k] / T)
            out[f"{tag}_{k}"] = probs[k].astype(np.float16)
        out[f"{tag}_y"] = y
    out["temperature"] = np.float32(T)
    np.savez(os.path.join(bc.BENCH, f"probs_{a.model}.npz"), **out)
    print(f"wrote probs_{a.model}.npz  T={T:.2f}", flush=True)


def summarize_model(name):
    d = np.load(os.path.join(bc.BENCH, f"probs_{name}.npz"))
    res = {"model": name, "temperature": float(d["temperature"]), "by_findings": {}}
    y = d["test_y"]
    for k in ["full"] + list(bc.KS):
        P = d[f"test_{k}"]
        s = bc.summarize(P, y)
        if k != "full":
            s.pop("log_loss", None)
            s.pop("ece", None)
        res["by_findings"][str(k)] = s
    res["full"] = res["by_findings"].pop("full")
    res["val"] = {str(k): bc.summarize(d[f"val_{k}"], d["val_y"])["top1"]
                  for k in ["full"] + list(bc.KS)}
    return res


def cmd_report(a):
    names = a.models.split(",")
    rows = {}
    for n in names:
        p = os.path.join(bc.BENCH, f"probs_{n}.npz")
        if not os.path.exists(p):
            continue
        rows[n] = summarize_model(n)
        json.dump(rows[n], open(os.path.join(bc.BENCH, f"summary_{n}.json"), "w"), indent=1)
    cols = ["1", "2", "3", "5", "8", "12", "20", "full"]
    print("\nmodel      " + "".join(f"{('k=' + c) if c != 'full' else 'full':>8}" for c in cols)
          + "     macroF1")
    for n, r in rows.items():
        line = f"{n:<11}"
        for c in cols:
            v = r["by_findings"][c]["top1"] if c in r["by_findings"] else r["full"]["top1"]
            line += f"{v*100:>7.1f}%"
        line += f"   {r['full']['top1']*100:>7.2f}"
        print(line)
    print("\ntop-3")
    for n, r in rows.items():
        line = f"{n:<11}"
        for c in cols:
            v = r["by_findings"][c]["top3"] if c in r["by_findings"] else r["full"]["top3"]
            line += f"{v*100:>7.1f}%"
        print(line)
    # ensemble of everything present
    if a.ensemble:
        acc = None
        for n in rows:
            d = np.load(os.path.join(bc.BENCH, f"probs_{n}.npz"))
            vals = [d[f"test_{k}"] for k in ["full"] + list(bc.KS)]
            acc = vals if acc is None else [a_ + b_ for a_, b_ in zip(acc, vals)]
        y = d["test_y"]
        out = {}
        for k, P in zip(["full"] + list(bc.KS), acc):
            P = P / len(rows)
            out[str(k)] = bc.summarize(P, y)["top1"]
        print("\nensemble  " + "".join(f"{out[c]*100:>7.1f}%" for c in cols))
        json.dump(out, open(os.path.join(bc.BENCH, "summary_ensemble.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--stage", default="subsets")
    p.add_argument("--base", type=int, default=400000)
    p.add_argument("--replicas", type=int, default=4)
    p = sub.add_parser("fit")
    p.add_argument("model")
    p.add_argument("--train", default="aug")
    p.add_argument("--minutes", type=float, default=1.5)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--tol", type=float, default=None)
    p.add_argument("--total", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("model")
    p = sub.add_parser("report")
    p.add_argument("--models", default="lr_old,lr,peb,mlp,lgbm")
    p.add_argument("--ensemble", action="store_true")
    a = ap.parse_args()
    {"prep": cmd_prep, "fit": cmd_fit, "predict": cmd_predict, "report": cmd_report}[a.cmd](a)
