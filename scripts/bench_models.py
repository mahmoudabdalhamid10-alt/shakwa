# -*- coding: utf-8 -*-
"""The candidate model families, each with a resumable fit.

Interface every model shares:
    m.fit_chunk(minutes) -> bool        # False while there is work left
    m.logits(X, age, sex) -> (n, 49)    # pre-softmax scores
    m.save(path) / Model.load(path)

They all see the same training matrix and the same evaluation subsets, so the
comparison is like for like.
"""
import json
import os
import time

import numpy as np
import scipy.sparse as sp

from bench_common import BENCH, N_CLASSES, load_train, log_softmax, softmax


def _add_extras(X, age, sex):
    """Append age/100 and sex as two dense columns, like the v1 model did."""
    extra = sp.csr_matrix(np.column_stack([age / 100.0, sex]).astype(np.float32))
    return sp.hstack([X, extra], format="csr")


# --------------------------------------------------------------------- LR
class LR:
    """Multinomial logistic regression. warm_start lets the fit resume."""

    name = "lr"

    def __init__(self, C=1.0, chunk=25, tol=1e-4, total=150):
        self.C, self.chunk, self.tol, self.total = C, chunk, tol, total
        self.clf = None
        self.iters = 0

    def fit_chunk(self, minutes):
        from sklearn.linear_model import LogisticRegression
        X, y, age, sex = load_train(self.train_tag)
        Xe = _add_extras(X, age, sex)
        p = Xe.shape[1]
        if self.clf is None:
            self.clf = LogisticRegression(C=self.C, max_iter=self.chunk, warm_start=True,
                                          solver="lbfgs", tol=self.tol, n_jobs=1)
        self.clf.max_iter = self.chunk
        t0 = time.time()
        self.clf.fit(Xe, y)
        self.iters += int(np.max(self.clf.n_iter_))
        took = time.time() - t0
        done = int(np.max(self.clf.n_iter_)) < self.chunk or took > minutes * 60
        if self.total and self.iters >= self.total:
            done = True
        print(f"  lr: {self.iters} lbfgs iterations, {took:.0f}s, done={done}", flush=True)
        return done

    def logits(self, X, age, sex):
        Xe = _add_extras(X, age, sex)
        return np.asarray(Xe @ self.clf.coef_.T) + self.clf.intercept_

    def save(self, path):
        np.savez(path + ".npz", coef=self.clf.coef_.astype(np.float32),
                 intercept=self.clf.intercept_.astype(np.float32), iters=self.iters)

    @classmethod
    def load(cls, path):
        from sklearn.linear_model import LogisticRegression
        d = np.load(path + ".npz")
        m = cls()
        clf = LogisticRegression(C=m.C, max_iter=m.chunk, warm_start=True,
                                 solver="lbfgs", tol=m.tol, n_jobs=1)
        clf.coef_ = d["coef"].astype(np.float64)
        clf.intercept_ = d["intercept"].astype(np.float64)
        clf.classes_ = np.arange(d["coef"].shape[0])
        clf.n_features_in_ = d["coef"].shape[1]
        m.clf = clf
        m.iters = int(d["iters"])
        return m


# ------------------------------------------------------- per-evidence bag
class PEB:
    """Per-evidence bagged log-odds model with learned reliability weights.

    For every evidence i and condition c we estimate the log-odds contribution
    log P(i | c) - log P(i) from the natural training distribution. Each
    evidence then votes for every condition with that fixed profile, weighted
    by one learned scalar w_i that says how far to trust it. Age buckets and
    sex are evidences too.

    score_c = b_c + sum_{i active} w_i * L[i, c]

    Same additive shape as a linear model, but the direction of each evidence's
    vote is estimated by counting instead of fitted, which is far more stable
    on rare findings.
    """

    name = "peb"

    def __init__(self, alpha=0.5, lr=0.08, batch=4096, wd=1e-4):
        self.alpha, self.lr, self.batch, self.wd = alpha, lr, batch, wd
        self.L = None      # (p_eff, 49) fixed log-odds profiles
        self.w = None      # (p_eff,) learned reliability
        self.b = None      # (49,) bias
        self.state = None  # adam
        self.epoch = 0
        self.epochs = 12

    # -- build the counting matrix once
    def build_profiles(self):
        from bench_common import load_split
        X, y, age, sex = load_split(0)
        Y = np.zeros((X.shape[0], N_CLASSES), np.float32)
        Y[np.arange(X.shape[0]), y] = 1.0
        n_c = Y.sum(0)                                   # (49,)
        n_i = np.asarray(X.sum(0)).ravel()               # (p,)
        n_ic = np.asarray(X.T @ Y)                       # (p, 49)
        # age buckets (0-9, 10-19, ... 60+) and sex as extra evidences
        buckets = np.clip(age // 10, 0, 6).astype(np.int64)
        rows, i = [], 0
        for b in range(7):
            m = (buckets == b).astype(np.float32)
            n_ic = np.vstack([n_ic, (m[:, None] * Y).sum(0)[None, :]])
            n_i = np.append(n_i, m.sum())
        for s in (0, 1):
            m = (sex == s).astype(np.float32)
            n_ic = np.vstack([n_ic, (m[:, None] * Y).sum(0)[None, :]])
            n_i = np.append(n_i, m.sum())
        N = float(X.shape[0])
        a = self.alpha
        log_pi_c = np.log((n_c + a) / (N + a * N_CLASSES))
        log_pi_i = np.log((n_i + a) / (N + a * N_CLASSES))
        L = np.log((n_ic + a) / (n_c[None, :] + a * N_CLASSES)) - log_pi_i[:, None]
        self.L = L.astype(np.float32)
        self.w = np.ones(L.shape[0], np.float32)
        self.b = log_pi_c.astype(np.float32)
        self.state = {"m": np.zeros_like(self.w), "v": np.zeros_like(self.w),
                      "bm": np.zeros_like(self.b), "bv": np.zeros_like(self.b), "t": 0}
        print(f"  peb: profiles {self.L.shape} from {int(N):,} training cases", flush=True)

    def _design(self, X, age, sex):
        """Findings plus the 9 extra evidence columns."""
        n = X.shape[0]
        buckets = np.clip(age // 10, 0, 6).astype(np.int64)
        cols = [X]
        for b in range(7):
            cols.append(sp.csr_matrix(((buckets == b).astype(np.float32)[:, None])))
        for s in (0, 1):
            cols.append(sp.csr_matrix(((sex == s).astype(np.float32)[:, None])))
        return sp.hstack(cols, format="csr")

    def fit_chunk(self, minutes):
        if self.L is None:
            self.build_profiles()
        if self.state is None:
            self.state = {"m": np.zeros_like(self.w), "v": np.zeros_like(self.w),
                          "bm": np.zeros_like(self.b), "bv": np.zeros_like(self.b), "t": 0}
        X, y, age, sex = load_train(self.train_tag)
        Xd = self._design(X, age, sex)
        p = Xd.shape[1]
        rng = np.random.default_rng(100 + self.epoch)
        order = rng.permutation(Xd.shape[0])
        t0 = time.time()
        lr, wd = self.lr, self.wd
        for e in range(self.epoch, self.epochs):
            for s in range(0, len(order), self.batch):
                if time.time() - t0 > minutes * 60:
                    self.epoch = e
                    print(f"  peb: epoch {e}/{self.epochs}, {time.time()-t0:.0f}s", flush=True)
                    return False
                idx = order[s:s + self.batch]
                xb = Xd[idx].toarray()
                M = self.L * self.w[:, None]
                z = xb @ M + self.b
                P = softmax(z)
                P[np.arange(len(idx)), y[idx]] -= 1.0
                P /= len(idx)
                dM = xb.T @ P                                  # (p, 49)
                dw = (dM * self.L).sum(1)
                db = P.sum(0)
                st = self.state
                st["t"] += 1
                for k, g, par in (("m", dw, "w"), ("bm", db, "b")):
                    st[k] = 0.9 * st[k] + 0.1 * g
                    st["v" if k == "m" else "bv"] = (
                        0.999 * st["v" if k == "m" else "bv"] + 0.001 * g * g)
                mh = st["m"] / (1 - 0.9 ** st["t"])
                vh = st["v"] / (1 - 0.999 ** st["t"])
                self.w -= lr * (mh / (np.sqrt(vh) + 1e-8) + wd * self.w)
                bmh = st["bm"] / (1 - 0.9 ** st["t"])
                bvh = st["bv"] / (1 - 0.999 ** st["t"])
                self.b -= lr * bmh / (np.sqrt(bvh) + 1e-8)
            self.epoch = e + 1
            print(f"  peb: epoch {self.epoch}/{self.epochs} done, {time.time()-t0:.0f}s", flush=True)
            if time.time() - t0 > minutes * 60:
                return self.epoch >= self.epochs
        return True

    def logits(self, X, age, sex):
        Xd = self._design(X, age, sex)
        M = self.L * self.w[:, None]
        return np.asarray(Xd @ M) + self.b

    def save(self, path):
        np.savez(path + ".npz", L=self.L, w=self.w, b=self.b, epoch=self.epoch,
                 epochs=self.epochs)

    @classmethod
    def load(cls, path):
        d = np.load(path + ".npz")
        m = cls()
        m.L, m.w, m.b = d["L"], d["w"], d["b"]
        m.epoch, m.epochs = int(d["epoch"]), int(d["epochs"])
        return m


# -------------------------------------------------------------------- MLP
class MLP:
    """Evidence embeddings -> mean pool -> 2-layer MLP, plus a linear skip.

    The skip (a full linear map from findings to conditions) means the network
    contains the logistic baseline as a special case, so it can only help.
    """

    name = "mlp"

    def __init__(self, d=32, h1=256, h2=128, lr=2e-3, batch=2048, wd=1e-5, epochs=10):
        self.d, self.h1, self.h2 = d, h1, h2
        self.lr, self.batch, self.wd, self.epochs = lr, batch, wd, epochs
        self.P = None
        self.epoch = 0

    def init(self, p):
        rng = np.random.default_rng(5)
        d, h1, h2 = self.d, self.h1, self.h2
        self.P = {
            "E": (rng.standard_normal((p, d)) * 0.05).astype(np.float32),
            "V": np.zeros((p, N_CLASSES), np.float32),
            "W1": (rng.standard_normal((d + 3, h1)) * np.sqrt(2.0 / (d + 3))).astype(np.float32),
            "b1": np.zeros(h1, np.float32),
            "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
            "b2": np.zeros(h2, np.float32),
            "W3": (rng.standard_normal((h2, N_CLASSES)) * np.sqrt(2.0 / h2)).astype(np.float32),
            "b3": np.zeros(N_CLASSES, np.float32),
        }
        self.M = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.Vm = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.t = 0

    def fit_chunk(self, minutes):
        X, y, age, sex = load_train(self.train_tag)
        if self.P is None:
            self.init(X.shape[1])
        rng = np.random.default_rng(200 + self.epoch)
        order = rng.permutation(X.shape[0])
        t0 = time.time()
        P, M, Vm = self.P, self.M, self.Vm
        lr0 = self.lr
        for e in range(self.epoch, self.epochs):
            tot = 0.0
            nb = 0
            for s in range(0, len(order), self.batch):
                if time.time() - t0 > minutes * 60:
                    self.epoch = e
                    print(f"  mlp: epoch {e}/{self.epochs}, {time.time()-t0:.0f}s", flush=True)
                    return False
                idx = order[s:s + self.batch]
                xb = X[idx].toarray()
                ab = (age[idx] / 100.0)[:, None]
                sb = sex[idx][:, None]
                cnt = np.log1p(xb.sum(1, keepdims=True))
                inv = 1.0 / np.sqrt(np.maximum(xb.sum(1, keepdims=True), 1.0))
                emb = xb @ P["E"]
                pooled = emb * inv
                z0 = np.concatenate([pooled, ab, sb, cnt], 1)
                h1 = z0 @ P["W1"] + P["b1"]
                h1 *= h1 > 0
                h2 = h1 @ P["W2"] + P["b2"]
                h2 *= h2 > 0
                logit = h2 @ P["W3"] + P["b3"] + xb @ P["V"]
                p = softmax(logit)
                loss = -np.log(np.clip(p[np.arange(len(idx)), y[idx]], 1e-12, None)).mean()
                tot += loss
                nb += 1
                g = p
                g[np.arange(len(idx)), y[idx]] -= 1.0
                g /= len(idx)
                dV = xb.T @ g
                dW3 = h2.T @ g
                db3 = g.sum(0)
                dh2 = g @ P["W3"].T
                dh2 *= h2 > 0
                dW2 = h1.T @ dh2
                db2 = dh2.sum(0)
                dh1 = dh2 @ P["W2"].T
                dh1 *= h1 > 0
                dW1 = z0.T @ dh1
                db1 = dh1.sum(0)
                dz0 = dh1 @ P["W1"].T
                demb = dz0[:, :self.d] * inv
                dE = xb.T @ demb
                grads = {"E": dE, "V": dV, "W1": dW1, "b1": db1, "W2": dW2,
                         "b2": db2, "W3": dW3, "b3": db3}
                self.t += 1
                # cosine-ish decay keeps the last epochs calm
                lr = lr0 * (0.5 * (1 + np.cos(np.pi * self.t / (self.epochs * 600))))
                for k, gk in grads.items():
                    if k in ("E", "V"):
                        gk = gk + self.wd * P[k]
                    M[k] = 0.9 * M[k] + 0.1 * gk
                    Vm[k] = 0.999 * Vm[k] + 0.001 * gk * gk
                    mh = M[k] / (1 - 0.9 ** self.t)
                    vh = Vm[k] / (1 - 0.999 ** self.t)
                    P[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            self.epoch = e + 1
            print(f"  mlp: epoch {self.epoch}/{self.epochs} loss={tot/max(nb,1):.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
            if time.time() - t0 > minutes * 60:
                return self.epoch >= self.epochs
        return True

    def logits(self, X, age, sex):
        out = np.empty((X.shape[0], N_CLASSES), np.float32)
        for s in range(0, X.shape[0], 8192):
            xb = X[s:s + 8192].toarray()
            ab = (age[s:s + 8192] / 100.0)[:, None]
            sb = sex[s:s + 8192][:, None]
            cnt = np.log1p(xb.sum(1, keepdims=True))
            inv = 1.0 / np.sqrt(np.maximum(xb.sum(1, keepdims=True), 1.0))
            z0 = np.concatenate([(xb @ self.P["E"]) * inv, ab, sb, cnt], 1)
            h1 = z0 @ self.P["W1"] + self.P["b1"]
            h1 *= h1 > 0
            h2 = h1 @ self.P["W2"] + self.P["b2"]
            h2 *= h2 > 0
            out[s:s + 8192] = h2 @ self.P["W3"] + self.P["b3"] + xb @ self.P["V"]
        return out

    def save(self, path):
        np.savez(path + ".npz", epoch=self.epoch, epochs=self.epochs,
                 **{f"P_{k}": v for k, v in self.P.items()},
                 **{f"M_{k}": v for k, v in self.M.items()},
                 **{f"V_{k}": v for k, v in self.Vm.items()}, t=self.t)

    @classmethod
    def load(cls, path):
        d = np.load(path + ".npz")
        m = cls()
        keys = [k[2:] for k in d.files if k.startswith("P_")]
        m.P = {k: d[f"P_{k}"] for k in keys}
        m.M = {k: d[f"M_{k}"] for k in keys}
        m.Vm = {k: d[f"V_{k}"] for k in keys}
        m.epoch, m.epochs, m.t = int(d["epoch"]), int(d["epochs"]), int(d["t"])
        return m


# ------------------------------------------------------------------ LGBM
class LGBM:
    """Gradient boosting, the standard strong tabular baseline."""

    name = "lgbm"

    def __init__(self, rounds=60, chunk=30, subsample=200000, seed=3):
        self.rounds, self.chunk, self.subsample, self.seed = rounds, chunk, subsample, seed
        self.booster = None
        self.done_rounds = 0

    def _params(self):
        return dict(objective="multiclass", num_class=N_CLASSES, learning_rate=0.2,
                    num_leaves=15, min_data_in_leaf=30, feature_fraction=0.15,
                    bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, max_bin=31,
                    num_threads=1, verbose=-1, force_row_wise=True, seed=self.seed)

    def fit_chunk(self, minutes):
        import lightgbm as lgb
        X, y, age, sex = load_train(self.train_tag)
        if X.shape[0] > self.subsample:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(X.shape[0], self.subsample, replace=False)
            X, y, age, sex = X[idx], y[idx], age[idx], sex[idx]
        Xe = _add_extras(X, age, sex)
        ds = lgb.Dataset(Xe, label=y, free_raw_data=True)
        t0 = time.time()
        left = self.rounds - self.done_rounds
        n = min(self.chunk, left)
        self.booster = lgb.train(self._params(), ds, num_boost_round=n,
                                 init_model=self.booster, keep_training_booster=True)
        self.done_rounds += n
        print(f"  lgbm: {self.done_rounds}/{self.rounds} rounds, {time.time()-t0:.0f}s",
              flush=True)
        return self.done_rounds >= self.rounds

    def logits(self, X, age, sex):
        Xe = _add_extras(X, age, sex)
        raw = self.booster.predict(Xe, raw_score=True)
        return np.asarray(raw).reshape(X.shape[0], N_CLASSES)

    def save(self, path):
        self.booster.save_model(path + ".txt")
        np.savez(path + ".meta.npz", done=self.done_rounds, rounds=self.rounds)

    @classmethod
    def load(cls, path):
        import lightgbm as lgb
        m = cls()
        m.booster = lgb.Booster(model_file=path + ".txt")
        d = np.load(path + ".meta.npz")
        m.done_rounds, m.rounds = int(d["done"]), int(d["rounds"])
        return m


MODELS = {"lr": LR, "peb": PEB, "mlp": MLP, "lgbm": LGBM}
