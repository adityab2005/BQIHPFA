#!/usr/bin/env python
"""
main.py – Binary QI-HPFA with PFA v2
------------------------------------
Improvements implemented
✓ leader perturbation
✓ adaptive γ (trust-region) & clip range
✓ hybrid binarisation (stochastic ↔ deterministic switch)
✓ multi-class fitness (macro-F1 or accuracy)
✓ bounded LRU cache for fitness values
✓ warm-start particles with filter scores (χ²) ★ FIXED ★
✓ iteration logging → CSV
✓ CLI configuration for all hyper-parameters
"""

import argparse
import hashlib
import os
import sys
import warnings
import collections
import time
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import chi2

warnings.filterwarnings("ignore", category=FutureWarning)


# ------------------------------------------------------------------
# 1. Helpers
# ------------------------------------------------------------------
def sigmoid(z):                              # numerically safe
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def analyse_dataset(df):
    tgt = df.columns[-1]
    cls_cnt = df[tgt].value_counts()
    print("=== Dataset ===")
    print(f"rows={len(df)}, features={df.shape[1]-1}, classes={list(cls_cnt.index)}")
    for k, v in cls_cnt.items():
        print(f"  {k}: {v} ({v/len(df):.1%})")
    print()


# ------------------------------------------------------------------
# 2. Bounded-LRU cache for fitness
# ------------------------------------------------------------------
class MaskCacheLRU(collections.OrderedDict):
    """Bounded LRU cache keyed by md5(mask.tobytes())."""

    def __init__(self, maxsize: int = 50_000):
        super().__init__()
        self.maxsize = maxsize

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)          # mark recent
        return value

    def __setitem__(self, key, value):
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        if len(self) > self.maxsize:
            self.popitem(last=False)   # evict oldest


# ------------------------------------------------------------------
# 3. Binary QI-HPFA class
# ------------------------------------------------------------------
class BinaryQIHPFA:
    def __init__(
        self,
        n_particles=60,
        max_iter=150,
        patience=25,
        gamma_start=0.8,
        gamma_end=0.3,
        clip_start=8.0,
        clip_end=4.0,
        alpha=0.99,
        beta=0.01,
        hybrid_every=5,
        top_percent=0.2,
        perturb_sigma=0.05,
        clf=None,
        cache_size=50_000,
        n_jobs=-1,
        random_state=1,
        metric="accuracy",
    ):
        self.N, self.T = n_particles, max_iter
        self.patience = patience
        self.gamma_start, self.gamma_end = gamma_start, gamma_end
        self.clip_start, self.clip_end = clip_start, clip_end
        self.alpha, self.beta = alpha, beta
        self.hybrid_every = hybrid_every
        self.top_percent = top_percent
        self.perturb_sigma = perturb_sigma
        self.clf = clf or LogisticRegression(max_iter=250, solver="liblinear")
        self.n_jobs = n_jobs
        self.rng = np.random.default_rng(random_state)
        self.cache = MaskCacheLRU(cache_size)
        self.log = []                      # iteration log
        self.metric = metric.lower()
        if self.metric not in {"accuracy", "f1_macro"}:
            raise ValueError("metric must be 'accuracy' or 'f1_macro'")

    # ---------- internal utilities ----------
    def _mask_key(self, m):           # for cache
        return hashlib.md5(m.tobytes()).hexdigest()

    def _binarise(self, P, deterministic=False):
        """stochastic or deterministic mask from logits."""
        if deterministic:
            # compute threshold on probabilities so that approximately top_percent selected
            probs = sigmoid(P)
            thr = np.percentile(probs, (1 - self.top_percent) * 100)
            return (probs >= thr).astype(int)
        rnd = self.rng.random(P.shape)
        return (sigmoid(P) > rnd).astype(int)

    def _fitness(self, masks, X, y):
        """vector fitness with LRU cache, supports multi-class and two scoring modes."""
        masks = np.atleast_2d(masks)
        N, D = masks.shape
        out = np.empty(N)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)

        scoring = "accuracy" if self.metric == "accuracy" else "f1_macro"

        for i, m in enumerate(masks):
            key = self._mask_key(m)
            if key in self.cache:
                out[i] = self.cache[key]
                continue

            if m.sum() == 0:
                # worst possible fitness: choose 1.0
                fit = 1.0
            else:
                # cross_val_score handles multi-class 'f1_macro' or 'accuracy'
                try:
                    scores = cross_val_score(
                        self.clf, X[:, m == 1], y,
                        cv=cv, scoring=scoring, n_jobs=self.n_jobs
                    )
                    score_mean = scores.mean()
                except Exception:
                    # fallback: if model fails (e.g., singularities), give bad score
                    score_mean = 0.0

                # fitness is lower-better: combine error and sparsity
                fit = self.alpha * (1 - score_mean) + self.beta * (m.sum() / D)

            self.cache[key] = fit
            out[i] = fit
        return out if len(out) > 1 else out[0]

    # ---------- PFA helper ----------
    def _pfa_update(self, P, leader_idx):
        P_new = P.copy()
        for i in range(self.N):
            if i == leader_idx:
                continue
            beta_vec = self.rng.random(P.shape[1])
            P_new[i] = beta_vec * P_new[leader_idx] + (1 - beta_vec) * P_new[i]
        return P_new

    # ---------- main ----------
    def fit(self, X, y, warm_start_masks=None):
        D = X.shape[1]
        P = self.rng.uniform(-4, 4, size=(self.N, D))

        # warm-start some particles
        if warm_start_masks is not None:
            k = min(len(warm_start_masks), self.N)
            for i in range(k):
                mask = warm_start_masks[i]
                # convert mask to logits (avoid ±inf): logit(p)=log(p/(1-p))
                # push mask bits towards 0.9 / 0.1 to avoid infinities
                prob = 0.9 * mask + 0.1 * (1 - mask)
                # guard against exact 0/1
                prob = np.clip(prob, 1e-6, 1 - 1e-6)
                P[i] = np.log(prob / (1 - prob))

        # initial fitness
        fitness = self._fitness(self._binarise(P), X, y)
        best_global = fitness.min()
        patience_left = self.patience
        best_idx = int(fitness.argmin())

        for t in range(self.T):
            # adaptive γ & clip
            frac = t / max(1, self.T - 1)
            gamma = self.gamma_start + frac * (self.gamma_end - self.gamma_start)
            clip_val = self.clip_start + frac * (self.clip_end - self.clip_start)

            # PFA with best particle as leader
            P = self._pfa_update(P, best_idx)

            # optional leader perturbation (if stagnating)
            if patience_left < (self.patience // 2):
                P[best_idx] += self.rng.normal(0, self.perturb_sigma, size=D)

            # SSA-like exploration (simple leader-follower chain)
            half = max(1, self.N // 2)
            explore, exploit = np.arange(half), np.arange(half, self.N)
            c1 = 2 * np.exp(-(4 * t / max(1, self.T)) ** 2)
            for i in explore:
                if i == 0:
                    P[i] += c1 * (P[best_idx] - P[i])
                else:
                    P[i] = 0.5 * (P[i] + P[i - 1])

            # snapshot
            P_snap, fit_snap = P.copy(), fitness.copy()

            # QI exploitation
            for i in exploit:
                # pick j, k distinct from i and leader
                pool = [idx for idx in range(self.N) if idx not in {i, best_idx}]
                if len(pool) < 2:
                    continue
                j, k = self.rng.choice(pool, 2, replace=False)
                x1, x2, x3 = P_snap[best_idx], P_snap[j], P_snap[k]
                f1, f2, f3 = fit_snap[best_idx], fit_snap[j], fit_snap[k]
                # prevent degenerate denom
                denom = (f1 - f2) * (f1 - f3) * (f2 - f3)
                if abs(denom) < 1e-12:
                    denom = np.sign(denom) * 1e-12 if denom != 0 else 1e-12
                p_qi = ((f2 * f3 * (f2 - f3)) * x1 +
                        (f1 * f3 * (f3 - f1)) * x2 +
                        (f1 * f2 * (f1 - f2)) * x3) / denom
                p_qi = np.clip(p_qi, -clip_val, clip_val)
                p_qi = P[i] + gamma * (p_qi - P[i])

                m_qi = self._binarise(p_qi)
                f_qi = self._fitness(m_qi, X, y)
                if f_qi < fitness[i]:
                    P[i], fitness[i] = p_qi, f_qi

            # hybrid deterministic binarisation every few generations
            deterministic = (t % self.hybrid_every == 0)
            if len(explore) > 0:
                m_exp = self._binarise(P[explore], deterministic=deterministic)
                f_exp = self._fitness(m_exp, X, y)
                # f_exp might be array; align
                f_exp = np.atleast_1d(f_exp)
                improved_mask = f_exp < fitness[explore]
                # update only those improved
                for idx_local, improved in enumerate(improved_mask):
                    if improved:
                        global_idx = explore[idx_local]
                        fitness[global_idx] = f_exp[idx_local]

            # update bests & patience
            best_idx = int(fitness.argmin())
            if fitness[best_idx] < best_global - 1e-9:
                best_global = float(fitness[best_idx])
                patience_left = self.patience
            else:
                patience_left -= 1
                if patience_left == 0:
                    print(f"Early stop at iter {t+1}")
                    break

            # log iteration
            best_mask_count = int(self._binarise(P[best_idx]).sum())
            self.log.append({
                "iter": t + 1,
                "best_fitness": float(best_global),
                "subset": best_mask_count
            })
            if (t + 1) % 10 == 0 or (t + 1) == self.T:
                print(f"iter {t+1:3d}  best_fit {best_global:.6f}  subset {best_mask_count}")

        # final best mask
        self.best_mask = self._binarise(P[best_idx])
        if self.best_mask.sum() == 0:
            # force a single random feature
            self.best_mask[self.rng.integers(0, D)] = 1
        self.selected_idx = np.where(self.best_mask == 1)[0]

    # save log
    def save_log(self, path="run_log.csv"):
        if len(self.log) == 0:
            print("No log entries to save.")
            return
        pd.DataFrame(self.log).to_csv(path, index=False)
        print(f"Saved log to {path}")


# ------------------------------------------------------------------
# 4. CLI / main
# ------------------------------------------------------------------
def get_cli():
    p = argparse.ArgumentParser(description="Binary QI-HPFA for feature selection")
    p.add_argument("--csv", default="dataset.csv", help="dataset path (CSV, last column = label)")
    p.add_argument("--particles", type=int, default=60)
    p.add_argument("--iter", type=int, default=150)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--gamma-start", type=float, default=0.8)
    p.add_argument("--gamma-end", type=float, default=0.3)
    p.add_argument("--clip-start", type=float, default=8.0)
    p.add_argument("--clip-end", type=float, default=4.0)
    p.add_argument("--alpha", type=float, default=0.99)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--hybrid-every", type=int, default=5, help="deterministic binarisation every N iters")
    p.add_argument("--top-percent", type=float, default=0.2, help="percent to use for deterministic thresholding")
    p.add_argument("--perturb-sigma", type=float, default=0.05)
    p.add_argument("--cache-size", type=int, default=50000)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--random-state", type=int, default=1)
    p.add_argument("--metric", choices=["accuracy", "f1_macro"], default="accuracy", help="fitness metric")
    p.add_argument("--top-k-warm", type=int, default=8, help="top-k features in chi2 warm-start")
    p.add_argument("--log", default="run_log.csv")
    return p.parse_args()


def warm_start_masks(X, y, top_k=10):
    """Return list of binary masks from univariate χ² scores.
    ★ FIXED: Scale features to [0,1] for chi2 compatibility ★
    """
    # Scale to [0,1] range for chi2 (requires non-negative features)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    k = min(top_k, X_scaled.shape[1])
    scores, _ = chi2(X_scaled, y)
    top = np.argsort(scores)[::-1][:k]
    mask = np.zeros(X_scaled.shape[1], int)
    mask[top] = 1
    return [mask]


def main():
    args = get_cli()
    if not os.path.exists(args.csv):
        sys.exit("CSV file not found!")

    df = pd.read_csv(args.csv, header=None)
    analyse_dataset(df)

    X = df.iloc[:, :-1].astype(float).values
    y_raw = df.iloc[:, -1].values
    y = LabelEncoder().fit_transform(y_raw)
    X = StandardScaler().fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=args.random_state
    )

    optimiser = BinaryQIHPFA(
        n_particles=args.particles,
        max_iter=args.iter,
        patience=args.patience,
        gamma_start=args.gamma_start,
        gamma_end=args.gamma_end,
        clip_start=args.clip_start,
        clip_end=args.clip_end,
        alpha=args.alpha,
        beta=args.beta,
        hybrid_every=args.hybrid_every,
        top_percent=args.top_percent,
        perturb_sigma=args.perturb_sigma,
        cache_size=args.cache_size,
        n_jobs=args.n_jobs,
        random_state=args.random_state,
        metric=args.metric,
    )

    print("→ warm-starting …")
    masks0 = warm_start_masks(X_tr, y_tr, top_k=args.top_k_warm)
    optimiser.fit(X_tr, y_tr, warm_start_masks=masks0)
    optimiser.save_log(args.log)

    sel = optimiser.selected_idx
    print(f"\nSelected {len(sel)} / {X.shape[1]} features:", sel.tolist())

    clf_final = LogisticRegression(max_iter=300, solver="liblinear")
    if len(sel) == 0:
        print("No features selected; exiting.")
        return

    clf_final.fit(X_tr[:, sel], y_tr)
    y_pred = clf_final.predict(X_te[:, sel])

    print("\n=== Final Evaluation ===")
    print("accuracy:", accuracy_score(y_te, y_pred))
    print(classification_report(y_te, y_pred, target_names=[str(c) for c in np.unique(y_raw)]))
    print(confusion_matrix(y_te, y_pred))


if __name__ == "__main__":
    main()
