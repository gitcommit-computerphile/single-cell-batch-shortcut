"""Probe classifiers: the "shortcut test".

A probe asks "can a simple classifier read X from this embedding?".
After good batch correction, batch should NOT be readable while cell type
still should be.

Design choices that matter for honest numbers:
* Batch probes are trained on class-BALANCED subsamples, so chance is exactly
  50% (the raw batches are ~1:4, where always guessing the big batch already
  scores ~80%).
* The within-cell-type probe predicts batch using only cells of one type at a
  time. This removes the composition shortcut: the two donors have different
  mixes of cell types, so batch can be partly guessed from *which type* a cell
  is, even after perfect correction.
* Two probe strengths: logistic regression (linear) and k-nearest neighbours
  (non-linear). Batch that is invisible to a linear probe but visible to kNN
  has been hidden, not removed.
* All embeddings are evaluated on the SAME subsamples and CV folds, so
  differences between methods are paired comparisons.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROBES = ["logreg", "knn"]


def make_probe(kind: str, k: int = 15):
    if kind == "logreg":
        # Scaling only helps the optimiser; it does not change what is linearly readable.
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    if kind == "knn":
        # NO scaling for kNN: the embedding's own geometry is what neighbour graphs,
        # clustering and UMAP use. Standardising would blow low-variance (noise)
        # dimensions up to the same weight as the main axes and hide real structure.
        return KNeighborsClassifier(n_neighbors=k)
    raise ValueError(kind)


def balanced_subsample(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices with every class downsampled to the size of the smallest class."""
    classes, counts = np.unique(y, return_counts=True)
    n = counts.min()
    idx = [rng.choice(np.flatnonzero(y == c), size=n, replace=False) for c in classes]
    return np.sort(np.concatenate(idx))


def cv_scores(X, y, kind, folds, seed, k=15) -> dict[str, list[float]]:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    out = {"balanced_accuracy": [], "macro_f1": []}
    for tr, te in skf.split(X, y):
        pred = make_probe(kind, k).fit(X[tr], y[tr]).predict(X[te])
        out["balanced_accuracy"].append(balanced_accuracy_score(y[te], pred))
        out["macro_f1"].append(f1_score(y[te], pred, average="macro"))
    return out


class ProbeDesign:
    """Fixes subsamples and eligible cell types once, so every embedding is
    probed on identical cells and folds."""

    def __init__(self, batch: np.ndarray, cell_type: np.ndarray, cfg: dict):
        ev = cfg["evaluation"]
        self.seed = cfg["seed"]
        self.folds = ev["cv_folds"]
        self.k = ev["knn_k"]
        self.min_cells = ev["min_cells_per_type_per_batch"]
        self.batch = np.asarray(batch).astype(str)
        self.ct = np.asarray(cell_type).astype(str)
        rng = np.random.default_rng(self.seed)
        self.batches = sorted(np.unique(self.batch))

        self.global_idx = balanced_subsample(self.batch, rng)

        tab = pd.crosstab(self.ct, self.batch)
        self.shared_types = [t for t in tab.index if (tab.loc[t] >= self.min_cells).all()]
        self.type_idx = {}
        for t in self.shared_types:
            m = np.flatnonzero(self.ct == t)
            self.type_idx[t] = m[balanced_subsample(self.batch[m], rng)]

        ct_counts = pd.Series(self.ct).value_counts()
        keep_types = ct_counts[ct_counts >= self.folds].index
        self.ct_idx = np.flatnonzero(np.isin(self.ct, keep_types))

        # Negative control: split the largest batch at random into two halves.
        # These "pseudo-batches" share chemistry, donor and day, so a calibrated
        # probe must score ~50% on them.
        big = max(self.batches, key=lambda b: (self.batch == b).sum())
        mb = np.flatnonzero(self.batch == big)
        pseudo = np.where(rng.random(len(mb)) < 0.5, "pseudoA", "pseudoB")
        self.nc_idx = mb
        self.nc_batch = pseudo
        self.nc_global = balanced_subsample(pseudo, rng)
        tabn = pd.crosstab(self.ct[mb], pseudo)
        self.nc_types = {}
        for t in tabn.index:
            if (tabn.loc[t] >= self.min_cells).all():
                m = np.flatnonzero(self.ct[mb] == t)
                self.nc_types[t] = m[balanced_subsample(pseudo[m], rng)]

    # ------------------------------------------------------------------ #
    def _within_type(self, X, batch, type_idx: dict, kind) -> tuple[list[float], dict]:
        """Per-fold weighted mean (by cells) of the per-type balanced accuracy."""
        per_type, weights = {}, {}
        for t, idx in type_idx.items():
            per_type[t] = cv_scores(X[idx], batch[idx], kind, self.folds, self.seed, self.k)["balanced_accuracy"]
            weights[t] = len(idx)
        if not per_type:
            return [], {}
        w = np.array([weights[t] for t in per_type], dtype=float)
        mat = np.array([per_type[t] for t in per_type])          # types x folds
        pooled = list((mat * w[:, None]).sum(0) / w.sum())
        return pooled, {t: float(np.mean(v)) for t, v in per_type.items()}

    def run(self, X: np.ndarray) -> tuple[dict[str, list[float]], dict]:
        """Returns ({metric: fold values}, per-type details) for one embedding."""
        X = np.asarray(X, dtype=np.float64)
        vals, detail = {}, {}
        for kind in PROBES:
            g = self.global_idx
            vals[f"batch_global_{kind}"] = cv_scores(X[g], self.batch[g], kind, self.folds, self.seed, self.k)["balanced_accuracy"]
            pooled, per_t = self._within_type(X, self.batch, self.type_idx, kind)
            vals[f"batch_within_type_{kind}"] = pooled
            detail[f"batch_within_type_{kind}"] = per_t

            Xn = X[self.nc_idx]
            g = self.nc_global
            vals[f"negctrl_batch_global_{kind}"] = cv_scores(Xn[g], self.nc_batch[g], kind, self.folds, self.seed, self.k)["balanced_accuracy"]
            pooled, _ = self._within_type(Xn, self.nc_batch, self.nc_types, kind)
            vals[f"negctrl_batch_within_type_{kind}"] = pooled

        c = self.ct_idx
        s = cv_scores(X[c], self.ct[c], "logreg", self.folds, self.seed, self.k)
        vals["celltype_macro_f1"] = s["macro_f1"]
        vals["celltype_balanced_accuracy"] = s["balanced_accuracy"]

        # Cross-batch generalisation: train on one batch, test on the other.
        # Scaler and classifier see ONLY the training batch.
        shared = np.isin(self.ct, self.shared_types)
        cross, recalls = [], {}
        for a in self.batches:
            for b in self.batches:
                if a == b:
                    continue
                tr = np.flatnonzero((self.batch == a) & shared)
                te = np.flatnonzero((self.batch == b) & shared)
                pred = make_probe("logreg").fit(X[tr], self.ct[tr]).predict(X[te])
                f1 = f1_score(self.ct[te], pred, labels=self.shared_types, average="macro")
                vals[f"cross_batch_macro_f1__{a}_to_{b}"] = [f1]
                cross.append(f1)
                rec = recall_score(self.ct[te], pred, labels=self.shared_types, average=None, zero_division=0)
                recalls[f"{a}_to_{b}"] = dict(zip(self.shared_types, map(float, rec)))
        vals["cross_batch_macro_f1"] = cross
        detail["cross_batch_recall"] = recalls
        return vals, detail
