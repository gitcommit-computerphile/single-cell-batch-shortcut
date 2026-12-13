"""Evaluation: scib-metrics benchmark, probe tests, over-correction checks.

Evaluation uses only cells with a coarse label (cells CellTypist mapped to
'Other' are excluded and counted in metrics.json).

Uncertainty: each correction method is run with several seeds. Probe numbers
are reported as mean +/- SD over all (seed x CV fold) values; scib metrics as
mean +/- SD over seeds. Uncorrected PCA is deterministic, so its SD reflects
CV folds only.
"""
from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .annotate import CELL_TYPES, OTHER
from .probes import ProbeDesign

log = logging.getLogger(__name__)


def labeled_subset(adata: ad.AnnData) -> ad.AnnData:
    sub = adata[adata.obs["cell_type"] != OTHER].copy()
    sub.obs["cell_type"] = sub.obs["cell_type"].cat.remove_unused_categories()
    return sub


def _mean_sd(values) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else None, "n": int(v.size)}


def run_scib(adata: ad.AnnData, keys: list[str], cfg: dict) -> pd.DataFrame:
    """scib-metrics Benchmarker; rows = embedding keys, columns = raw metrics
    plus the 'Batch correction', 'Bio conservation' and 'Total' aggregates."""
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

    bio = BioConservation(isolated_labels=True, nmi_ari_cluster_labels_leiden=True,
                          nmi_ari_cluster_labels_kmeans=False, silhouette_label=True, clisi_knn=True)
    batch = BatchCorrection()
    bm = Benchmarker(adata, batch_key="batch", label_key="cell_type", embedding_obsm_keys=keys,
                     pre_integrated_embedding_obsm_key="X_pca", bio_conservation_metrics=bio,
                     batch_correction_metrics=batch, n_jobs=cfg["evaluation"]["scib_n_jobs"])
    bm.benchmark()
    df = bm.get_results(min_max_scale=False)
    df = df.drop(index="Metric Type", errors="ignore")
    return df.apply(pd.to_numeric, errors="coerce")


def knn_purity(X: np.ndarray, labels: np.ndarray, k: int) -> dict[str, float]:
    """For each type: mean fraction of a cell's k nearest neighbours that share
    its label. Over-correction (merging distinct types) lowers this, most
    visibly for rare types."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    idx = nn.kneighbors(X, return_distance=False)[:, 1:]
    same = (labels[idx] == labels[:, None]).mean(1)
    return {t: float(same[labels == t].mean()) for t in np.unique(labels)}


def evaluate(adata: ad.AnnData, cfg: dict) -> tuple[dict, dict[str, pd.DataFrame]]:
    sub = labeled_subset(adata)
    registry = {m: list(v) for m, v in adata.uns["embeddings"].items()}
    all_keys = [k for keys in registry.values() for k in keys]
    k = cfg["evaluation"]["knn_k"]

    design = ProbeDesign(sub.obs["batch"].values, sub.obs["cell_type"].values, cfg)
    labels = sub.obs["cell_type"].astype(str).to_numpy()

    per_key_vals, per_key_detail, per_key_purity = {}, {}, {}
    for key in all_keys:
        log.info("probing %s", key)
        vals, detail = design.run(sub.obsm[key])
        per_key_vals[key] = vals
        per_key_detail[key] = detail
        per_key_purity[key] = knn_purity(np.asarray(sub.obsm[key]), labels, k)

    log.info("running scib-metrics on %d embeddings", len(all_keys))
    scib = run_scib(sub, all_keys, cfg)

    # ---- aggregate per method ------------------------------------------- #
    probes, negctrl, scib_agg, per_type = {}, {}, {}, {}
    for method, keys in registry.items():
        metric_names = per_key_vals[keys[0]].keys()
        pooled = {m: sum((per_key_vals[key][m] for key in keys), []) for m in metric_names}
        probes[method] = {m: _mean_sd(v) for m, v in pooled.items() if not m.startswith("negctrl_")}
        negctrl[method] = {m.replace("negctrl_", ""): _mean_sd(v) for m, v in pooled.items() if m.startswith("negctrl_")}
        scib_agg[method] = {c: _mean_sd(scib.loc[keys, c].tolist()) for c in scib.columns}

        pt = {}
        for kind in ("logreg", "knn"):
            name = f"batch_within_type_{kind}"
            types = per_key_detail[keys[0]][name].keys()
            pt[name] = {t: float(np.mean([per_key_detail[key][name][t] for key in keys])) for t in types}
        dirs = per_key_detail[keys[0]]["cross_batch_recall"].keys()
        pt["cross_batch_recall"] = {
            d: {t: float(np.mean([per_key_detail[key]["cross_batch_recall"][d][t] for key in keys]))
                for t in per_key_detail[keys[0]]["cross_batch_recall"][d]} for d in dirs}
        pt["knn_purity"] = {t: float(np.mean([per_key_purity[key][t] for key in keys]))
                            for t in per_key_purity[keys[0]]}
        per_type[method] = pt

    counts = pd.crosstab(sub.obs["cell_type"], sub.obs["batch"])
    results = {
        "n_cells_evaluated": int(sub.n_obs),
        "n_cells_excluded_other": int(adata.n_obs - sub.n_obs),
        "embedding_keys": registry,
        "shared_types_for_batch_probes": design.shared_types,
        "negative_control_batch": str(max(design.batches, key=lambda b: (design.batch == b).sum())),
        "chance_batch_probe": 0.5,
        "probes": probes,
        "negative_control": negctrl,
        "scib": scib_agg,
        "per_type": per_type,
        "cell_counts_evaluated": {t: {str(b): int(counts.loc[t, b]) for b in counts.columns}
                                  for t in counts.index},
        "rare_types": [t for t in cfg["evaluation"]["rare_types"] if t in counts.index],
    }

    rows = []
    for key, vals in per_key_vals.items():
        method = next(m for m, ks in registry.items() if key in ks)
        for m, v in vals.items():
            for i, x in enumerate(v):
                rows.append({"method": method, "embedding": key, "metric": m, "fold": i, "value": x})
    tables = {"probe_folds": pd.DataFrame(rows), "scib_per_embedding": scib}
    return results, tables


__all__ = ["evaluate", "labeled_subset", "knn_purity", "CELL_TYPES"]
