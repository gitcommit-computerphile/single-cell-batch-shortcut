"""Cell-type labels, assigned to each batch SEPARATELY and BEFORE integration.

If labels were derived from the integrated embedding, any correction method
would be graded against labels it helped create (circular evaluation). Here
each batch is annotated on its own, so the labels are independent of every
correction method being compared.

Fine labels are collapsed to nine coarse types. Fine subtypes can disagree
between a shallow v1 batch and a deep v3 batch for reasons that have nothing
to do with integration, which would unfairly penalise every method.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from .config import seed_kw

log = logging.getLogger(__name__)

# Positive markers define a type; negative markers separate look-alikes
# (e.g. NK vs CD8 T both express NKG7/GNLY, but NK cells lack CD3E).
MARKERS = {
    "CD4 T": {"pos": ["CD3E", "CD4", "IL7R"], "neg": ["CD8A", "CD8B", "NKG7"]},
    "CD8 T": {"pos": ["CD3E", "CD8A", "CD8B"], "neg": ["CD4"]},
    "NK": {"pos": ["NKG7", "GNLY", "KLRD1"], "neg": ["CD3E"]},
    "B": {"pos": ["MS4A1", "CD79A", "CD79B"], "neg": []},
    "CD14 Mono": {"pos": ["CD14", "LYZ", "S100A8"], "neg": ["FCGR3A"]},
    "FCGR3A Mono": {"pos": ["FCGR3A", "MS4A7"], "neg": ["NKG7", "GNLY", "CD3E"]},
    "cDC": {"pos": ["FCER1A", "CST3", "CLEC10A"], "neg": ["CD14"]},
    "pDC": {"pos": ["LILRA4", "IL3RA", "CLEC4C"], "neg": []},
    "Platelet": {"pos": ["PPBP", "PF4"], "neg": []},
}
CELL_TYPES = list(MARKERS)            # display order everywhere
OTHER = "Other"
DOTPLOT_GENES = ["CD3E", "CD4", "IL7R", "CD8A", "NKG7", "GNLY", "MS4A1", "CD79A",
                 "LYZ", "CD14", "FCGR3A", "MS4A7", "FCER1A", "CST3", "LILRA4", "PPBP"]


def coarse_from_celltypist(label: str) -> str:
    """Map a CellTypist Immune_All_Low label to one of the nine coarse types.
    Anything not matched becomes 'Other' (logged in results/ for auditing)."""
    l = str(label).lower()
    if "megakaryocyte" in l or "platelet" in l:
        return "Platelet"
    if "pdc" in l or "plasmacytoid" in l:
        return "pDC"
    if re.search(r"(^|[^a-z])dcs?\d?([^a-z]|$)", l) or "dendritic" in l:
        return "cDC"
    if "non-classical mono" in l:
        return "FCGR3A Mono"
    if "mono" in l:
        return "CD14 Mono"
    if "helper" in l or "regulatory t" in l or "treg" in l:
        return "CD4 T"
    if "cytotoxic t" in l or "mait" in l or "gamma-delta" in l or "cd8" in l:
        return "CD8 T"
    if re.search(r"(^|[^a-z])nk([^a-z]|$)", l):
        return "NK"
    if "b cell" in l or "plasma" in l:
        return "B"
    return OTHER


def _leiden(adata: ad.AnnData, resolution: float, seed: int, key: str = "leiden") -> None:
    sc.tl.leiden(adata, resolution=resolution, key_added=key, flavor="igraph",
                 n_iterations=2, directed=False, **seed_kw(sc.tl.leiden, seed))


def marker_annotate(a: ad.AnnData, resolution: float, seed: int) -> tuple[pd.Series, pd.DataFrame]:
    """Over-cluster one batch, then give each cluster the type whose marker
    genes are most elevated in it (z-scored cluster means)."""
    tmp = a.copy()
    tmp.X = tmp.layers["lognorm"].copy()
    n_hvg = int(min(2000, tmp.n_vars - 1))
    sc.pp.highly_variable_genes(tmp, flavor="seurat_v3", n_top_genes=n_hvg, layer="counts")
    hv = tmp[:, tmp.var["highly_variable"]].copy()
    sc.pp.scale(hv, max_value=10)
    sc.pp.pca(hv, n_comps=min(30, hv.n_vars - 1, hv.n_obs - 1), svd_solver="arpack", **seed_kw(sc.pp.pca, seed))
    sc.pp.neighbors(hv, n_neighbors=15, **seed_kw(sc.pp.neighbors, seed))
    _leiden(hv, resolution, seed)
    clusters = hv.obs["leiden"]

    genes = sorted({g for m in MARKERS.values() for g in m["pos"] + m["neg"]} & set(tmp.var_names))
    expr = pd.DataFrame(tmp[:, genes].X.toarray() if hasattr(tmp.X, "toarray") else tmp[:, genes].X,
                        index=tmp.obs_names, columns=genes)
    means = expr.groupby(clusters.values, observed=True).mean()
    z = (means - means.mean()) / means.std(ddof=0).replace(0, np.nan)
    z = z.fillna(0.0)
    scores = pd.DataFrame(index=means.index)
    for t, m in MARKERS.items():
        pos = [g for g in m["pos"] if g in z]
        neg = [g for g in m["neg"] if g in z]
        s = z[pos].mean(axis=1) if pos else 0.0
        if neg:
            s = s - 0.5 * z[neg].mean(axis=1)
        scores[t] = s
    best = scores.idxmax(axis=1)
    best[scores.max(axis=1) <= 0] = OTHER
    labels = pd.Series(clusters.map(best).astype(str).values, index=tmp.obs_names)
    return labels, scores


def celltypist_annotate(a: ad.AnnData, model_name: str, majority_voting: bool) -> pd.DataFrame:
    """CellTypist on one batch. Expects log1p(counts / total * 1e4), which is
    exactly layers['lognorm']."""
    import celltypist
    from celltypist import models

    if not (Path(models.models_path) / model_name).exists():
        models.download_models(model=[model_name], force_update=False)
    model = models.Model.load(model=model_name)
    # A clean object with only log-normalised expression: CellTypist's
    # over-clustering otherwise reuses our 30-PC PCA and batch-aware HVG list
    # (it needs 50 PCs and its own per-batch neighbourhood graph).
    tmp = ad.AnnData(X=a.layers["lognorm"].copy(), obs=pd.DataFrame(index=a.obs_names),
                     var=pd.DataFrame(index=a.var_names))
    pred = celltypist.annotate(tmp, model=model, majority_voting=majority_voting)
    df = pred.predicted_labels.copy()
    fine = df["majority_voting"] if majority_voting else df["predicted_labels"]
    return pd.DataFrame({"fine": fine.astype(str), "coarse": fine.astype(str).map(coarse_from_celltypist)},
                        index=a.obs_names)


def annotate(adata: ad.AnnData, cfg: dict) -> tuple[ad.AnnData, dict, pd.DataFrame]:
    """Adds obs['cell_type'] (+ 'cell_type_fine', 'cell_type_markers').
    Returns the AnnData, a summary dict and the fine->coarse audit table."""
    a_cfg = cfg["annotation"]
    seed = cfg["seed"]
    method = a_cfg["method"]
    coarse = pd.Series(OTHER, index=adata.obs_names, dtype=object)
    fine = pd.Series("", index=adata.obs_names, dtype=object)
    by_marker = pd.Series(OTHER, index=adata.obs_names, dtype=object)
    run_markers = method == "markers" or a_cfg.get("cross_check_with_markers", False)

    for b in adata.obs["batch"].cat.categories:
        sub = adata[adata.obs["batch"] == b].copy()
        if run_markers:
            lab, _ = marker_annotate(sub, a_cfg["marker_leiden_resolution"], seed)
            by_marker[lab.index] = lab.values
        if method == "celltypist":
            res = celltypist_annotate(sub, a_cfg["celltypist_model"], a_cfg["majority_voting"])
            coarse[res.index] = res["coarse"].values
            fine[res.index] = res["fine"].values
        elif method == "markers":
            coarse[lab.index] = lab.values
            fine[lab.index] = lab.values
        else:
            raise ValueError(f"unknown annotation.method: {method}")

    cats = CELL_TYPES + [OTHER]
    adata.obs["cell_type"] = pd.Categorical(coarse.values, categories=cats)
    adata.obs["cell_type_fine"] = fine.values
    if run_markers:
        adata.obs["cell_type_markers"] = pd.Categorical(by_marker.values, categories=cats)

    audit = (adata.obs.groupby(["batch", "cell_type_fine", "cell_type"], observed=True)
             .size().rename("n_cells").reset_index())
    counts = pd.crosstab(adata.obs["cell_type"], adata.obs["batch"])
    summary = {
        "method": method,
        "counts": {t: {str(b): int(counts.loc[t, b]) for b in counts.columns} for t in counts.index},
        "n_other": int((adata.obs["cell_type"] == OTHER).sum()),
    }
    if method == "celltypist" and run_markers:
        agree = {}
        for b in adata.obs["batch"].cat.categories:
            m = (adata.obs["batch"] == b) & (adata.obs["cell_type"] != OTHER) & (adata.obs["cell_type_markers"] != OTHER)
            agree[str(b)] = float((adata.obs.loc[m, "cell_type"].astype(str) ==
                                   adata.obs.loc[m, "cell_type_markers"].astype(str)).mean())
        summary["agreement_celltypist_vs_markers"] = agree
    return adata, summary, audit
