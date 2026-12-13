"""Quality control with per-batch thresholds.

v1 and v3 chemistries differ several-fold in UMIs and genes per cell, so one
global cutoff would over-filter one batch and under-filter the other. Each
batch therefore gets its own bounds from the median absolute deviation (MAD),
on top of the brief's hard floors (>= 200 genes per cell, >= 3 cells per gene).
"""
from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

log = logging.getLogger(__name__)


def add_qc_metrics(adata: ad.AnnData) -> None:
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=True, inplace=True)


def mad_bounds(x: np.ndarray, n_mads: float) -> tuple[float, float]:
    """median +/- n * MAD, with MAD scaled to match the SD of a normal (x1.4826)."""
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return med - n_mads * mad, med + n_mads * mad


def run_qc(adata: ad.AnnData, cfg: dict) -> tuple[ad.AnnData, pd.DataFrame, pd.DataFrame]:
    """Returns (filtered AnnData, per-batch threshold table, per-cell QC table
    before filtering — used for the QC figure)."""
    q = cfg["qc"]
    add_qc_metrics(adata)
    obs = adata.obs
    keep = np.zeros(adata.n_obs, dtype=bool)
    rows = []
    for b in obs["batch"].cat.categories:
        m = (obs["batch"] == b).to_numpy()
        lo_c, hi_c = mad_bounds(obs.loc[m, "log1p_total_counts"], q["n_mads_counts"])
        lo_g, hi_g = mad_bounds(obs.loc[m, "log1p_n_genes_by_counts"], q["n_mads_genes"])
        _, hi_mt = mad_bounds(obs.loc[m, "pct_counts_mt"], q["n_mads_mito"])
        thr = {
            "batch": b,
            "min_counts": float(np.expm1(lo_c)),
            "max_counts": float(np.expm1(hi_c)),
            "min_genes": float(max(np.expm1(lo_g), q["min_genes"])),
            "max_genes": float(np.expm1(hi_g)),
            "max_pct_mt": float(np.clip(hi_mt, q["mito_floor_pct"], q["mito_cap_pct"])),
        }
        ok = (
            m
            & (obs["total_counts"] >= thr["min_counts"]).to_numpy()
            & (obs["total_counts"] <= thr["max_counts"]).to_numpy()
            & (obs["n_genes_by_counts"] >= thr["min_genes"]).to_numpy()
            & (obs["n_genes_by_counts"] <= thr["max_genes"]).to_numpy()
            & (obs["pct_counts_mt"] <= thr["max_pct_mt"]).to_numpy()
        )
        thr["cells_before"] = int(m.sum())
        thr["cells_after"] = int(ok.sum())
        thr["median_counts_kept"] = float(np.median(obs.loc[ok, "total_counts"]))
        thr["median_genes_kept"] = float(np.median(obs.loc[ok, "n_genes_by_counts"]))
        keep |= ok
        rows.append(thr)
        log.info("QC %s: kept %d / %d cells", b, ok.sum(), m.sum())

    cell_table = obs[["batch", "total_counts", "n_genes_by_counts", "pct_counts_mt"]].copy()
    cell_table["kept"] = keep

    adata = adata[keep].copy()
    if q.get("doublets"):
        sc.pp.scrublet(adata, batch_key="batch")
        n_dbl = int(adata.obs["predicted_doublet"].sum())
        log.info("Scrublet flagged %d doublets", n_dbl)
        adata = adata[~adata.obs["predicted_doublet"].astype(bool)].copy()
        for r in rows:
            r["cells_after"] = int((adata.obs["batch"] == r["batch"]).sum())
    sc.pp.filter_genes(adata, min_cells=q["min_cells"])
    return adata, pd.DataFrame(rows), cell_table
