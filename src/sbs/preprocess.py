"""Normalisation, batch-aware highly variable genes, scaling and PCA."""
from __future__ import annotations

import anndata as ad
import numpy as np
import scanpy as sc

from .config import seed_kw


def preprocess(adata: ad.AnnData, cfg: dict) -> ad.AnnData:
    p = cfg["preprocess"]
    seed = cfg["seed"]
    # Raw counts are kept untouched: scVI and seurat_v3 HVG selection need them.
    adata.layers["counts"] = adata.X.copy()

    # seurat_v3 works on counts. With batch_key, genes are ranked within each
    # batch and then combined, so one batch cannot dominate the gene list.
    sc.pp.highly_variable_genes(
        adata, flavor="seurat_v3", n_top_genes=p["n_hvg"], batch_key="batch", layer="counts"
    )

    sc.pp.normalize_total(adata, target_sum=p["target_sum"])
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = adata.X.copy()

    hv = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(hv, max_value=10)
    sc.pp.pca(hv, n_comps=p["n_pcs"], svd_solver="arpack", **seed_kw(sc.pp.pca, seed))
    adata.obsm["X_pca"] = hv.obsm["X_pca"].astype(np.float32)
    adata.uns["pca_variance_ratio"] = hv.uns["pca"]["variance_ratio"]
    return adata
