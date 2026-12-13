"""Batch correction: Harmony (on PCA) and scVI (on raw counts).

Every method yields an embedding of the same size (n_pcs = n_latent = 30 by
default), because probe accuracy depends on dimensionality and the comparison
should only differ in the correction itself.

BBKNN is deliberately not included: it outputs a neighbour graph, not an
embedding, so the probe tests cannot be run on it. scANVI is excluded because
it trains on cell-type labels, which would make the evaluation circular.
"""
from __future__ import annotations

import logging
import time

import anndata as ad
import numpy as np
import scanpy as sc

from .config import seed_everything, seed_kw

log = logging.getLogger(__name__)
METHODS = ["Uncorrected", "Harmony", "scVI"]


def run_harmony(adata: ad.AnnData, cfg: dict, seed: int) -> np.ndarray:
    import harmonypy

    X = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
    ho = harmonypy.run_harmony(
        X, adata.obs[["batch"]], ["batch"],
        max_iter_harmony=cfg["integration"]["harmony_max_iter"], random_state=seed, verbose=False,
    )
    Z = np.asarray(ho.Z_corr)
    # harmonypy has returned both (dims x cells) and (cells x dims) across versions.
    if Z.shape != X.shape:
        Z = Z.T
    assert Z.shape == X.shape, f"Harmony output {Z.shape} != input {X.shape}"
    return Z.astype(np.float32)


def run_scvi(adata: ad.AnnData, cfg: dict, seed: int) -> tuple[np.ndarray, dict]:
    import scvi

    ic = cfg["integration"]
    scvi.settings.seed = seed
    seed_everything(seed)
    hv = adata[:, adata.var["highly_variable"]].copy()
    hv.X = hv.layers["counts"].copy()
    scvi.model.SCVI.setup_anndata(hv, layer="counts", batch_key="batch")
    model = scvi.model.SCVI(hv, n_latent=ic["n_latent"], n_layers=ic["scvi_n_layers"], gene_likelihood="nb")
    model.train(
        max_epochs=ic["scvi_max_epochs"], early_stopping=True, accelerator="cpu", devices=1,
        batch_size=ic["scvi_batch_size"], enable_progress_bar=False,
    )
    hist = model.history
    info = {"epochs_trained": int(len(hist["elbo_train"]))}
    info["stopped_early"] = info["epochs_trained"] < ic["scvi_max_epochs"]
    if "elbo_validation" in hist:
        val = hist["elbo_validation"].iloc[:, 0].astype(float)
        info["final_elbo_validation"] = float(val.iloc[-1])
        info["elbo_validation_curve"] = [round(float(v), 2) for v in val]
    return model.get_latent_representation().astype(np.float32), info


def integrate(adata: ad.AnnData, cfg: dict) -> tuple[ad.AnnData, dict]:
    """Adds obsm['X_harmony_s{seed}'] and obsm['X_scvi_s{seed}'] for every seed,
    one UMAP per method (first seed), and returns run info (timings, epochs)."""
    seeds = cfg["integration"]["seeds"]
    registry = {"Uncorrected": ["X_pca"], "Harmony": [], "scVI": []}
    info = {"harmony_sec": [], "scvi_sec": [], "scvi": []}
    for s in seeds:
        t = time.time()
        adata.obsm[f"X_harmony_s{s}"] = run_harmony(adata, cfg, s)
        info["harmony_sec"].append(round(time.time() - t, 1))
        registry["Harmony"].append(f"X_harmony_s{s}")

        t = time.time()
        Z, sinfo = run_scvi(adata, cfg, s)
        adata.obsm[f"X_scvi_s{s}"] = Z
        info["scvi_sec"].append(round(time.time() - t, 1))
        info["scvi"].append(sinfo)
        registry["scVI"].append(f"X_scvi_s{s}")
        log.info("seed %d: harmony %.1fs, scVI %.1fs", s, info["harmony_sec"][-1], info["scvi_sec"][-1])

    adata.uns["embeddings"] = registry
    for method, keys in registry.items():
        nk = f"nn_{method}"
        sc.pp.neighbors(adata, use_rep=keys[0], n_neighbors=15, key_added=nk, **seed_kw(sc.pp.neighbors, cfg["seed"]))
        sc.tl.umap(adata, neighbors_key=nk, **seed_kw(sc.tl.umap, cfg["seed"]))
        adata.obsm[f"X_umap_{method}"] = adata.obsm.pop("X_umap")
    return adata, info
