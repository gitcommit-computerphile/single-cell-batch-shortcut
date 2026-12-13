"""Loading the two PBMC batches and merging them on shared genes.

Why match on Ensembl IDs: PBMC 3k was aligned to hg19 and PBMC 10k to GRCh38.
Some genes were renamed between those annotations, so matching on gene
*symbols* silently drops or mismatches genes. Ensembl IDs are stable.
"""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

log = logging.getLogger(__name__)


def _download(url: str, dest: Path) -> None:
    """Download with a browser-like User-Agent: the 10x Genomics CDN answers
    Python's default 'Python-urllib' agent with HTTP 403 Forbidden."""
    import shutil

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("Downloading %s", url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (single-cell-batch-shortcut)"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:  # noqa: S310 - URL from config
            shutil.copyfileobj(r, f, length=1 << 20)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url} ({e}).\n"
            f"Download it in your browser and save it as:\n  {dest}\n"
            f"then run the pipeline again (it will use the local file)."
        ) from e
    tmp.replace(dest)


def load_pbmc3k(data_dir: str) -> ad.AnnData:
    """PBMC 3k, 10x v1 chemistry, raw counts (scanpy's packaged copy)."""
    sc.settings.datasetdir = Path(data_dir)
    adata = sc.datasets.pbmc3k()
    adata.var_names_make_unique()
    return adata


def load_pbmc10k(data_dir: str, url: str) -> ad.AnnData:
    """PBMC 10k, 10x v3 chemistry, filtered feature-barcode matrix."""
    path = Path(data_dir) / "pbmc_10k_v3_filtered_feature_bc_matrix.h5"
    if not path.exists():
        _download(url, path)
    adata = sc.read_10x_h5(path)
    adata.var_names_make_unique()
    return adata


def load_scvi_pbmc(data_dir: str) -> dict[str, ad.AnnData]:
    """Optional alternative: PBMC 4k + 8k from scvi-tools (both 10x v2 chemistry,
    so the batch effect is weaker than v1 vs v3)."""
    import scvi

    full = scvi.data.pbmc_dataset(save_path=data_dir)
    if "gene_symbols" in full.var:
        full.var["gene_ids"] = full.var_names.astype(str)
        full.var_names = full.var["gene_symbols"].astype(str)
    else:
        full.var["gene_ids"] = full.var_names.astype(str)
    full.var_names_make_unique()
    out = {}
    for b in sorted(full.obs["batch"].astype(str).unique()):
        sub = full[full.obs["batch"].astype(str) == b].copy()
        sub.obs = sub.obs[[]]
        out[f"pbmc_scvi_batch{b}"] = sub
    return out


def merge_batches(batches: dict[str, ad.AnnData]) -> tuple[ad.AnnData, dict]:
    """Keep genes present in every batch (matched by Ensembl ID), concatenate,
    and add `obs['batch']`. Returns the merged AnnData and a small stats dict."""
    prepared, stats = {}, {"genes_per_batch": {}, "cells_per_batch_raw": {}}
    for name, a in batches.items():
        a = a.copy()
        if "gene_ids" not in a.var:
            raise ValueError(f"{name}: expected var['gene_ids'] (Ensembl IDs)")
        a.var["gene_symbol"] = a.var_names.astype(str)
        a.var_names = pd.Index(a.var["gene_ids"].astype(str))
        a = a[:, ~a.var_names.duplicated()].copy()
        a.obs_names = [f"{name}_{bc}" for bc in a.obs_names]
        a.obs = pd.DataFrame(index=a.obs_names)
        a.obs["batch"] = name
        if not sp.issparse(a.X):
            a.X = sp.csr_matrix(a.X)
        a.X = a.X.astype(np.float32)
        prepared[name] = a
        stats["genes_per_batch"][name] = int(a.n_vars)
        stats["cells_per_batch_raw"][name] = int(a.n_obs)

    names = list(prepared)
    shared = prepared[names[0]].var_names
    for n in names[1:]:
        shared = shared.intersection(prepared[n].var_names, sort=False)
    stats["genes_shared"] = int(len(shared))

    parts = [prepared[n][:, shared].copy() for n in names]
    merged = ad.concat(parts, join="inner", merge="first")
    merged.var["gene_ids"] = merged.var_names.astype(str)
    # Human-readable, unique symbols as var_names (needed for marker genes).
    merged.var_names = ad.utils.make_index_unique(pd.Index(merged.var["gene_symbol"].astype(str)))
    merged.obs["batch"] = pd.Categorical(merged.obs["batch"], categories=names)
    merged.X = sp.csr_matrix(merged.X)
    return merged, stats


def load_data(cfg: dict) -> tuple[ad.AnnData, dict]:
    """Entry point used by the pipeline: returns merged raw counts + stats."""
    src = cfg["data"]["source"]
    ddir = cfg["paths"]["data_dir"]
    if src == "10x":
        names = cfg["data"]["batch_names"]
        batches = {
            names["pbmc3k"]: load_pbmc3k(ddir),
            names["pbmc10k"]: load_pbmc10k(ddir, cfg["data"]["pbmc10k_url"]),
        }
    elif src == "scvi":
        batches = load_scvi_pbmc(ddir)
    elif src == "synthetic":
        from .synthetic import make_synthetic_batches

        batches = make_synthetic_batches(cfg["data"].get("synthetic_cells", [700, 1400]), seed=cfg["seed"])
    else:
        raise ValueError(f"unknown data.source: {src}")
    merged, stats = merge_batches(batches)
    stats["source"] = src
    return merged, stats
