"""The four pipeline steps. Each step reads the previous step's output from
disk, so steps (and notebooks) can be re-run independently.

    prepare   -> data/processed/prepared.h5ad     (load, merge, QC, preprocess, annotate)
    integrate -> data/processed/integrated.h5ad   (Harmony, scVI, UMAPs)
    evaluate  -> results/metrics.json + CSVs      (scib-metrics, probes, over-correction)
    figures   -> figures/*.png
    readme    -> README.md                        (numbers filled from metrics.json)
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import anndata as ad
import pandas as pd
import scanpy as sc

from .annotate import annotate
from .config import package_versions, seed_everything
from .data import load_data
from .evaluate import evaluate
from .integrate import integrate
from .preprocess import preprocess
from .qc import run_qc

log = logging.getLogger(__name__)


def _p(cfg, key, name=None) -> Path:
    base = Path(cfg["paths"][key])
    return base / name if name else base


def _dump(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def step_prepare(cfg: dict, force: bool = False) -> ad.AnnData:
    out = _p(cfg, "processed_dir", "prepared.h5ad")
    if out.exists() and not force:
        log.info("prepare: using cached %s", out)
        return sc.read_h5ad(out)
    t0 = time.time()
    seed_everything(cfg["seed"])
    adata, stats = load_data(cfg)
    adata, thresholds, cell_table = run_qc(adata, cfg)
    adata = preprocess(adata, cfg)
    adata, ann_summary, audit = annotate(adata, cfg)

    thresholds.to_csv(_p(cfg, "results_dir", "qc_thresholds.csv"), index=False)
    cell_table.to_csv(_p(cfg, "processed_dir", "qc_cells.csv.gz"))
    audit.to_csv(_p(cfg, "results_dir", "annotation_fine_to_coarse.csv"), index=False)
    stats.update({
        "cells_after_qc": {str(b): int(n) for b, n in adata.obs["batch"].value_counts().items()},
        "genes_after_qc": int(adata.n_vars),
        "n_hvg": int(adata.var["highly_variable"].sum()),
        "n_pcs": int(adata.obsm["X_pca"].shape[1]),
    })
    _dump({"data": stats, "qc_thresholds": thresholds.to_dict(orient="records"),
           "annotation": ann_summary, "runtime_sec": {"prepare": round(time.time() - t0, 1)}},
          _p(cfg, "results_dir", "prepare.json"))
    adata.write_h5ad(out)
    return adata


def step_integrate(cfg: dict, force: bool = False) -> ad.AnnData:
    out = _p(cfg, "processed_dir", "integrated.h5ad")
    src = _p(cfg, "processed_dir", "prepared.h5ad")
    stale = out.exists() and out.stat().st_mtime < src.stat().st_mtime  # prepare was re-run
    if out.exists() and not force and not stale:
        log.info("integrate: using cached %s", out)
        return sc.read_h5ad(out)
    t0 = time.time()
    adata = sc.read_h5ad(src)
    adata, info = integrate(adata, cfg)
    info["runtime_sec"] = round(time.time() - t0, 1)
    _dump(info, _p(cfg, "results_dir", "integration.json"))
    adata.write_h5ad(out)
    return adata


def step_evaluate(cfg: dict) -> dict:
    t0 = time.time()
    adata = sc.read_h5ad(_p(cfg, "processed_dir", "integrated.h5ad"))
    results, tables = evaluate(adata, cfg)
    for name, df in tables.items():
        df.to_csv(_p(cfg, "results_dir", f"{name}.csv"))

    prep = _load_json(_p(cfg, "results_dir", "prepare.json"))
    integ = _load_json(_p(cfg, "results_dir", "integration.json"))
    metrics = {
        "mode": cfg["mode"],
        "seed": cfg["seed"],
        "seeds_integration": cfg["integration"]["seeds"],
        **prep,
        "integration": integ,
        **results,
        "versions": package_versions(),
    }
    metrics.setdefault("runtime_sec", {})
    metrics["runtime_sec"]["integrate"] = integ.get("runtime_sec")
    metrics["runtime_sec"]["evaluate"] = round(time.time() - t0, 1)
    _dump(metrics, _p(cfg, "results_dir", "metrics.json"))
    return metrics


def step_figures(cfg: dict) -> list[str]:
    from .plots import make_all

    adata = sc.read_h5ad(_p(cfg, "processed_dir", "integrated.h5ad"))
    m = _load_json(_p(cfg, "results_dir", "metrics.json"))
    cell_table = pd.read_csv(_p(cfg, "processed_dir", "qc_cells.csv.gz"), index_col=0)
    cell_table["batch"] = pd.Categorical(cell_table["batch"], categories=list(adata.obs["batch"].cat.categories))
    thresholds = pd.read_csv(_p(cfg, "results_dir", "qc_thresholds.csv"))
    return make_all(adata, m, cell_table, thresholds, cfg["paths"]["figures_dir"])


def step_readme(cfg: dict) -> str:
    from .report import render_readme

    return render_readme(cfg)
