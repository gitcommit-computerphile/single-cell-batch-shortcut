"""Sensitivity check for the scVI result.

The main run trained scVI for at most 200 epochs with a 30-dimensional latent
space (to match the 30 PCs). This script asks whether the finding "scVI leaves
a linearly readable batch direction" survives (a) longer training and (b)
scVI's default latent size of 10. For a fair comparison at 10 dimensions it
also runs Harmony on the first 10 PCs. Seed 0 only.

    python scripts/scvi_sensitivity.py        # needs data/processed/integrated.h5ad
Writes results/scvi_sensitivity.csv, results/scvi_sensitivity.json and
figures/fig6_scvi_sensitivity.png.
"""
from __future__ import annotations

import copy
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402

from sbs.config import load_config  # noqa: E402
from sbs.evaluate import labeled_subset  # noqa: E402
from sbs.integrate import run_harmony, run_scvi  # noqa: E402
from sbs.probes import ProbeDesign  # noqa: E402

METRICS = ["batch_global_logreg", "batch_within_type_logreg", "batch_within_type_knn",
           "celltype_macro_f1", "cross_batch_macro_f1"]


def main(smoke: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(smoke=smoke)
    res_dir, fig_dir = Path(cfg["paths"]["results_dir"]), Path(cfg["paths"]["figures_dir"])
    adata = sc.read_h5ad(Path(cfg["paths"]["processed_dir"]) / "integrated.h5ad")
    long_epochs = 2 * cfg["integration"]["scvi_max_epochs"]

    variants = [  # (name, method, n_dims, max_epochs or None for existing embedding)
        ("Uncorrected PCA (30 PCs)", "pca", 30, None),
        ("Harmony (30 PCs)", "existing:X_harmony_s0", 30, None),
        (f"scVI latent 30, {cfg['integration']['scvi_max_epochs']} epochs (main run)", "existing:X_scvi_s0", 30, None),
        (f"scVI latent 30, {long_epochs} epochs", "scvi", 30, long_epochs),
        ("Uncorrected PCA (10 PCs)", "pca", 10, None),
        ("Harmony (10 PCs)", "harmony", 10, None),
        (f"scVI latent 10, {long_epochs} epochs", "scvi", 10, long_epochs),
    ]
    sub_mask = (adata.obs["cell_type"] != "Other").to_numpy()
    sub = labeled_subset(adata)
    design = ProbeDesign(sub.obs["batch"].values, sub.obs["cell_type"].values, cfg)

    rows, curves = [], {}
    for name, method, ndim, epochs in variants:
        t0 = time.time()
        info = {}
        if method == "pca":
            Z = adata.obsm["X_pca"][:, :ndim]
        elif method.startswith("existing:"):
            Z = adata.obsm[method.split(":", 1)[1]]
        elif method == "harmony":
            tmp = adata.copy()
            tmp.obsm["X_pca"] = adata.obsm["X_pca"][:, :ndim].copy()
            Z = run_harmony(tmp, cfg, seed=0)
        else:  # scvi
            c = copy.deepcopy(cfg)
            c["integration"]["n_latent"], c["integration"]["scvi_max_epochs"] = ndim, epochs
            Z, info = run_scvi(adata, c, seed=0)
            curves[name] = info.pop("elbo_validation_curve", [])
        vals, _ = design.run(np.asarray(Z)[sub_mask])
        row = {"variant": name, "dims": ndim, "runtime_sec": round(time.time() - t0, 1), **info}
        for m in METRICS:
            row[m] = float(np.mean(vals[m]))
            row[m + "_sd"] = float(np.std(vals[m], ddof=1)) if len(vals[m]) > 1 else None
        rows.append(row)
        logging.info("%s: within-type batch (linear) %.3f, kNN %.3f, cross-batch F1 %.3f",
                     name, row["batch_within_type_logreg"], row["batch_within_type_knn"], row["cross_batch_macro_f1"])

    main_info = json.loads((res_dir / "integration.json").read_text())["scvi"][0]
    curves[variants[2][0]] = main_info.get("elbo_validation_curve", [])
    df = pd.DataFrame(rows)
    df.to_csv(res_dir / "scvi_sensitivity.csv", index=False)
    (res_dir / "scvi_sensitivity.json").write_text(json.dumps(
        {"rows": rows, "main_run_epochs": main_info.get("epochs_trained"),
         "main_run_stopped_early": main_info.get("stopped_early")}, indent=2, default=float))

    from sbs.plots import plot_scvi_sensitivity
    plot_scvi_sensitivity(df, curves, fig_dir / "fig6_scvi_sensitivity.png")
    print(df[["variant"] + METRICS].round(3).to_string(index=False))


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)
