"""A small simulated two-batch PBMC-like dataset.

Used ONLY by the smoke test (`run_all.py --smoke`) and CI, so the whole
pipeline can be exercised without downloading anything. Nothing produced from
it goes into results/ or figures/.

Simulation: each cell type has a gene-expression profile with its marker genes
switched on; batch 2 gets gene-wise multiplicative distortions and deeper
sequencing (mimicking a chemistry change); counts are negative-binomial; a few
cells have high mitochondrial fractions so QC has something to remove.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .annotate import MARKERS

TYPE_PROPS = {
    "CD4 T": (0.38, 0.30), "CD8 T": (0.14, 0.12), "NK": (0.06, 0.08), "B": (0.13, 0.12),
    "CD14 Mono": (0.18, 0.24), "FCGR3A Mono": (0.06, 0.06), "cDC": (0.02, 0.03),
    "pDC": (0.01, 0.02), "Platelet": (0.02, 0.03),
}
MT_GENES = ["MT-ND1", "MT-ND2", "MT-CO1", "MT-CO2", "MT-ATP6", "MT-CO3", "MT-ND3", "MT-ND4", "MT-CYB"]


def make_synthetic_batches(n_cells=(700, 1400), seed: int = 0, n_genes: int = 1200) -> dict[str, ad.AnnData]:
    rng = np.random.default_rng(seed)
    markers = sorted({g for m in MARKERS.values() for g in m["pos"]})
    genes = markers + MT_GENES + ["ACTB", "B2M", "MALAT1"]
    genes += [f"SYNG{i:04d}" for i in range(n_genes - len(genes))]
    gidx = {g: i for i, g in enumerate(genes)}
    G = len(genes)

    base = rng.gamma(0.5, 1.0, G) + 0.02
    for g in MT_GENES:
        base[gidx[g]] = 3.0
    profiles = {}
    for t, m in MARKERS.items():
        p = base * np.exp(rng.normal(0, 0.35, G))
        for g in m["pos"]:
            p[gidx[g]] *= 30
        profiles[t] = p / p.sum()

    batch_shift = np.exp(rng.normal(0, 0.35, G))  # the "chemistry" distortion
    specs = [("v1_synth", n_cells[0], np.log(1800), 0, None), ("v3_synth", n_cells[1], np.log(6000), 1, batch_shift)]
    out = {}
    types = list(TYPE_PROPS)
    for name, n, log_lib, col, shift in specs:
        props = np.array([TYPE_PROPS[t][col] for t in types])
        labels = rng.choice(types, size=n, p=props / props.sum())
        lib = np.exp(rng.normal(log_lib, 0.35, n))
        mu = np.stack([profiles[t] for t in labels])
        if shift is not None:
            mu = mu * shift
            mu = mu / mu.sum(1, keepdims=True)
        dying = rng.random(n) < 0.04
        mt = [gidx[g] for g in MT_GENES]
        mu[np.ix_(dying, mt)] *= 25
        mu = mu / mu.sum(1, keepdims=True)
        mu = mu * lib[:, None]
        r = 4.0
        counts = rng.poisson(rng.gamma(r, mu / r)).astype(np.float32)
        a = ad.AnnData(sp.csr_matrix(counts))
        a.var_names = genes
        a.var["gene_ids"] = [f"ENSGSYN{i:06d}" for i in range(G)]
        a.obs_names = [f"cell{i}" for i in range(n)]
        a.obs["true_type"] = pd.Categorical(labels)
        out[name] = a
    return out
