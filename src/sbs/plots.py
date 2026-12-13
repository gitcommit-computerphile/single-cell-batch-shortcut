"""All figures. Every figure is drawn from saved results (metrics.json, the
processed AnnData and QC tables), never from hand-entered numbers."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .annotate import CELL_TYPES, DOTPLOT_GENES, OTHER  # noqa: E402
from .integrate import METHODS  # noqa: E402

# Validated categorical palette (fixed order, never cycled); 9th type = neutral gray.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TYPE_COLORS = {t: c for t, c in zip(CELL_TYPES, PALETTE + ["#5c5c5c"])}
TYPE_COLORS[OTHER] = "#d0d0d0"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", ["#eef5fd", "#257de0", "#0b3a73"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.grid": False, "grid.color": GRID, "axes.axisbelow": True,
})


def batch_colors(batches) -> dict:
    return {b: PALETTE[i] for i, b in enumerate(batches)}


def _save(fig, path: Path) -> str:
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return str(path)


def _pct(x):
    return None if x is None else 100 * x


# --------------------------------------------------------------------------- #
def fig_qc(cell_table: pd.DataFrame, thresholds: pd.DataFrame, out: Path) -> str:
    batches = list(cell_table["batch"].cat.categories)
    bcol = batch_colors(batches)
    panels = [("n_genes_by_counts", "Genes detected per cell", "min_genes", "max_genes", True),
              ("total_counts", "UMIs per cell", "min_counts", "max_counts", True),
              ("pct_counts_mt", "% mitochondrial UMIs", None, "max_pct_mt", False)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    thr = thresholds.set_index("batch")
    for ax, (col, title, lo, hi, logy) in zip(axes, panels):
        data = [cell_table.loc[cell_table["batch"] == b, col].to_numpy() for b in batches]
        if logy:
            data = [np.log10(np.clip(d, 1, None)) for d in data]
        parts = ax.violinplot(data, showextrema=False, widths=0.8)
        for body, b in zip(parts["bodies"], batches):
            body.set_facecolor(bcol[b]); body.set_alpha(0.55); body.set_edgecolor("none")
        for i, b in enumerate(batches, start=1):
            for key in (lo, hi):
                if key is None:
                    continue
                v = thr.loc[b, key]
                v = np.log10(max(v, 1)) if logy else v
                ax.hlines(v, i - 0.42, i + 0.42, color=INK, lw=1.5, linestyles="--")
        ax.set_xticks(range(1, len(batches) + 1))
        ax.set_xticklabels([f"{b}\nkept {thr.loc[b, 'cells_after']:,}/{thr.loc[b, 'cells_before']:,}" for b in batches])
        ax.set_title(title)
        if logy:
            lo_v, hi_v = ax.get_ylim()
            nice = [v for v in (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000)
                    if lo_v <= np.log10(v) <= hi_v]
            ax.set_yticks(np.log10(nice))
            ax.set_yticklabels([f"{v:,}" for v in nice])
        ax.set_axisbelow(True)
        ax.grid(axis="y")
    fig.suptitle("QC metrics per batch before filtering (dashed = per-batch thresholds)", y=1.03, fontsize=12, fontweight="bold")
    return _save(fig, out)


def fig_dotplot(adata, out: Path) -> str:
    import scanpy as sc

    sub = adata[adata.obs["cell_type"] != OTHER].copy()
    sub.obs["cell_type"] = sub.obs["cell_type"].cat.remove_unused_categories()
    sub.obs["type_batch"] = pd.Categorical(
        sub.obs["cell_type"].astype(str) + " | " + sub.obs["batch"].astype(str),
        categories=[f"{t} | {b}" for t in sub.obs["cell_type"].cat.categories
                    for b in sub.obs["batch"].cat.categories])
    sub.obs["type_batch"] = sub.obs["type_batch"].cat.remove_unused_categories()
    genes = [g for g in DOTPLOT_GENES if g in sub.var_names]
    sub.X = sub.layers["lognorm"]
    dp = sc.pl.dotplot(sub, genes, groupby="type_batch", standard_scale="var", return_fig=True, show=False,
                       title="Marker genes per cell type, shown separately for each batch")
    dp.savefig(out, bbox_inches="tight", dpi=200)
    plt.close("all")
    return str(out)


def fig_umap_grid(adata, out: Path) -> str:
    batches = list(adata.obs["batch"].cat.categories)
    bcol = batch_colors(batches)
    rng = np.random.default_rng(0)
    order = rng.permutation(adata.n_obs)  # random draw order: no batch is always on top
    s = float(np.clip(20000 / adata.n_obs, 0.8, 5))
    fig, axes = plt.subplots(len(METHODS), 2, figsize=(11, 5.2 * len(METHODS)))
    ct = adata.obs["cell_type"].astype(str).to_numpy()
    bt = adata.obs["batch"].astype(str).to_numpy()
    for r, method in enumerate(METHODS):
        U = adata.obsm[f"X_umap_{method}"]
        ax = axes[r, 0]
        ax.scatter(U[order, 0], U[order, 1], s=s, c=[bcol[b] for b in bt[order]], linewidths=0, rasterized=True)
        ax.set_title(f"{method} — coloured by batch")
        ax = axes[r, 1]
        ax.scatter(U[order, 0], U[order, 1], s=s, c=[TYPE_COLORS[t] for t in ct[order]], linewidths=0, rasterized=True)
        ax.set_title(f"{method} — coloured by cell type")
        for t in CELL_TYPES:  # direct labels so identity is never colour-alone
            m = ct == t
            if m.sum() >= 10:
                x, y = np.median(U[m], axis=0)
                ax.text(x, y, t, fontsize=8, ha="center", va="center", color=INK,
                        path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
            ax.spines[["left", "bottom"]].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=bcol[b], markersize=7, label=b) for b in batches]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1.005), ncol=len(batches), title="Batch")
    fig.suptitle("UMAP of each embedding (rows) coloured by batch and by cell type", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out)


def fig_headline(m: dict, out: Path) -> str:
    """Within-type batch predictability (down = better) vs cross-batch
    cell-type macro-F1 (right = better)."""
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    probes, nc = m["probes"], m["negative_control"]
    for method in METHODS:
        y, x = probes[method]["batch_within_type_logreg"], probes[method]["cross_batch_macro_f1"]
        ax.errorbar(x["mean"], _pct(y["mean"]), xerr=x["sd"] or 0, yerr=_pct(y["sd"]) or 0,
                    fmt="o", color=INK, ecolor=INK2, elinewidth=1, capsize=3, markersize=8)
        ax.annotate(method, (x["mean"], _pct(y["mean"])), textcoords="offset points", xytext=(8, 6), fontsize=10, color=INK)
    ax.axhline(50, color=INK2, ls=":", lw=1)
    ax.text(ax.get_xlim()[0], 50, " chance (50%)", va="bottom", fontsize=8, color=INK2)
    ncv = nc["Uncorrected"]["batch_within_type_logreg"]["mean"]
    if ncv is not None:
        ax.axhline(100 * ncv, color=PALETTE[1], ls="--", lw=1)
        ax.text(ax.get_xlim()[1], 100 * ncv, "pseudo-batch control ", va="top", ha="right", fontsize=8, color=INK)
    ax.set_xlabel("Cross-batch cell-type macro-F1 (train one batch, test the other)")
    ax.set_ylabel("Batch predictable within a cell type (%)")
    ax.set_title("Batch shortcut vs cell-type transfer, per method")
    ax.grid(True)
    ax.text(0, -0.2, "Linear probe, balanced classes. Error bars: SD over seeds × CV folds (y), seeds × directions (x).",
            transform=ax.transAxes, fontsize=7.5, color=INK2)
    return _save(fig, out)


def _bars(ax, series: list[tuple[str, list, list]], ylabel: str):
    n = len(series)
    width = 0.66 / n
    x = np.arange(len(METHODS))
    for i, (name, means, sds) in enumerate(series):
        pos = x - 0.33 + width * (i + 0.5)
        ax.bar(pos, means, width * 0.88, yerr=sds, color=PALETTE[i], label=name, capsize=2,
               error_kw={"elinewidth": 0.8, "ecolor": INK2})
        for p, v, e in zip(pos, means, sds):
            ax.text(p, v + (e or 0) + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(METHODS)
    ax.set_ylabel(ylabel); ax.set_ylim(0, 110); ax.grid(axis="y")


def fig_shortcut(m: dict, out: Path) -> str:
    p = m["probes"]

    def col(metric):
        return [_pct(p[k][metric]["mean"]) for k in METHODS], [_pct(p[k][metric]["sd"]) or 0 for k in METHODS]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    _bars(a1, [("all cells, linear", *col("batch_global_logreg")),
               ("within cell type, linear", *col("batch_within_type_logreg")),
               ("within cell type, kNN", *col("batch_within_type_knn"))], "Balanced accuracy (%)")
    a1.axhline(50, color=INK, ls="--", lw=1)
    a1.text(-0.45, 51, "chance", fontsize=8, color=INK2, ha="left", va="bottom")
    a1.set_title("Can a probe tell which batch a cell came from? (lower = better)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8.5)
    _bars(a2, [("within-batch CV", *col("celltype_macro_f1")),
               ("cross-batch transfer", *col("cross_batch_macro_f1"))], "Macro-F1 (%)")
    a2.set_title("Can a probe tell the cell type? (higher = better)")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out)


def fig_metrics(m: dict, out: Path) -> str:
    scib = m["scib"]
    cols = [c for c in scib["Uncorrected"].keys() if c not in ("Total",)]
    fig = plt.figure(figsize=(13, 4.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.3, 1])
    ax_t = fig.add_subplot(gs[0]); ax_t.axis("off")
    cell = [[("—" if scib[k][c]["mean"] is None else f"{scib[k][c]['mean']:.3f}" +
              ("" if not scib[k][c]["sd"] else f"\n±{scib[k][c]['sd']:.3f}")) for k in METHODS] for c in cols]
    tbl = ax_t.table(cellText=cell, rowLabels=cols, colLabels=METHODS, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.55)
    for (r, c), cl in tbl.get_celld().items():
        cl.set_edgecolor(GRID)
        if r == 0 or c == -1:
            cl.set_text_props(fontweight="bold", color=INK)
    ax_t.set_title("scib-metrics (raw scores, mean ± SD over seeds)")

    ax = fig.add_subplot(gs[1])
    for k in METHODS:
        x, y = scib[k].get("Bio conservation", {}), scib[k].get("Batch correction", {})
        if x.get("mean") is None or y.get("mean") is None:
            continue
        ax.errorbar(x["mean"], y["mean"], xerr=x["sd"] or 0, yerr=y["sd"] or 0, fmt="o", color=INK,
                    ecolor=INK2, capsize=3, markersize=8)
        ax.annotate(k, (x["mean"], y["mean"]), textcoords="offset points", xytext=(7, 5), fontsize=9)
    ax.set_xlabel("Biology kept (scib aggregate)")
    ax.set_ylabel("Batch mixing (scib aggregate)")
    ax.set_title("Batch mixing vs biology kept")
    ax.margins(0.25); ax.grid(True)
    fig.tight_layout()
    return _save(fig, out)


def _heat(ax, df: pd.DataFrame, title: str, rare: list[str]):
    ax.imshow(df.to_numpy(), cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else INK)
    ax.set_xticks(range(df.shape[1])); ax.set_xticklabels(df.columns)
    ax.set_yticks(range(df.shape[0])); ax.set_yticklabels(df.index)
    for lbl in ax.get_yticklabels():
        if lbl.get_text().split(" (")[0] in rare:
            lbl.set_fontweight("bold")
    ax.set_title(title)
    ax.spines[:].set_visible(False)


def fig_rare_types(m: dict, out: Path) -> str:
    counts = m["cell_counts_evaluated"]
    rare = m["rare_types"]
    pt = m["per_type"]
    types = [t for t in CELL_TYPES if t in pt["Uncorrected"]["knn_purity"]]
    lab = {t: f"{t} (n={'/'.join(str(v) for v in counts[t].values())})" for t in types}
    pur = pd.DataFrame({k: [pt[k]["knn_purity"][t] for t in types] for k in METHODS}, index=[lab[t] for t in types])
    rec_types = sorted({t for d in pt["Uncorrected"]["cross_batch_recall"].values() for t in d},
                       key=lambda t: CELL_TYPES.index(t))
    rec = pd.DataFrame({k: [np.mean([d[t] for d in pt[k]["cross_batch_recall"].values()]) for t in rec_types]
                        for k in METHODS}, index=[lab[t] for t in rec_types])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.45 * len(types) + 1.8))
    _heat(a1, pur, "kNN purity: share of neighbours with the same type", rare)
    _heat(a2, rec, "Cross-batch recall per type (mean of both directions)", rare)
    fig.suptitle("Over-correction check (bold = rare types; n = cells per batch)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out)


def make_all(adata, m: dict, cell_table, thresholds, fig_dir: str) -> list[str]:
    d = Path(fig_dir)
    d.mkdir(parents=True, exist_ok=True)
    return [
        fig_headline(m, d / "fig0_headline.png"),
        fig_umap_grid(adata, d / "fig1_umap_grid.png"),
        fig_metrics(m, d / "fig2_metrics_table.png"),
        fig_shortcut(m, d / "fig3_shortcut_test.png"),
        fig_qc(cell_table, thresholds, d / "fig4a_qc_per_batch.png"),
        fig_dotplot(adata, d / "fig4b_marker_dotplot.png"),
        fig_rare_types(m, d / "fig5_overcorrection.png"),
    ]


def plot_scvi_sensitivity(df: pd.DataFrame, curves: dict, out: Path) -> str:
    """Left: within-type batch predictability per variant (linear and kNN).
    Right: scVI validation loss per epoch, to show whether training converged."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(df))
    h = 0.36
    a1.barh(y - h / 2, 100 * df["batch_within_type_logreg"], h * 0.9, color=PALETTE[0], label="linear probe")
    a1.barh(y + h / 2, 100 * df["batch_within_type_knn"], h * 0.9, color=PALETTE[1], label="kNN probe")
    for yi, (l, k) in enumerate(zip(df["batch_within_type_logreg"], df["batch_within_type_knn"])):
        a1.text(100 * l + 0.8, yi - h / 2, f"{100 * l:.0f}", va="center", fontsize=8, color=INK)
        a1.text(100 * k + 0.8, yi + h / 2, f"{100 * k:.0f}", va="center", fontsize=8, color=INK)
    a1.axvline(50, color=INK, ls="--", lw=1)
    a1.set_yticks(y); a1.set_yticklabels(df["variant"]); a1.invert_yaxis()
    a1.set_xlim(40, 108); a1.set_xlabel("Batch predictable within a cell type (%), 50 = chance")
    a1.set_title("Does the scVI result depend on training length or latent size?")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2); a1.grid(axis="x")
    for i, (name, c) in enumerate(curves.items()):
        if c:
            a2.plot(np.arange(1, len(c) + 1), c, lw=2, color=PALETTE[i % len(PALETTE)], label=name)
    a2.set_xlabel("Epoch"); a2.set_ylabel("Validation ELBO (lower = better)")
    a2.set_title("scVI training curves")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8); a2.grid(True)
    fig.tight_layout()
    return _save(fig, out)
