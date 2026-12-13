"""Render README.md from README.template.md + results/metrics.json.

Every number in the README comes from metrics.json. If the pipeline has not
been run yet, the README says so instead of showing numbers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .config import ROOT
from .integrate import METHODS


def pct(x, digits=0):
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def ms(d: dict, scale=100.0, digits=1, unit="%"):
    """'mean ± sd' from a {'mean','sd'} dict."""
    if not d or d.get("mean") is None:
        return "n/a"
    s = f"{scale * d['mean']:.{digits}f}"
    if d.get("sd"):
        s += f" ± {scale * d['sd']:.{digits}f}"
    return s + unit


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def observations(m: dict) -> list[str]:
    """Plain statements generated from the numbers (no opinions)."""
    p, nc, obs = m["probes"], m["negative_control"], []
    u = p["Uncorrected"]
    obs.append(
        f"Before correction a linear probe can tell the batch {ms(u['batch_global_logreg'])} of the time "
        f"(balanced accuracy), and {ms(u['batch_within_type_logreg'])} when I only compare cells of the same type. "
        f"Chance is 50%, and the fake-batch control gets {ms(nc['Uncorrected']['batch_within_type_logreg'])}."
    )
    for k in METHODS[1:]:
        lin, knn = p[k]["batch_within_type_logreg"]["mean"], p[k]["batch_within_type_knn"]["mean"]
        if lin is None or knn is None:
            continue
        if knn - lin > 0.05:
            obs.append(f"After {k}, kNN still finds the batch inside cell types {pct(knn, 1)} of the time, but the "
                       f"linear probe only {pct(lin, 1)}. So some batch signal is still there, it's just not in a "
                       f"straight line anymore.")
        elif lin - knn > 0.05:
            obs.append(f"After {k}, the linear probe still finds the batch inside cell types {pct(lin, 1)} of the "
                       f"time, but kNN only {pct(knn, 1)}. So the neighbourhoods are mixed, but the whole embedding is "
                       f"still shifted in one batch direction.")
        else:
            obs.append(f"After {k}, the linear ({pct(lin, 1)}) and kNN ({pct(knn, 1)}) probes are within 5 points "
                       f"of each other on batch inside cell types.")
    for k in METHODS[1:]:
        a, b = u["cross_batch_macro_f1"]["mean"], p[k]["cross_batch_macro_f1"]["mean"]
        if a is not None and b is not None:
            obs.append(f"Cross-batch cell-type macro-F1: {a:.3f} uncorrected and {b:.3f} with {k} "
                       f"({'+' if b >= a else ''}{b - a:.3f}).")
    pt = m["per_type"]
    for t in m.get("rare_types", []):
        base = pt["Uncorrected"]["knn_purity"].get(t)
        if base is None:
            continue
        vals = ", ".join(f"{k} {pt[k]['knn_purity'][t]:.2f}" for k in METHODS[1:])
        n = "/".join(str(v) for v in m["cell_counts_evaluated"][t].values())
        obs.append(f"{t} ({n} cells per batch): neighbour purity {base:.2f} uncorrected, {vals}.")
    return obs


def build_context(m: dict, cfg: dict, readme_dir: Path) -> dict:
    fig_rel = os.path.relpath(cfg["paths"]["figures_dir"], readme_dir).replace(os.sep, "/")
    ctx = {"has_results": bool(m), "fig": fig_rel, "mode": cfg["mode"]}
    if not m:
        return ctx
    p, scib = m["probes"], m["scib"]
    u, h, s = (p[k] for k in METHODS)
    ctx["headline"] = (
        f"Before correction a classifier could tell which batch a cell came from "
        f"{pct(u['batch_within_type_logreg']['mean'], 1)} of the time, even within the same cell type. After Harmony "
        f"that dropped to {pct(h['batch_within_type_logreg']['mean'], 1)} (chance is 50%) and after scVI to "
        f"{pct(s['batch_within_type_logreg']['mean'], 1)}. A cell-type classifier trained on one batch and tested on the "
        f"other went from {u['cross_batch_macro_f1']['mean']:.2f} macro-F1 to {h['cross_batch_macro_f1']['mean']:.2f} "
        f"(Harmony) and {s['cross_batch_macro_f1']['mean']:.2f} (scVI)."
    )
    ctx["k"] = {
        "u_bt": pct(u["batch_within_type_logreg"]["mean"], 1), "h_bt": pct(h["batch_within_type_logreg"]["mean"], 1),
        "s_bt": pct(s["batch_within_type_logreg"]["mean"], 1),
        "u_f1": f"{u['cross_batch_macro_f1']['mean']:.2f}", "h_f1": f"{h['cross_batch_macro_f1']['mean']:.2f}",
    }
    d = m["data"]
    batches = list(d["cells_after_qc"].keys())
    ctx["batches"] = batches
    ctx["data_table"] = md_table(
        ["Batch", "Cells (raw)", "Cells after QC", "Median UMIs/cell", "Median genes/cell"],
        [[r["batch"], f"{r['cells_before']:,}", f"{r['cells_after']:,}", f"{r['median_counts_kept']:,.0f}",
          f"{r['median_genes_kept']:,.0f}"] for r in m["qc_thresholds"]])
    ctx["d"] = d
    ctx["qc_table"] = md_table(
        ["Batch", "UMIs kept", "Genes kept", "Max % mito"],
        [[r["batch"], f"{r['min_counts']:,.0f} – {r['max_counts']:,.0f}", f"{r['min_genes']:,.0f} – {r['max_genes']:,.0f}",
          f"{r['max_pct_mt']:.1f}%"] for r in m["qc_thresholds"]])
    ann = m["annotation"]
    ctx["ann"] = ann
    ctx["annotation_table"] = md_table(
        ["Cell type"] + batches,
        [[t] + [f"{ann['counts'][t].get(b, 0):,}" for b in batches] for t in ann["counts"]])
    ctx["agreement"] = ", ".join(f"{b}: {pct(v, 1)}" for b, v in ann.get("agreement_celltypist_vs_markers", {}).items())

    cols = [c for c in scib["Uncorrected"].keys()]
    ctx["scib_table"] = md_table(["Metric"] + METHODS,
                                 [[c] + [ms(scib[k][c], 1, 3, "") for k in METHODS] for c in cols])
    rows = [
        ("Batch, all cells (linear)", "batch_global_logreg", "↓ (50% = chance)"),
        ("Batch, all cells (kNN)", "batch_global_knn", "↓ (50% = chance)"),
        ("Batch, within cell type (linear)", "batch_within_type_logreg", "↓ (50% = chance)"),
        ("Batch, within cell type (kNN)", "batch_within_type_knn", "↓ (50% = chance)"),
        ("Cell type, within one batch (macro-F1)", "celltype_macro_f1", "↑"),
        ("Cell type, train one batch, test the other (macro-F1)", "cross_batch_macro_f1", "↑"),
    ]
    ctx["probe_table"] = md_table(["Probe", "Better"] + METHODS,
                                  [[name, better] + [ms(p[k][key]) for k in METHODS] for name, key, better in rows])
    nc = m["negative_control"]
    ctx["negctrl_table"] = md_table(
        ["Probe on pseudo-batches"] + METHODS,
        [[f"{scope} ({'linear' if kind == 'logreg' else 'kNN'})"] + [ms(nc[k][f"batch_{key}_{kind}"]) for k in METHODS]
         for scope, key in (("all cells", "global"), ("within type", "within_type")) for kind in ("logreg", "knn")])
    dirs = [k for k in p["Uncorrected"] if k.startswith("cross_batch_macro_f1__")]
    ctx["cross_table"] = md_table(
        ["Train → test"] + METHODS,
        [[k.split("__")[1].replace("_to_", " → ")] + [f"{p[mm][k]['mean']:.3f}" for mm in METHODS] for k in dirs])
    ctx["observations"] = observations(m)
    ctx["n_eval"] = m["n_cells_evaluated"]
    ctx["n_other"] = m["n_cells_excluded_other"]
    ctx["seeds"] = m["seeds_integration"]
    ctx["shared_types"] = ", ".join(m["shared_types_for_batch_probes"])
    sens_path = Path(cfg["paths"]["results_dir"]) / "scvi_sensitivity.json"
    ctx["has_sensitivity"] = sens_path.exists()
    if sens_path.exists():
        sens = json.loads(sens_path.read_text())
        ctx["sensitivity_table"] = md_table(
            ["Variant (seed 0)", "Batch within type, linear ↓", "Batch within type, kNN ↓",
             "Cross-batch macro-F1 ↑", "Epochs trained"],
            [[r["variant"], pct(r["batch_within_type_logreg"], 1), pct(r["batch_within_type_knn"], 1),
              f"{r['cross_batch_macro_f1']:.3f}", r.get("epochs_trained") or (sens.get("main_run_epochs") if "main run" in r["variant"] else "")] for r in sens["rows"]])
        by = {r["variant"]: r for r in sens["rows"]}
        scv = [r for r in sens["rows"] if r["variant"].startswith("scVI")]
        lo = min(scv, key=lambda r: r["batch_within_type_logreg"])
        hi = max(scv, key=lambda r: r["batch_within_type_logreg"])
        ctx["observations"].append(
            f"scVI settings check: linear batch predictability inside cell types goes from "
            f"{pct(lo['batch_within_type_logreg'], 1)} ({lo['variant']}) to {pct(hi['batch_within_type_logreg'], 1)} "
            f"({hi['variant']}). Latent size matters a lot more than training length.")
        for r in scv:
            if "latent 10" in r["variant"]:
                ctx["k"]["s10_bt"] = pct(r["batch_within_type_logreg"], 1)
                ctx["k"]["s10_f1"] = f"{r['cross_batch_macro_f1']:.2f}"
            elif "latent 30" in r["variant"] and "main run" not in r["variant"]:
                ctx["k"]["s400_bt"] = pct(r["batch_within_type_logreg"], 1)
    rt = m.get("runtime_sec", {})
    ctx["runtime_min"] = f"{sum(v for v in rt.values() if v) / 60:.1f}"
    ctx["versions"] = ", ".join(f"{k} {v}" for k, v in m["versions"].items() if v)
    ctx["epochs"] = ", ".join(str(r["epochs_trained"]) for r in m["integration"].get("scvi", []))
    return ctx


def render_readme(cfg: dict) -> str:
    out = Path(cfg["paths"]["readme"])
    mpath = Path(cfg["paths"]["results_dir"]) / "metrics.json"
    m = json.loads(mpath.read_text()) if mpath.exists() else {}
    env = Environment(loader=FileSystemLoader(str(ROOT)), undefined=StrictUndefined, keep_trailing_newline=True)
    text = env.get_template("README.template.md").render(**build_context(m, cfg, out.parent))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return str(out)
