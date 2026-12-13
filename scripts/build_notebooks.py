"""Regenerate the three notebooks in notebooks/ (they are thin, narrated
wrappers around the same functions run_all.py uses, so results never drift
between the notebooks and the script)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SETUP = '''import sys, json
from pathlib import Path
ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(ROOT / "src"))          # works without `pip install -e .`

import pandas as pd
from IPython.display import Image, Markdown, display
from sbs import pipeline
from sbs.config import load_config

SMOKE = False   # True = small simulated dataset (fast check; writes to *_smoke folders)
cfg = load_config(smoke=SMOKE)
RES, FIG = Path(cfg["paths"]["results_dir"]), Path(cfg["paths"]["figures_dir"])
print(cfg["mode"], "| data source:", cfg["data"]["source"])'''

nb1 = [
    md("# 01 · QC, preprocessing and cell-type labels\n\n"
       "Here I load PBMC 3k (10x v1) and PBMC 10k (10x v3) and merge them on shared Ensembl IDs, because the two "
       "use different genome versions. Then I do QC with separate cutoffs for each batch, normalise, pick highly "
       "variable genes, run PCA, and label each batch on its own before any correction. That way the labels don't "
       "depend on the methods I'm comparing."),
    code(SETUP),
    md("## Run the step\nCached in `data/processed/prepared.h5ad`; set `force=True` to recompute."),
    code('adata = pipeline.step_prepare(cfg, force=False)\nadata'),
    md("## QC thresholds per batch\nBounds are median ± k·MAD within each batch (see `config.yaml`), on top of "
       "≥ 200 genes per cell and ≥ 3 cells per gene."),
    code('pd.read_csv(RES / "qc_thresholds.csv").round(1)'),
    md("## Cell-type counts per batch"),
    code('pd.crosstab(adata.obs["cell_type"], adata.obs["batch"])'),
    md("## How CellTypist's fine labels were mapped to the nine coarse types\n"
       "Audit this table: anything mapped to `Other` is excluded from evaluation."),
    code('pd.read_csv(RES / "annotation_fine_to_coarse.csv").sort_values("n_cells", ascending=False).head(40)'),
    md("## Is the batch effect visible before correction?\nIf the first PCs separate the batches, batch "
       "dominates the structure of the data."),
    code('''import scanpy as sc
sc.pl.pca(adata, color=["batch", "cell_type"], components=["1,2"], ncols=2, wspace=0.4)'''),
]

nb2 = [
    md("# 02 · Batch correction (Harmony, scVI)\n\n"
       "Harmony corrects the 30 PCs. scVI learns a 30-dimensional space from the raw counts, with batch as an "
       "input. Both run once per seed from `config.yaml`. I keep every embedding at 30 dimensions because "
       "probe accuracy depends on the number of dimensions."),
    code(SETUP),
    md("## Run the step\nCached in `data/processed/integrated.h5ad`. scVI is the slow part (a few minutes per seed on CPU)."),
    code('adata = pipeline.step_integrate(cfg, force=False)\nadata.uns["embeddings"]'),
    code('json.loads((RES / "integration.json").read_text())'),
    md("## UMAPs by batch and by cell type\nBefore correction the cells should split by batch. After a good "
       "correction they should mix by batch but still split by cell type. A UMAP is just a picture though, "
       "notebook 03 actually measures it."),
    code('''from sbs.plots import fig_umap_grid
FIG.mkdir(exist_ok=True, parents=True)
display(Image(fig_umap_grid(adata, FIG / "fig1_umap_grid.png")))'''),
]

nb3 = [
    md("# 03 · Evaluation: is the shortcut gone, and is the biology still there?\n\n"
       "* **scib-metrics**: how well batches mix vs how much biology is kept\n"
       "* **Shortcut test**: can a simple classifier still tell the batch (should drop to 50%) and the cell type "
       "(should stay high)? I balance the batches, also test inside each cell type, and use both a linear and a "
       "kNN probe to see if the batch was removed or just hidden.\n"
       "* **Negative control**: fake batches made from one real batch should score about 50%\n"
       "* **Cross-batch test**: train on one batch, test on the other\n"
       "* **Over-correction**: do rare types (platelets, cDC, pDC) stay separate?"),
    code(SETUP),
    md("## Run evaluation, figures and README\nAbout 5–10 minutes on CPU (scib-metrics on 7 embeddings)."),
    code('''m = pipeline.step_evaluate(cfg)
figs = pipeline.step_figures(cfg)
pipeline.step_readme(cfg)'''),
    md("## Headline"),
    code('display(Image(FIG / "fig0_headline.png"))'),
    md("## Shortcut test"),
    code('''from sbs.report import build_context
ctx = build_context(m, cfg, Path(cfg["paths"]["readme"]).parent)
display(Markdown(ctx["probe_table"]))
display(Markdown("**Negative control**\\n\\n" + ctx["negctrl_table"]))
display(Image(FIG / "fig3_shortcut_test.png"))'''),
    md("## Cross-batch generalisation"),
    code('display(Markdown(ctx["cross_table"]))'),
    md("## scib-metrics"),
    code('display(Markdown(ctx["scib_table"]))\ndisplay(Image(FIG / "fig2_metrics_table.png"))'),
    md("## Over-correction check"),
    code('display(Image(FIG / "fig5_overcorrection.png"))'),
    md("## QC and marker genes"),
    code('display(Image(FIG / "fig4a_qc_per_batch.png"))\ndisplay(Image(FIG / "fig4b_marker_dotplot.png"))'),
    md("## Notes generated from the numbers"),
    code('display(Markdown("\\n".join("* " + o for o in ctx["observations"])))'),
]

for name, cells in [("01_qc_preprocess", nb1), ("02_integration", nb2), ("03_evaluation", nb3)]:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "language_info": {"name": "python"}}
    nbf.write(nb, ROOT / "notebooks" / f"{name}.ipynb")
    print("wrote", name)
