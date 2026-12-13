"""Run the whole study end to end.

    python scripts/run_all.py              # real data -> results/, figures/, README.md
    python scripts/run_all.py --smoke      # simulated data, fast -> results_smoke/, figures_smoke/
    python scripts/run_all.py --from evaluate   # re-run from a given step
    python scripts/run_all.py --force      # ignore cached prepared/integrated data
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from sbs import pipeline  # noqa: E402
from sbs.config import load_config  # noqa: E402

STEPS = ["prepare", "integrate", "evaluate", "figures", "readme"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml (default: repo root)")
    ap.add_argument("--smoke", action="store_true", help="simulated data, few epochs")
    ap.add_argument("--from", dest="start", choices=STEPS, default=None,
                    help="start from this step (recomputes it)")
    ap.add_argument("--force", action="store_true", help="recompute cached steps")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    cfg = load_config(args.config, smoke=args.smoke)
    start = STEPS.index(args.start or "prepare")

    # prepare/integrate are cached in data/processed/. They are recomputed with
    # --force, when --from names them, or (integrate) when prepare is newer.
    t0 = time.time()
    if start <= 0:
        pipeline.step_prepare(cfg, force=args.force or args.start == "prepare")
    if start <= 1:
        pipeline.step_integrate(cfg, force=args.force or args.start == "integrate")
    if start <= 2:
        pipeline.step_evaluate(cfg)
    if start <= 3:
        for f in pipeline.step_figures(cfg):
            logging.info("figure: %s", f)
    readme = pipeline.step_readme(cfg)
    logging.info("README written: %s", readme)
    logging.info("done in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
