"""Configuration loading, seeding and small version-compatibility helpers."""
from __future__ import annotations

import copy
import inspect
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike | None = None, smoke: bool = False) -> dict:
    """Read config.yaml; in smoke mode apply the `smoke.overrides` block.

    All paths are resolved against the repository root, so notebooks and
    scripts behave the same wherever they are launched from.
    """
    path = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    if smoke:
        cfg = _deep_update(cfg, cfg.get("smoke", {}).get("overrides", {}))
    cfg["mode"] = "smoke" if smoke else "full"
    for key, rel in cfg["paths"].items():
        p = (ROOT / rel).resolve()
        cfg["paths"][key] = str(p)
        if key.endswith("_dir"):
            p.mkdir(parents=True, exist_ok=True)
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def seed_kw(func, seed: int) -> dict:
    """Scanpy renamed `random_state` to `rng` (1.12+). Pass whichever exists."""
    params = inspect.signature(func).parameters
    if "rng" in params:
        return {"rng": seed}
    if "random_state" in params:
        return {"random_state": seed}
    return {}


def package_versions() -> dict:
    """Versions of the libraries that determine the numbers (saved with results)."""
    import importlib
    import platform

    out = {"python": platform.python_version()}
    for name in ["numpy", "pandas", "scipy", "scanpy", "anndata", "scvi", "torch",
                 "harmonypy", "scib_metrics", "celltypist", "sklearn", "jax"]:
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:  # noqa: BLE001 - optional packages
            out[name] = None
    return out
