"""Configuration loading: YAML files deep-merged left to right."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(paths=None, overrides: dict | None = None) -> dict:
    """Load default.yaml, then each extra file in order, then overrides."""
    paths = list(paths or [])
    if not paths or Path(paths[0]).resolve() != DEFAULT_CONFIG:
        paths = [DEFAULT_CONFIG] + paths
    cfg: dict = {}
    for p in paths:
        with open(p) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    # derived values
    prof = cfg["demand"]["hourly_profile"]
    m = sum(prof) / len(prof)
    cfg["demand"]["hourly_profile"] = [p / m for p in prof]
    cfg["mdp"]["gamma"] = 2.0 ** (-1.0 / cfg["mdp"]["gamma_half_life_min"])
    return cfg


def station_capacity(n_amb: int, n_stations: int, extra: int) -> int:
    return int(math.ceil(n_amb / n_stations)) + int(extra)


def apply_traffic_scale(cfg: dict, scale: float) -> dict:
    """Scale how strongly congestion slows traffic, for the sensitivity analysis.

    alpha' = 1 - scale * (1 - alpha), clipped to [0.15, 1].
    scale 0 = no congestion at any hour, 1 = the configured profile,
    0.5 = slowdowns half as strong, 1.5 = slowdowns 50% stronger.
    """
    out = copy.deepcopy(cfg)
    for c, prof in out["roads"]["alpha"].items():
        out["roads"]["alpha"][c] = [min(1.0, max(0.15, 1.0 - scale * (1.0 - a))) for a in prof]
    out["roads"]["traffic_scale"] = float(scale)
    return out
