"""Pipeline decision logic (no training)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pipeline as P  # noqa: E402


def test_plateau_detection():
    v = pd.DataFrame({"day": [20, 40, 60, 80, 100, 120, 140],
                      "mean_rt_all": [15, 12, 10.5, 10.2, 10.1, 10.15, 10.05]})
    assert P.plateau_day(v, 1, 0.2) == (80, False)
    still = pd.DataFrame({"day": [20, 40, 60, 80, 100], "mean_rt_all": [15, 14, 13, 12, 11]})
    day, improving = P.plateau_day(still, 1, 0.2)
    assert day == 100 and improving


def test_merge_replaces_search_space():
    a = {"tuning": {"n_configs": 14, "space": {"dqn": {"lr": [1, 2]}, "ppo": {"lr": [3]}}}}
    b = {"tuning": {"n_configs": 3, "space": {"dqn": {"lr": [9]}}}}
    m = P._merge(a, b)
    assert m["tuning"]["n_configs"] == 3 and m["tuning"]["space"] == {"dqn": {"lr": [9]}}


def test_sampled_configs_unique_and_start_with_defaults(tmp_path):
    class A:
        out = str(tmp_path)
        pipeline_config = str(ROOT / "config" / "pipeline.yaml")
        quick = False
        workers = None
        config = []
        data = "data/synthetic"
        budget = None
    p = P.Pipeline(A)
    for m in ("dqn", "ppo"):
        cs = p._sample_configs(m)
        assert cs[0] == p._space_defaults(m)
        assert len({tuple(sorted(c.items())) for c in cs}) == len(cs) == p.P["tuning"]["n_configs"]
        assert all(set(c) == set(p.P["tuning"]["space"][m]) for c in cs)
