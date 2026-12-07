"""Stage 8: evaluate trained policies on held-out test days and scenarios.

    python scripts/evaluate.py --data data/synthetic --out runs/eval \
        --policy DQN=runs/dqn_s0/best.pt PPO=runs/ppo_s0/best.pt \
        --scenarios normal high_closure surge reduced_fleet --days 30 --log-days 0

Every policy sees exactly the same test days (common random numbers).
`--policy RULE=rule` runs the simulator-test rule (not a reported baseline).
Outputs: per_day.csv, summary.csv (mean and 95% CI), paired.csv (paired
differences between the first two policies), and event logs for the animation.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from ems.config import load_config  # noqa: E402
from ems.env import EMSEnv  # noqa: E402
from ems.runner import load_checkpoint, load_world, policy_fn, run_day, write_json  # noqa: E402

METRICS = ["mean_rt_all", "p90_rt_all", "mean_rt_p1", "p90_rt_p1", "mean_rt_p2", "p90_rt_p2",
           "within_target_all", "within_target_p1", "within_target_p2", "queued_calls", "reloc_km", "zone_gap_min",
           "share_dispatch_nearest", "share_redeploy_home", "share_redeploy_nearest", "n_redirects"]


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return float(np.mean(x)) if len(x) else np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--config", nargs="*", default=[])
    ap.add_argument("--policy", nargs="+", required=True, help="NAME=checkpoint.pt or NAME=rule")
    ap.add_argument("--scenarios", nargs="+", default=["normal", "high_closure", "surge", "reduced_fleet"])
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--log-days", type=int, nargs="*", default=[0], help="test-day indices to save event logs for")
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--traffic-scale", type=float, default=1.0,
                    help="sensitivity analysis: 0 = no congestion, 1 = configured profile, 1.5 = 50%% stronger slowdowns")
    a = ap.parse_args()

    cfg = load_config(a.config)
    net, router = load_world(a.data, cfg, a.traffic_scale)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = cfg["train"]["test_seed_base"]
    rows = []
    for spec in a.policy:
        name, path = spec.split("=", 1)
        for scen in a.scenarios:
            env = EMSEnv(net, router, cfg, scen)
            if path == "rule":
                act = policy_fn(None, env, "rule")
            else:
                algo, agent, _ = load_checkpoint(path, env)
                act = policy_fn(agent, env, algo)
            for d in range(a.days):
                log = d in a.log_days
                env.log = log
                m = run_day(env, act, base + d)
                rows.append({"policy": name, "scenario": scen, "traffic_scale": a.traffic_scale, "day": d, **m})
                if log:
                    write_json(out / f"eventlog_{name}_{scen}_day{d}.json",
                               {"policy": name, "scenario": scen, "day": d, "seed": base + d,
                                "metrics": m, **env.sim.event_log()})
            sel = [r for r in rows if r["policy"] == name and r["scenario"] == scen]
            print(f"{name:>6} {scen:>14}: mean RT {np.nanmean([r['mean_rt_all'] for r in sel]):6.2f} min, "
                  f"within target {np.nanmean([r['within_target_all'] for r in sel]):.3f}", flush=True)

    keys = list(rows[0])
    with open(out / "per_day.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "scenario", "metric", "mean", "ci95_half_width", "n_days"])
        for name in dict.fromkeys(r["policy"] for r in rows):
            for scen in a.scenarios:
                sel = [r for r in rows if r["policy"] == name and r["scenario"] == scen]
                for k in METRICS:
                    m, h = ci95([r[k] for r in sel])
                    w.writerow([name, scen, k, round(m, 4), round(h, 4), len(sel)])

    names = list(dict.fromkeys(r["policy"] for r in rows))
    if len(names) >= 2:
        p, q = names[0], names[1]
        with open(out / "paired.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scenario", "metric", f"mean_{p}_minus_{q}", "ci95_half_width", "paired_t_p_value"])
            for scen in a.scenarios:
                A = {r["day"]: r for r in rows if r["policy"] == p and r["scenario"] == scen}
                B = {r["day"]: r for r in rows if r["policy"] == q and r["scenario"] == scen}
                for k in METRICS:
                    diff = np.array([A[d][k] - B[d][k] for d in A if d in B], float)
                    diff = diff[~np.isnan(diff)]
                    m, h = ci95(diff)
                    pv = stats.ttest_1samp(diff, 0.0).pvalue if len(diff) > 1 and diff.std() > 0 else np.nan
                    w.writerow([scen, k, round(m, 4), round(h, 4), round(float(pv), 5)])
    print(f"wrote {out}/per_day.csv, summary.csv" + (", paired.csv" if len(names) >= 2 else ""))


if __name__ == "__main__":
    main()
