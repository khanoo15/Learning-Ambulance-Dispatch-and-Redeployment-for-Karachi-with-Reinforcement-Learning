"""Automated experiment: pilot -> budget -> tuning -> confirmation -> final runs
-> evaluation -> animation -> report.

    python scripts/pipeline.py --data data/synthetic --out runs/pipeline
    python scripts/pipeline.py --data data/karachi --config config/karachi.yaml --out runs/karachi
    python scripts/pipeline.py ... --quick                 # tiny settings, checks the whole chain in minutes

Stages (all run by default; pick some with --stages):
  pilot     long run per method (default hyperparameters) to see where learning flattens
  budget    training budget = latest plateau day x (1 + margin), rounded
  tune      random search, the same number of configs for both methods, shorter runs, seed 0
  confirm   top-k configs per method re-run with more seeds; the winner is chosen on validation days
  final     tuned settings, full budget, several seeds; plus the Rainbow-lite ablation
  evaluate  every final checkpoint on the held-out test days and scenarios; results aggregated over seeds
  sensitivity  the final DQN/PPO checkpoints re-evaluated under weaker/stronger congestion profiles
            (no retraining): do the response times and the DQN-vs-PPO ordering depend on the
            assumed traffic multipliers?
  animate   interactive map and video of test day 0 for the best final seed of each method
  report    REPORT.md with every decision the pipeline made, plus plots

The pipeline is resumable: finished training/evaluation jobs leave a DONE marker and
are skipped, and decisions are stored in <out>/state.json. Re-run the same command
after an interruption. Test days are never used for any decision.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ems.config import load_config  # noqa: E402
from ems.runner import load_world  # noqa: E402

PY = sys.executable
STAGES = ["pilot", "budget", "tune", "confirm", "final", "evaluate", "sensitivity", "animate", "report"]
KEY_METRICS = ["mean_rt_all", "p90_rt_all", "mean_rt_p1", "within_target_p1", "within_target_all",
               "queued_calls", "reloc_km", "zone_gap_min", "share_dispatch_nearest"]


# --------------------------------------------------------------------------- helpers
def plateau_day(val: pd.DataFrame, smooth: int, tol: float):
    """First validation day after which the (smoothed) response time never improves by
    more than `tol` minutes on the best value so far. Returns (day, still_improving)."""
    days = val["day"].to_numpy()
    y = val["mean_rt_all"].rolling(smooth, min_periods=1).mean().to_numpy()
    for i in range(len(y)):
        best = np.nanmin(y[: i + 1])
        later = y[i + 1:]
        if len(later) == 0 or np.all(later >= best - tol):
            return int(days[i]), i >= int(0.9 * (len(y) - 1)) and len(y) > 1
    return int(days[-1]), True


def score_run(run_dir: Path, last_k: int) -> float:
    v = pd.read_csv(run_dir / "val_log.csv")
    return float(v["mean_rt_all"].tail(last_k).mean())


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def md_table(df: pd.DataFrame, floatfmt="{:.3g}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                if math.isnan(v):
                    cells.append("")
                elif float(v).is_integer() and abs(v) >= 1:
                    cells.append(str(int(v)))
                else:
                    cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        with open(a.pipeline_config) as f:
            self.P = yaml.safe_load(f)
        if a.quick:
            with open(ROOT / "config" / "pipeline_quick.yaml") as f:
                self.P = _merge(self.P, yaml.safe_load(f))
        if a.workers:
            self.P["workers"] = a.workers
        self.user_configs = [str(Path(c).resolve()) for c in (a.config or [])]
        self.cfg = load_config(self.user_configs)
        self.state_path = self.out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.logf = open(self.out / "pipeline.log", "a")
        with open(self.out / "pipeline_config_used.yaml", "w") as f:
            yaml.safe_dump(self.P, f, sort_keys=False)

    # ----------------------------------------------------------------- utils
    def log(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def save(self):
        self.state_path.write_text(json.dumps(self.state, indent=1))

    def need(self, key, stage):
        if key not in self.state:
            sys.exit(f"Stage '{stage}' needs '{key}' from an earlier stage; run that stage first.")
        return self.state[key]

    def _run(self, spec):
        d = Path(spec["out"])
        if (d / "DONE").exists():
            return spec, "skipped", 0.0
        d.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, EMS_THREADS="1", PYTHONUNBUFFERED="1")
        t0 = time.time()
        with open(d / "console.out", "w") as fo:
            rc = subprocess.run(spec["cmd"], cwd=ROOT, stdout=fo, stderr=subprocess.STDOUT, env=env).returncode
        if rc != 0:
            return spec, f"FAILED (exit {rc}, see {d / 'console.out'})", time.time() - t0
        (d / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        return spec, "done", time.time() - t0

    def run_jobs(self, specs, label):
        todo = [s for s in specs if not (Path(s["out"]) / "DONE").exists()]
        self.log(f"{label}: {len(specs)} jobs ({len(specs) - len(todo)} already done), "
                 f"{self.P['workers']} in parallel")
        failed = []
        with ThreadPoolExecutor(max_workers=self.P["workers"]) as ex:
            futs = [ex.submit(self._run, s) for s in specs]
            k = 0
            for f in as_completed(futs):
                spec, status, sec = f.result()
                if status != "skipped":
                    k += 1
                    self.log(f"  [{k}/{len(todo)}] {spec['name']}: {status} ({sec / 60:.1f} min)")
                if status.startswith("FAILED"):
                    failed.append(spec["name"])
        if failed:
            sys.exit(f"{label}: {len(failed)} job(s) failed: {', '.join(failed)}. Fix and re-run; finished jobs are kept.")

    def train_spec(self, name, algo, out, overrides, seed):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        job = out / "job.yaml"
        with open(job, "w") as f:
            yaml.safe_dump(overrides, f, sort_keys=False)
        cmd = [PY, "scripts/train.py", "--algo", algo, "--data", self.a.data, "--out", str(out),
               "--seed", str(seed), "--config", *self.user_configs, str(job)]
        return {"name": name, "out": str(out), "cmd": cmd}

    def warm_matrices(self, stages):
        """Build travel-time matrices once here, so parallel jobs only read them."""
        scales = [1.0]
        sens = self.P.get("sensitivity", {})
        if "sensitivity" in stages and sens.get("enabled", True):
            scales += [float(x) for x in sens["traffic_scales"] if float(x) != 1.0]
        for sc in scales:
            load_world(self.a.data, self.cfg, sc)

    # ----------------------------------------------------------------- stages
    def stage_pilot(self):
        p = self.P["pilot"]
        specs = [self.train_spec(f"pilot_{m}", m, self.out / "pilot" / m,
                                 {"train": {"days": p["days"], "val_every_days": p["val_every_days"],
                                            "val_days": p["val_days"]}}, p["seed"])
                 for m in self.P["methods"]]
        self.run_jobs(specs, "Stage A, pilot")

    def stage_budget(self):
        if self.a.budget:
            self.state["budget"] = {"days": int(self.a.budget), "source": "set by --budget"}
            self.log(f"Stage B, budget: {self.a.budget} days (set by --budget)")
            self.save()
            return
        b = self.P["budget"]
        per = {}
        for m in self.P["methods"]:
            val = pd.read_csv(self.out / "pilot" / m / "val_log.csv")
            d, still = plateau_day(val, b["smooth_checks"], b["tolerance_min"])
            per[m] = {"plateau_day": d, "still_improving": bool(still),
                      "best_val_rt": float(val["mean_rt_all"].min())}
            self.log(f"Stage B, budget: {m} flattens at day {d}" + (" (still improving at the end of the pilot)" if still else ""))
        latest = max(v["plateau_day"] for v in per.values())
        days = int(math.ceil(latest * (1 + b["margin"]) / b["round_to"]) * b["round_to"])
        warn = None
        if any(v["still_improving"] for v in per.values()):
            days = max(days, int(self.P["pilot"]["days"]))
            warn = ("At least one method was still improving at the end of the pilot, so the budget is at least the "
                    "pilot length. Consider a longer pilot.")
            self.log("  WARNING: " + warn)
        days = int(min(max(days, b["min_days"]), b["max_days"]))
        self.state["budget"] = {"days": days, "per_method": per, "warning": warn, "source": "pilot"}
        self.log(f"  training budget: {days} days")
        self.save()

    def _space_defaults(self, m):
        return {k: self.cfg[m][k] for k in self.P["tuning"]["space"][m]}

    def _sample_configs(self, m):
        t = self.P["tuning"]
        space = t["space"][m]
        keys = list(space)
        grid = list(itertools.product(*[space[k] for k in keys]))
        rng = random.Random(t["sampler_seed"] + (0 if m == "dqn" else 1))
        rng.shuffle(grid)
        default = self._space_defaults(m)
        configs = [default]
        for g in grid:
            c = dict(zip(keys, g))
            if c != default:
                configs.append(c)
            if len(configs) >= t["n_configs"]:
                break
        return configs

    def _tune_days(self):
        t = self.P["tuning"]
        budget = self.need("budget", "tune")["days"]
        days = max(int(round(budget * t["days_fraction"])), t["checks"])
        return days, max(1, days // t["checks"])

    def _tune_overrides(self, m, params, days, every, val_days):
        return {"train": {"days": days, "val_every_days": every, "val_days": val_days}, m: dict(params)}

    def stage_tune(self):
        t = self.P["tuning"]
        days, every = self._tune_days()
        configs = {m: self._sample_configs(m) for m in self.P["methods"]}
        self.state["tuning"] = {"days": days, "val_every_days": every, "configs": configs}
        self.save()
        specs = []
        for m, cs in configs.items():
            for i, c in enumerate(cs):
                specs.append(self.train_spec(f"tune_{m}_c{i:02d}", m, self.out / "tune" / m / f"c{i:02d}_s0",
                                             self._tune_overrides(m, c, days, every, t["val_days"]), 0))
        self.run_jobs(specs, f"Stage C, tuning ({days} days per run)")
        rows = []
        for m, cs in configs.items():
            for i, c in enumerate(cs):
                rows.append({"method": m, "config": f"c{i:02d}", **c,
                             "val_score": score_run(self.out / "tune" / m / f"c{i:02d}_s0", t["score_last_checks"])})
        keys = [k for m in configs for k in self.P["tuning"]["space"][m]]
        keys = list(dict.fromkeys(keys))
        res = pd.DataFrame(rows)[["method", "config", *keys, "val_score"]].sort_values(["method", "val_score"])
        res.to_csv(self.out / "tuning_results.csv", index=False)
        for m in configs:
            top = res[res.method == m].iloc[0]
            self.log(f"  {m}: best tuning config {top['config']} (validation score {top['val_score']:.2f} min)")

    def stage_confirm(self):
        t, c = self.P["tuning"], self.P["confirm"]
        tune = self.need("tuning", "confirm")
        res = pd.read_csv(self.out / "tuning_results.csv")
        days, every = tune["days"], tune["val_every_days"]
        specs, plan = [], {}
        for m in self.P["methods"]:
            top = res[res.method == m].head(c["top_k"])["config"].tolist()
            plan[m] = top
            for cid in top:
                params = tune["configs"][m][int(cid[1:])]
                for s in c["seeds"]:
                    specs.append(self.train_spec(f"confirm_{m}_{cid}_s{s}", m, self.out / "tune" / m / f"{cid}_s{s}",
                                                 self._tune_overrides(m, params, days, every, t["val_days"]), s))
        self.run_jobs(specs, "Stage D, confirmation")
        rows, chosen = [], {}
        for m, top in plan.items():
            for cid in top:
                sc = [score_run(self.out / "tune" / m / f"{cid}_s{s}", t["score_last_checks"]) for s in c["seeds"]]
                mean, h = ci95(sc)
                rows.append({"method": m, "config": cid, **tune["configs"][m][int(cid[1:])],
                             "seeds": len(sc), "val_score_mean": mean, "ci95": h})
        keys = list(dict.fromkeys(k for m in plan for k in self.P["tuning"]["space"][m]))
        conf = pd.DataFrame(rows)[["method", "config", *keys, "seeds", "val_score_mean", "ci95"]] \
            .sort_values(["method", "val_score_mean"])
        conf.to_csv(self.out / "confirm_results.csv", index=False)
        for m in plan:
            best = conf[conf.method == m].iloc[0]["config"]
            chosen[m] = {"config": best, "params": tune["configs"][m][int(best[1:])]}
            self.log(f"  {m}: chosen {best} {chosen[m]['params']}")
        self.state["chosen"] = chosen
        self.save()
        budget = self.state["budget"]["days"]
        out = {"train": {"days": budget}}
        for m, v in chosen.items():
            out[m] = v["params"]
        with open(self.out / "chosen.yaml", "w") as f:
            f.write("# Tuned settings chosen by scripts/pipeline.py (validation days only).\n"
                    "# Use with: --config <your configs> " + str(self.out / "chosen.yaml") + "\n")
            yaml.safe_dump(out, f, sort_keys=False)

    def _final_runs(self):
        """(run name, algo, overrides-for-that-algo, seed, group) for every final run."""
        f = self.P["final"]
        chosen = self.need("chosen", "final")
        runs = []
        for m in self.P["methods"]:
            for s in f["seeds"]:
                runs.append((f"{m}_s{s}", m, chosen[m]["params"], s, m))
        if f.get("ablation") and "dqn" in chosen:
            for v, flags in f["ablation_variants"].items():
                for s in f["seeds"]:
                    runs.append((f"dqn_{v}_s{s}", "dqn", {**chosen["dqn"]["params"], **flags}, s, f"dqn_{v}"))
        return runs

    def stage_final(self):
        f = self.P["final"]
        budget = self.need("budget", "final")["days"]
        specs = [self.train_spec(name, algo, self.out / "final" / name,
                                 {"train": {"days": budget, "val_every_days": f["val_every_days"],
                                            "val_days": f["val_days"]}, algo: params}, seed)
                 for name, algo, params, seed, _ in self._final_runs()]
        self.run_jobs(specs, f"Stage E, final runs ({budget} days each)")

    def stage_evaluate(self):
        e = self.P["evaluation"]
        specs = []
        for name, algo, _, seed, group in self._final_runs():
            scen = e["scenarios"] if group in self.P["methods"] else e["ablation_scenarios"]
            out = self.out / "eval" / name
            cmd = [PY, "scripts/evaluate.py", "--data", self.a.data, "--out", str(out),
                   "--policy", f"{name}={self.out / 'final' / name / 'best.pt'}",
                   "--scenarios", *scen, "--days", str(e["days"]), "--log-days", "0"]
            if self.user_configs:
                cmd[2:2] = ["--config", *self.user_configs]
            specs.append({"name": f"eval_{name}", "out": str(out), "cmd": cmd})
        self.run_jobs(specs, f"Stage F, evaluation ({e['days']} test days)")

        frames = []
        for name, algo, _, seed, group in self._final_runs():
            df = pd.read_csv(self.out / "eval" / name / "per_day.csv")
            df["group"], df["seed"] = group, seed
            frames.append(df)
        allp = pd.concat(frames, ignore_index=True)
        allp.to_csv(self.out / "eval_per_day_all.csv", index=False)

        rows = []
        for (g, sc), d in allp.groupby(["group", "scenario"]):
            for k in KEY_METRICS:
                per_seed = d.groupby("seed")[k].mean()
                m_seed, h_seed = ci95(per_seed.values)
                m_day, h_day = ci95(d.groupby("day")[k].mean().values)
                rows.append({"group": g, "scenario": sc, "metric": k, "mean": m_day,
                             "ci95_over_days": h_day, "ci95_over_seeds": h_seed, "n_seeds": len(per_seed)})
        summ = pd.DataFrame(rows)
        summ.to_csv(self.out / "final_summary.csv", index=False)

        if {"dqn", "ppo"} <= set(self.P["methods"]):
            prow = []
            for sc in e["scenarios"]:
                A = allp[(allp.group == "dqn") & (allp.scenario == sc)].groupby("day")
                B = allp[(allp.group == "ppo") & (allp.scenario == sc)].groupby("day")
                for k in KEY_METRICS:
                    a_, b_ = A[k].mean(), B[k].mean()
                    diff = (a_ - b_).dropna().values
                    m, h = ci95(diff)
                    pv = stats.ttest_1samp(diff, 0).pvalue if len(diff) > 1 and diff.std() > 0 else float("nan")
                    prow.append({"scenario": sc, "metric": k, "dqn_minus_ppo": m, "ci95": h, "p_value": pv})
            pd.DataFrame(prow).to_csv(self.out / "final_paired_dqn_vs_ppo.csv", index=False)
        self.log("  wrote final_summary.csv, final_paired_dqn_vs_ppo.csv, eval_per_day_all.csv")

    def stage_sensitivity(self):
        sens = self.P.get("sensitivity", {})
        if not sens.get("enabled", True):
            return
        scales = [float(x) for x in sens["traffic_scales"] if float(x) != 1.0]
        scen = sens.get("scenario", "normal")
        main = [r for r in self._final_runs() if r[4] in self.P["methods"]]
        specs = []
        for name, algo, _, seed, group in main:
            for sc in scales:
                out = self.out / "sensitivity" / f"{name}_traffic{sc:g}"
                cmd = [PY, "scripts/evaluate.py", "--data", self.a.data, "--out", str(out),
                       "--policy", f"{name}={self.out / 'final' / name / 'best.pt'}",
                       "--scenarios", scen, "--days", str(sens["days"]), "--log-days", "--traffic-scale", f"{sc:g}"]
                if self.user_configs:
                    cmd[2:2] = ["--config", *self.user_configs]
                specs.append({"name": f"sens_{name}_x{sc:g}", "out": str(out), "cmd": cmd})
        self.run_jobs(specs, f"Stage F2, traffic sensitivity (scales {scales}, {sens['days']} days)")

        frames = []
        base = self.out / "eval_per_day_all.csv"
        if base.exists():                                  # scale 1.0 = the evaluate stage's results
            b = pd.read_csv(base)
            b = b[(b.scenario == scen) & (b.group.isin(self.P["methods"])) & (b.day < sens["days"])].copy()
            b["traffic_scale"] = 1.0
            frames.append(b)
        for name, algo, _, seed, group in main:
            for sc in scales:
                df = pd.read_csv(self.out / "sensitivity" / f"{name}_traffic{sc:g}" / "per_day.csv")
                df["group"], df["seed"], df["traffic_scale"] = group, seed, sc
                frames.append(df)
        allp = pd.concat(frames, ignore_index=True)
        allp.to_csv(self.out / "sensitivity_per_day.csv", index=False)
        rows, prow = [], []
        for (g, sc), d in allp.groupby(["group", "traffic_scale"]):
            for k in KEY_METRICS:
                m_day, h_day = ci95(d.groupby("day")[k].mean().values)
                _, h_seed = ci95(d.groupby("seed")[k].mean().values)
                rows.append({"group": g, "traffic_scale": sc, "metric": k, "mean": m_day,
                             "ci95_over_days": h_day, "ci95_over_seeds": h_seed})
        summ = pd.DataFrame(rows)
        summ.to_csv(self.out / "sensitivity_summary.csv", index=False)
        if {"dqn", "ppo"} <= set(self.P["methods"]):
            for sc, d in allp.groupby("traffic_scale"):
                A = d[d.group == "dqn"].groupby("day")
                B = d[d.group == "ppo"].groupby("day")
                for k in ["mean_rt_all", "within_target_all", "within_target_p1"]:
                    diff = (A[k].mean() - B[k].mean()).dropna().values
                    m, h = ci95(diff)
                    pv = stats.ttest_1samp(diff, 0).pvalue if len(diff) > 1 and diff.std() > 0 else float("nan")
                    prow.append({"traffic_scale": sc, "metric": k, "dqn_minus_ppo": m, "ci95": h, "p_value": pv})
            pd.DataFrame(prow).to_csv(self.out / "sensitivity_paired_dqn_vs_ppo.csv", index=False)
        self._sensitivity_plot(summ)
        self.log("  wrote sensitivity_summary.csv, sensitivity_paired_dqn_vs_ppo.csv, sensitivity.png")

    def _sensitivity_plot(self, summ):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, (k, title) in zip(axes, [("mean_rt_all", "Mean response time (min)"),
                                         ("p90_rt_all", "90th-percentile response time (min)"),
                                         ("within_target_p1", "Urgent calls within 8 min")]):
            for g, d in summ[summ.metric == k].groupby("group"):
                d = d.sort_values("traffic_scale")
                ax.errorbar(d["traffic_scale"], d["mean"], yerr=d["ci95_over_days"], marker="o", capsize=3,
                            label=g.upper())
            ax.axvline(1.0, color="grey", ls=":", lw=1)
            ax.set_xlabel("congestion strength (1 = assumed profile)")
            ax.set_title(title)
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(self.out / "sensitivity.png", dpi=120)
        plt.close(fig)

    def _best_seed(self, group):
        best, best_v = None, float("inf")
        for name, _, _, seed, g in self._final_runs():
            if g != group:
                continue
            v = pd.read_csv(self.out / "final" / name / "val_log.csv")["mean_rt_all"].min()
            if v < best_v:
                best, best_v = name, v
        return best

    def stage_animate(self):
        an = self.P["animation"]
        if not an.get("enabled", True):
            return
        specs = []
        for m in self.P["methods"]:
            name = self._best_seed(m)
            log = self.out / "eval" / name / f"eventlog_{name}_normal_day0.json"
            if not log.exists():
                self.log(f"  no event log for {name}; run the evaluate stage first")
                continue
            vdir = self.out / "viz"
            cmd = [PY, "scripts/animate.py", "--data", self.a.data, "--log", str(log),
                   "--html", str(vdir / f"{m}_{name}_normal_day0.html"),
                   "--video", str(vdir / f"{m}_{name}_normal_{an['video_window'][0].replace(':', '')}"
                                         f"-{an['video_window'][1].replace(':', '')}.gif"),
                   "--start", an["video_window"][0], "--end", an["video_window"][1]]
            if self.user_configs:
                cmd[2:2] = ["--config", *self.user_configs]
            specs.append({"name": f"animate_{m}", "out": str(vdir / f".{m}"), "cmd": cmd})
        self.run_jobs(specs, "Stage G, animation")

    def stage_report(self):
        R = []
        R.append("# Automated experiment report\n")
        R.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Data: `{self.a.data}`. "
                 f"Configs: {', '.join(self.user_configs) or 'default.yaml only'}. "
                 f"Pipeline settings: `pipeline_config_used.yaml`.\n")
        R.append("All decisions below used training and validation days only; the test days were used only in the evaluation stage.\n")
        b = self.state.get("budget")
        if b:
            R.append("## 1. Training budget\n")
            if b.get("source") == "pilot":
                rows = pd.DataFrame([{"method": m, **v} for m, v in b["per_method"].items()])
                R.append(f"Pilot: {self.P['pilot']['days']} days per method, validated every "
                         f"{self.P['pilot']['val_every_days']} days on {self.P['pilot']['val_days']} days. "
                         f"A curve counts as flat once it never improves by more than "
                         f"{self.P['budget']['tolerance_min']} min after that day "
                         f"(rolling mean over {self.P['budget']['smooth_checks']} checks).\n")
                R.append(md_table(rows) + "\n")
                if b.get("warning"):
                    R.append(f"**Warning:** {b['warning']}\n")
                latest = max(v["plateau_day"] for v in b["per_method"].values())
                rule = (f"latest plateau ({latest}) x {1 + self.P['budget']['margin']:.2f}, rounded up to "
                        f"{self.P['budget']['round_to']}, at least the pilot length if a method was still improving, "
                        f"and kept within {self.P['budget']['min_days']}-{self.P['budget']['max_days']}")
                R.append(f"**Budget: {b['days']} days** ({rule}).\n")
                R.append("![pilot curves](pilot_curves.png)\n")
            else:
                R.append(f"**Budget: {b['days']} days** ({b['source']}).\n")
        if (self.out / "tuning_results.csv").exists():
            t = self.state["tuning"]
            R.append("## 2. Hyperparameter tuning\n")
            R.append(f"Random search: {self.P['tuning']['n_configs']} configurations per method (configuration c00 = "
                     f"previous defaults), {t['days']} days each, seed 0. Score = mean validation response time over "
                     f"the last {self.P['tuning']['score_last_checks']} checks (lower is better).\n")
            res = pd.read_csv(self.out / "tuning_results.csv")
            for m in self.P["methods"]:
                R.append(f"### {m.upper()}\n")
                R.append(md_table(res[res.method == m].drop(columns="method").dropna(axis=1, how="all")) + "\n")
        if (self.out / "confirm_results.csv").exists():
            R.append("## 3. Confirmation with more seeds\n")
            conf = pd.read_csv(self.out / "confirm_results.csv")
            R.append(f"Top {self.P['confirm']['top_k']} configurations per method, re-run with seeds "
                     f"{self.P['confirm']['seeds']}; the lowest mean validation score wins.\n")
            for m in self.P["methods"]:
                R.append(f"### {m.upper()}\n")
                R.append(md_table(conf[conf.method == m].drop(columns="method").dropna(axis=1, how="all")) + "\n")
            for m, v in self.state["chosen"].items():
                R.append(f"* **{m.upper()} chosen:** {v['config']} with {v['params']}")
            R.append(f"\nChosen settings are saved in `chosen.yaml`.\n")
        if (self.out / "final_summary.csv").exists():
            R.append("## 4. Final results (test days)\n")
            s = pd.read_csv(self.out / "final_summary.csv")
            e = self.P["evaluation"]
            R.append(f"{len(self.P['final']['seeds'])} seeds per method, {e['days']} test days per scenario. "
                     f"Mean over seeds and days; CI over test days (per-day averages across seeds).\n")
            for k, title in [("mean_rt_all", "Mean response time (min)"), ("p90_rt_all", "90th-percentile response time (min)"),
                             ("within_target_all", "Share within target"), ("within_target_p1", "Urgent calls within 8 min"),
                             ("share_dispatch_nearest", "Share of dispatches sending the nearest ambulance")]:
                sub = s[(s.metric == k) & (s.group.isin(self.P["methods"]))]
                if sub.empty:
                    continue
                tab = sub.assign(v=sub.apply(lambda r: f"{r['mean']:.3g} ± {r['ci95_over_days']:.2g}", axis=1)) \
                         .pivot(index="scenario", columns="group", values="v").reset_index()
                R.append(f"**{title}**\n\n" + md_table(tab) + "\n")
            pp = self.out / "final_paired_dqn_vs_ppo.csv"
            if pp.exists():
                p = pd.read_csv(pp)
                p = p[p.metric.isin(["mean_rt_all", "within_target_all", "within_target_p1"])]
                R.append("**Paired difference, DQN minus PPO** (same test days):\n\n" + md_table(p) + "\n")
            abl = s[(s.metric == "mean_rt_all") & (~s.group.isin([g for g in self.P["methods"] if g != "dqn"]))]
            abl = abl[abl.scenario.isin(e["ablation_scenarios"])]
            if abl.group.nunique() > 1:
                R.append("**Rainbow-lite ablation** (mean response time, min):\n\n" +
                         md_table(abl[["group", "scenario", "mean", "ci95_over_days", "ci95_over_seeds"]]) + "\n")
            R.append("![final learning curves](final_curves.png)\n\n![diagnostics](final_curves_diagnostics.png)\n")
        sp = self.out / "sensitivity_summary.csv"
        if sp.exists():
            sens = self.P["sensitivity"]
            R.append("## 5. Traffic-multiplier sensitivity\n")
            R.append("The trained final policies were re-evaluated, without retraining, with congestion made weaker or "
                     "stronger than the assumed hourly profile: alpha' = 1 - scale x (1 - alpha). Scale 0 = no "
                     "congestion, 1 = the assumed profile, 1.5 = slowdowns 50% stronger. "
                     f"Scenario '{sens.get('scenario', 'normal')}', {sens['days']} test days, all final seeds.\n")
            s2 = pd.read_csv(sp)
            for k, title in [("mean_rt_all", "Mean response time (min)"), ("within_target_p1", "Urgent calls within 8 min")]:
                sub = s2[s2.metric == k]
                tab = sub.assign(v=sub.apply(lambda r: f"{r['mean']:.3g} ± {r['ci95_over_days']:.2g}", axis=1)) \
                         .pivot(index="traffic_scale", columns="group", values="v").reset_index()
                R.append(f"**{title}**\n\n" + md_table(tab) + "\n")
            pp = self.out / "sensitivity_paired_dqn_vs_ppo.csv"
            if pp.exists():
                p = pd.read_csv(pp)
                p = p[p.metric == "mean_rt_all"]
                R.append("**DQN minus PPO, mean response time, at each traffic scale:**\n\n" + md_table(p) + "\n")
                clear = p[p["dqn_minus_ppo"].abs() > p["ci95"]]          # 95% CI excludes zero
                signs = set(np.sign(clear["dqn_minus_ppo"]))
                if clear.empty:
                    msg = ("At no traffic scale is the DQN-vs-PPO difference clear (every 95% CI includes zero), "
                           "so the traffic assumption does not change the conclusion that the two are not distinguishable here.")
                elif len(signs) == 1 and len(clear) == len(p):
                    msg = ("The same method is better at every traffic scale tested, and the difference is clear at each one, "
                           "so the comparison does not depend on the traffic assumption.")
                elif len(signs) == 1:
                    msg = (f"Where the difference is clear (scales {', '.join(f'{x:g}' for x in clear.traffic_scale)}), "
                           "the same method is better; at the other scales the difference is not clear.")
                else:
                    msg = ("**The better method changes across traffic scales, with clear differences in both directions**, "
                           "so the comparison depends on the traffic assumption.")
                R.append(msg + "\n")
            R.append("![sensitivity](sensitivity.png)\n")
        viz = sorted((self.out / "viz").glob("*")) if (self.out / "viz").exists() else []
        viz = [v for v in viz if not v.name.startswith(".")]
        if viz:
            R.append("## 6. Animations\n")
            R.extend(f"* `viz/{v.name}`" for v in viz)
        (self.out / "REPORT.md").write_text("\n".join(R) + "\n")
        self._plots()
        self.log(f"Report: {self.out / 'REPORT.md'}")

    def _plots(self):
        def plot(dirs, out):
            dirs = [str(d) for d in dirs if (Path(d) / "train_log.csv").exists()]
            if dirs:
                subprocess.run([PY, "scripts/plot_training.py", *dirs, "--out", str(out)], cwd=ROOT,
                               stdout=subprocess.DEVNULL)
        plot([self.out / "pilot" / m for m in self.P["methods"]], self.out / "pilot_curves.png")
        if "chosen" in self.state:
            plot([self.out / "final" / f"{m}_s{self.P['final']['seeds'][0]}" for m in self.P["methods"]],
                 self.out / "final_curves.png")


REPLACE_KEYS = {"space", "ablation_variants"}   # replaced wholesale, not merged


def _merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in REPLACE_KEYS:
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--config", nargs="*", default=[], help="problem configs, e.g. config/karachi.yaml")
    ap.add_argument("--pipeline-config", default=str(ROOT / "config" / "pipeline.yaml"))
    ap.add_argument("--out", default="runs/pipeline")
    ap.add_argument("--stages", nargs="*", default=STAGES, choices=STAGES)
    ap.add_argument("--budget", type=int, default=None, help="skip the pilot and use this many training days")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="tiny settings (config/pipeline_quick.yaml) to test the chain")
    a = ap.parse_args()
    a.data = str(Path(a.data).resolve())
    stages = [s for s in STAGES if s in a.stages]
    if a.budget and "pilot" in stages:
        stages.remove("pilot")
    p = Pipeline(a)
    p.warm_matrices(stages)
    t0 = time.time()
    p.log(f"=== pipeline start: stages {', '.join(stages)}; output {p.out}")
    for s in stages:
        getattr(p, f"stage_{s}")()
    p.log(f"=== pipeline finished in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
