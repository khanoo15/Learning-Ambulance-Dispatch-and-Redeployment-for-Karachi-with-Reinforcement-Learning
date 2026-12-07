"""Stages 6-7: train Masked Double DQN or Masked PPO (and Rainbow-lite variants).

    python scripts/train.py --algo dqn --data data/synthetic --out runs/dqn_s0 --seed 0
    python scripts/train.py --algo ppo --data data/synthetic --out runs/ppo_s0 --seed 0
    # Rainbow-lite ablation (Double DQN is always on):
    python scripts/train.py --algo dqn --dueling --out runs/dqn_duel_s0
    python scripts/train.py --algo dqn --per     --out runs/dqn_per_s0
    python scripts/train.py --algo dqn --n-step 3 --out runs/dqn_n3_s0
    python scripts/train.py --algo dqn --dueling --per --n-step 3 --out runs/dqn_rainbowlite_s0
    # add --tensorboard to also write TensorBoard logs to <out>/tb

Training days, validation days and test days use separate seed ranges.
Outputs:
  train_log.csv  one row per training day: performance, action behaviour, and
                 algorithm diagnostics averaged over that day's updates
  val_log.csv    greedy policy on validation days, every val_every_days
  best.pt        best validation mean response time;  last.pt
"""
import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ems.config import load_config  # noqa: E402
from ems.diagnostics import ACTION_KEYS, ActionStats  # noqa: E402
from ems.env import EMSEnv  # noqa: E402
from ems.runner import load_world, make_agent, policy_fn, run_day, save_checkpoint  # noqa: E402

ALGO_KEYS = {
    "dqn": ["td_loss", "mean_q", "mean_abs_td", "grad_norm"],
    "ppo": ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "explained_var", "grad_norm"],
}


def validate(env, agent, algo, cfg, n_days):
    act = policy_fn(agent, env, algo)
    base = cfg["train"]["val_seed_base"]
    ms = [run_day(env, act, base + i) for i in range(n_days)]
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return round(float(x), nd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--config", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--dueling", action="store_true")
    ap.add_argument("--per", action="store_true")
    ap.add_argument("--n-step", type=int, default=None)
    ap.add_argument("--tensorboard", action="store_true", help="also write TensorBoard logs to <out>/tb")
    a = ap.parse_args()

    ov = {"dqn": {}}
    if a.dueling:
        ov["dqn"]["dueling"] = True
    if a.per:
        ov["dqn"]["per"] = True
    if a.n_step:
        ov["dqn"]["n_step"] = a.n_step
    if a.days:
        ov["train"] = {"days": a.days}
    cfg = load_config(a.config, ov)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(int(os.environ.get("EMS_THREADS", "1")))

    net, router = load_world(a.data, cfg)
    env = EMSEnv(net, router, cfg, "normal")
    val_env = EMSEnv(net, router, cfg, "normal")
    agent = make_agent(a.algo, env, cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = None
    if a.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(out / "tb"))

    tc = cfg["train"]
    algo_keys = ALGO_KEYS[a.algo]
    cols = (["day", "steps", "return", "mean_rt_all", "within_target_all", "queued_calls", "epsilon", "seconds"]
            + ACTION_KEYS + ["n_updates"] + algo_keys)
    tlog = open(out / "train_log.csv", "w", newline="")
    vlog = open(out / "val_log.csv", "w", newline="")
    tw, vw = csv.writer(tlog), None
    tw.writerow(cols)
    best = np.inf
    last_diag = {k: float("nan") for k in algo_keys}   # most recent day that had updates
    seed_base = tc["train_seed_base"] + 100000 * a.seed
    t_start = time.time()
    for day in range(tc["days"]):
        t0 = time.time()
        obs, info = env.reset(seed_base + day)
        ret = 0.0
        stats = ActionStats()
        upd = {k: [] for k in algo_keys}
        while True:
            ty, mask = info["type"], info["mask"]
            if a.algo == "dqn":
                act = agent.act(obs, ty, mask)
                stats.record(env, act)
                obs2, r, done, info2 = env.step(act)
                terminal = bool(info2.get("terminal_no_state", False))
                agent.observe(obs, ty, act, r, info2["dt"], obs2, info2["type"], info2["mask"], done, terminal)
                st = agent.update()
            else:
                act, logp, v = agent.act(obs, ty, mask)
                stats.record(env, act)
                obs2, r, done, info2 = env.step(act)
                boot = 0.0
                if done and not info2.get("terminal_no_state", False):
                    boot = agent.value(obs2, info2["type"], info2["mask"])
                agent.store(obs, ty, mask, act, logp, v, r, info2["dt"], done, boot)
                st = None
                if agent.ready():
                    lv = 0.0 if done else agent.value(obs2, info2["type"], info2["mask"])
                    st = agent.update(lv)
            if st is not None:
                for k in algo_keys:
                    upd[k].append(st[k])
            ret += r
            obs, info = obs2, info2
            if done:
                break

        m = info["metrics"]
        acts = stats.summary()
        diag = {k: (float(np.mean(v)) if v else float("nan")) for k, v in upd.items()}
        n_upd = len(upd[algo_keys[0]])
        if n_upd:
            last_diag = diag
        eps = agent.epsilon() if a.algo == "dqn" else float("nan")
        row = {"day": day, "steps": agent.steps, "return": ret, "mean_rt_all": m["mean_rt_all"],
               "within_target_all": m["within_target_all"], "queued_calls": m["queued_calls"],
               "epsilon": eps, "seconds": time.time() - t0, **acts, "n_updates": n_upd, **diag}
        tw.writerow([fmt(row[c]) if isinstance(row[c], float) else row[c] for c in cols])
        tlog.flush()
        if tb is not None:
            for k in ["return", "mean_rt_all", "within_target_all", "queued_calls"]:
                tb.add_scalar(f"train/{k}", row[k], day)
            for k in ["share_dispatch_nearest", "share_redeploy_home", "share_redeploy_nearest", "n_redirects"]:
                if not (isinstance(row[k], float) and math.isnan(row[k])):
                    tb.add_scalar(f"actions/{k}", row[k], day)
            for k in algo_keys:
                if not math.isnan(diag[k]):
                    tb.add_scalar(f"{a.algo}/{k}", diag[k], day)
            if a.algo == "dqn":
                tb.add_scalar("dqn/epsilon", eps, day)

        if (day + 1) % tc["val_every_days"] == 0 or day + 1 == tc["days"]:
            vm = validate(val_env, agent, a.algo, cfg, tc["val_days"])
            if vw is None:
                vw = csv.writer(vlog)
                vw.writerow(["day"] + list(vm))
            vw.writerow([day + 1] + [fmt(v) for v in vm.values()])
            vlog.flush()
            if tb is not None:
                for k, v in vm.items():
                    if not math.isnan(v):
                        tb.add_scalar(f"val/{k}", v, day + 1)
            if vm["mean_rt_all"] < best:
                best = vm["mean_rt_all"]
                save_checkpoint(out / "best.pt", a.algo, agent, cfg, {"day": day + 1, "val": vm})
            ld = last_diag
            extra = (f"TD loss {ld['td_loss']:.3f}  mean Q {ld['mean_q']:.2f}  eps {eps:.2f}" if a.algo == "dqn"
                     else f"KL {ld['approx_kl']:.4f}  clip {ld['clip_frac']:.2f}  "
                          f"entropy {ld['entropy']:.2f}  expl.var {ld['explained_var']:.2f}")
            print(f"[{a.algo}] day {day + 1}/{tc['days']}  train RT {m['mean_rt_all']:.2f}  "
                  f"val RT {vm['mean_rt_all']:.2f}  val within-target {vm['within_target_all']:.3f}  "
                  f"val nearest-dispatch {vm['share_dispatch_nearest']:.2f}  {extra}  "
                  f"elapsed {time.time() - t_start:.0f}s", flush=True)
    save_checkpoint(out / "last.pt", a.algo, agent, cfg, {"day": tc["days"]})
    tlog.close()
    vlog.close()
    if tb is not None:
        tb.close()


if __name__ == "__main__":
    main()
