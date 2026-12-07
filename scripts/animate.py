"""Stage 9: graphical test simulation from an evaluation event log.

    python scripts/animate.py --log runs/eval/eventlog_DQN_normal_day0.json \
        --data data/synthetic --html runs/viz/dqn_day0.html --video runs/viz/dqn_morning.mp4 \
        --start 07:00 --end 10:00

Or run a policy directly on one test day and animate it:

    python scripts/animate.py --policy runs/dqn_s0/best.pt --scenario normal --day 0 \
        --data data/synthetic --html runs/viz/dqn_day0.html
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ems.config import load_config  # noqa: E402
from ems.env import EMSEnv  # noqa: E402
from ems.network import NetworkData  # noqa: E402
from ems.runner import load_checkpoint, load_world, policy_fn, run_day  # noqa: E402
from ems.viz import build_payload, write_html, write_video  # noqa: E402


def hhmm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--config", nargs="*", default=[])
    ap.add_argument("--log", help="event log JSON written by evaluate.py")
    ap.add_argument("--policy", help="checkpoint .pt, or 'rule', to simulate one day now")
    ap.add_argument("--scenario", default="normal")
    ap.add_argument("--day", type=int, default=0, help="test-day index")
    ap.add_argument("--html", default=None)
    ap.add_argument("--video", default=None, help=".mp4 or .gif")
    ap.add_argument("--start", default="07:00")
    ap.add_argument("--end", default="10:00")
    ap.add_argument("--step", type=float, default=1.0, help="simulated minutes per video frame")
    a = ap.parse_args()
    cfg = load_config(a.config)

    if a.log:
        log = json.loads(Path(a.log).read_text())
        net = NetworkData.load(a.data)
        name = log.get("policy", "policy")
        scen = log.get("scenario", "")
    else:
        net, router = load_world(a.data, cfg)
        env = EMSEnv(net, router, cfg, a.scenario, log=True)
        if a.policy == "rule":
            act, name = policy_fn(None, env, "rule"), "RULE"
        else:
            algo, agent, _ = load_checkpoint(a.policy, env)
            act, name = policy_fn(agent, env, algo), algo.upper()
        m = run_day(env, act, cfg["train"]["test_seed_base"] + a.day)
        log = {"metrics": m, **env.sim.event_log()}
        scen = a.scenario
    m = log.get("metrics", {})
    title = f"Karachi EMS simulation: {name}"
    sub = (f"Scenario: {scen}. Day mean response time {m.get('mean_rt_all', float('nan')):.1f} min, "
           f"{100 * m.get('within_target_all', float('nan')):.0f}% within target.") if m else ""
    payload = build_payload(log, net, title)
    if a.html:
        write_html(payload, a.html, sub)
        print("wrote", a.html)
    if a.video:
        write_video(payload, a.video, hhmm(a.start), hhmm(a.end), a.step)
        print("wrote", a.video)
    if not a.html and not a.video:
        print("nothing to write: pass --html and/or --video")


if __name__ == "__main__":
    main()
