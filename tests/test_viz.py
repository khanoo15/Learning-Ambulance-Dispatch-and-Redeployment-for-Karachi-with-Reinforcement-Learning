"""Animation checks (Stage 9): the replay puts each ambulance where the event log says."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ems.config import load_config  # noqa: E402
from ems.env import EMSEnv  # noqa: E402
from ems.network import Router, build_synthetic  # noqa: E402
from ems.viz import amb_state, build_payload, write_html  # noqa: E402


def test_replay_matches_event_log(tmp_path):
    cfg = load_config()
    net = build_synthetic(cfg)
    r = Router(net, cfg)
    env = EMSEnv(net, r, cfg, "high_closure", log=True)
    obs, info = env.reset(4)
    done = False
    while not done:
        obs, _, done, info = env.step(env.rule_action())
    log = env.sim.event_log()
    pay = build_payload(log, net, "test")
    checked = 0
    for c in log["calls"]:
        if c["t_scene"] is None or c["t_scene"] == c["t_dispatch"]:
            continue
        a = pay["ambs"][c["amb"]]
        la, lo, s = amb_state(a, c["t_scene"] + 0.01)        # just after arrival: on scene, at the call
        assert abs(la - net.node_lat[c["node"]]) < 1e-4 and abs(lo - net.node_lon[c["node"]]) < 1e-4
        assert s == 3                                          # on_scene
        la0, lo0, s0 = amb_state(a, c["t_dispatch"] + 0.01)  # just after dispatch: heading to scene
        assert s0 == 2
        checked += 1
    assert checked > 50
    out = tmp_path / "a.html"
    write_html(pay, out)
    assert out.stat().st_size > 100_000 and "__DATA__" not in out.read_text()
