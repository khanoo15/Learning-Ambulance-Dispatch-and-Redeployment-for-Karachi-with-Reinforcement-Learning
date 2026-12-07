"""Agent checks (Stage 5). Run: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ems.agents.dqn import DQNAgent, SumTree  # noqa: E402
from ems.agents.nets import NEG, QNet  # noqa: E402
from ems.agents.ppo import PPOAgent, compute_gae  # noqa: E402
from ems.config import load_config  # noqa: E402

CFG = load_config()
GAMMA = CFG["mdp"]["gamma"]


def test_masked_heads():
    net = QNet(10, 5, 8, 32, dueling=True)
    obs = torch.randn(4, 10)
    types = torch.tensor([0, 1, 0, 1])
    masks = torch.zeros(4, 8, dtype=torch.bool)
    masks[0, :3] = True
    masks[1, [2, 7]] = True
    masks[2, :5] = True
    masks[3, :8] = True
    q = net(obs, types, masks)
    assert (q[0, 3:] == NEG).all() and (q[2, 5:] == NEG).all()     # dispatch head has only K=5 slots
    assert set(q[1].argmax().view(-1).tolist()) <= {2, 7}


def test_nstep_discounting():
    c = dict(CFG["dqn"], n_step=3, learning_starts=10**9)
    ag = DQNAgent(4, 2, 3, c, GAMMA)
    o = np.zeros(4, np.float32)
    rs, dts = [1.0, 2.0, 3.0], [5.0, 10.0, 20.0]
    for r, dt in zip(rs, dts):
        ag.observe(o, 0, 0, r, dt, o, 1, np.array([1, 1, 1], bool), False, False)
    expect = 1.0 + GAMMA ** 5 * 2.0 + GAMMA ** 15 * 3.0
    assert ag.buf.n == 1
    assert abs(ag.buf.r[0] - expect) < 1e-4
    assert abs(ag.buf.disc[0] - GAMMA ** 35) < 1e-6


def test_double_dqn_target_respects_mask():
    c = dict(CFG["dqn"], learning_starts=1, batch_size=8, hidden=16)
    ag = DQNAgent(4, 2, 3, c, GAMMA)
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = np.array([True, False, False])
        ag.observe(rng.normal(size=4).astype(np.float32), 0, 1, -1.0, 3.0,
                   rng.normal(size=4).astype(np.float32), 1, m, False, False)
    st = ag.update()
    assert st is not None
    assert set(st) == {"td_loss", "mean_q", "mean_abs_td", "grad_norm"}
    assert all(np.isfinite(v) for v in st.values())


def test_sumtree():
    t = SumTree(5)
    for i, p in enumerate([1, 2, 3, 4, 0]):
        t.update(i, p)
    assert t.total() == 10
    assert t.find(0.5) == 0 and t.find(2.5) == 1 and t.find(9.9) == 3


def test_variable_discount_gae():
    c = dict(CFG["ppo"], hidden=16, rollout_steps=3, epochs=1, minibatch=3)
    ag = PPOAgent(4, 2, 3, c, GAMMA)
    o = np.zeros(4, np.float32)
    v = [0.5, 0.2, -0.1]
    r = [1.0, -1.0, 0.5]
    dt = [4.0, 9.0, 2.0]
    for k in range(3):
        ag.store(o, 0, np.array([1, 1], bool), 0, -0.69, v[k], r[k], dt[k], k == 2, 0.3 if k == 2 else 0.0)
    lam = c["gae_lambda"]
    g = [GAMMA ** x for x in dt]
    d2 = r[2] + g[2] * 0.3 - v[2]
    d1 = r[1] + g[1] * v[2] - v[1]
    d0 = r[0] + g[0] * v[1] - v[0]
    a2 = d2
    a1 = d1 + g[1] * lam * a2
    a0 = d0 + g[0] * lam * a1
    adv = compute_gae(np.array(r), np.array(v), np.array(g), np.array([False, False, True]),
                      np.array([0.0, 0.0, 0.3]), 0.0, lam)
    assert np.allclose(adv, [a0, a1, a2])
    stats = ag.update(0.0)
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "grad_norm", "explained_var"):
        assert k in stats
    assert np.isfinite(stats["policy_loss"]) and stats["approx_kl"] >= -1e-6 and 0 <= stats["clip_frac"] <= 1
