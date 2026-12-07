"""Shared helpers for training and evaluation scripts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .agents.dqn import DQNAgent
from .agents.ppo import PPOAgent
from .config import apply_traffic_scale
from .diagnostics import ActionStats
from .env import EMSEnv
from .network import NetworkData, Router


def load_world(data_dir, cfg, traffic_scale: float = 1.0):
    """Network + router. traffic_scale != 1 uses a scaled congestion profile (sensitivity
    analysis); its matrices are cached separately and never replace matrices.npz."""
    net = NetworkData.load(data_dir)
    if traffic_scale == 1.0:
        return net, Router(net, cfg, matrices_path=Path(data_dir) / "matrices.npz")
    cfg_t = apply_traffic_scale(cfg, traffic_scale)
    return net, Router(net, cfg_t, matrices_path=Path(data_dir) / f"matrices_traffic{traffic_scale:g}.npz")


def make_agent(algo, env: EMSEnv, cfg):
    gamma = cfg["mdp"]["gamma"]
    if algo == "dqn":
        return DQNAgent(env.obs_dim, env.K, env.S, cfg["dqn"], gamma)
    if algo == "ppo":
        return PPOAgent(env.obs_dim, env.K, env.S, cfg["ppo"], gamma)
    raise ValueError(algo)


def policy_fn(agent, env: EMSEnv, kind: str):
    """Greedy action function for evaluation: kind in {dqn, ppo, rule}."""
    if kind == "rule":
        return lambda obs, info: env.rule_action()
    if kind == "dqn":
        return lambda obs, info: agent.act(obs, info["type"], info["mask"], greedy=True)
    return lambda obs, info: agent.act(obs, info["type"], info["mask"], greedy=True)[0]


def run_day(env: EMSEnv, act, seed):
    obs, info = env.reset(seed)
    ret, steps = 0.0, 0
    stats = ActionStats()
    while True:
        a = act(obs, info)
        stats.record(env, a)
        obs, r, done, info = env.step(a)
        ret += r
        steps += 1
        if done:
            m = info["metrics"]
            m.update(ret=ret, steps=steps, **stats.summary())
            return m


def save_checkpoint(path, algo, agent, cfg, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"algo": algo, "agent": agent.state_dict(), "cfg": cfg, "extra": extra or {}}, path)


def load_checkpoint(path, env, cfg_fallback=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    agent = make_agent(ck["algo"], env, cfg)
    agent.load_state_dict(ck["agent"])
    return ck["algo"], agent, cfg


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
