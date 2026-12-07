"""Stage 4: Gym-style environment over decision epochs (semi-MDP).

reset(seed) -> obs, info
step(action) -> obs, reward, truncated, info

info carries: "type" (0 = dispatch, 1 = redeploy), "mask" (bool array for that
head), "dt" (minutes since the previous decision; given with the transition),
and at the end "metrics".
The episode is truncated (not terminated) at the first decision epoch at or after
24:00, so the final observation is a real decision state to bootstrap from.
"""
from __future__ import annotations

import math

import numpy as np

from .generators import generate_day, mean_rate_per_min
from .network import NetworkData, Router
from .simulator import IDLE, RELOC, Simulator

DISPATCH, REDEPLOY = 0, 1


class EMSEnv:
    def __init__(self, net: NetworkData, router: Router, cfg: dict, scenario: str = "normal", log: bool = False):
        self.net, self.r, self.cfg, self.log = net, router, cfg, log
        self.scen_name = scenario
        self.scen = cfg["scenarios"][scenario]
        self.K = cfg["mdp"]["K"]
        self.S = len(net.station_node)
        self.C = len(net.cells)
        self.gamma = cfg["mdp"]["gamma"]
        self.eta = cfg["mdp"]["eta"]
        self.rt_norm = cfg["mdp"]["rt_norm"]
        self.lam_bar = mean_rate_per_min(net, cfg)                        # (24, C)
        self.lam_share = self.lam_bar / self.lam_bar.sum(1, keepdims=True)
        self.lam_scale = self.lam_bar.max()
        self.t_star = cfg["mdp"]["target_min"][0]
        self.n_amb = int(round(cfg["fleet"]["n_ambulances"] * self.scen.get("fleet_multiplier", 1.0)))
        st_c = router.T[:, router.st_keys][:, :, router.c_keys]           # (24, S, C)
        self._cover_static = st_c <= self.t_star
        self._cover_cache = {}
        self.obs_dim = 3 * self.C + 3 * self.K + 3 * self.S + 7
        self.sim: Simulator | None = None

    # ------------------------------------------------------------------ core
    def reset(self, seed: int):
        day = generate_day(self.net, self.r, self.cfg, self.scen, seed)
        self.sim = Simulator(self.net, self.r, self.cfg, day, n_ambulances=self.n_amb, log=self.log)
        self.dec = self.sim.run_until_decision()
        self.phi = self._phi(self.sim.occ)
        self.done = False
        return self._obs(), self._info(0.0)

    def step(self, action: int):
        assert not self.done, "call reset()"
        d, sim = self.dec, self.sim
        t_prev = d.t
        if d.kind == "D":
            r = sim.apply_dispatch(d, int(action))
        else:
            r = sim.apply_redeploy(d, int(action))
        self.dec = sim.run_until_decision()
        t_next = self.dec.t if self.dec is not None else max(sim.t, t_prev)
        dt = t_next - t_prev
        r += sim.take_pending_reward()
        phi_next = self._phi(sim.occ) if self.dec is not None else 0.0
        r += (self.gamma ** dt) * phi_next - self.phi
        self.phi = phi_next
        truncated = self.dec is None or t_next >= self.cfg["episode"]["length_min"]
        self.done = truncated
        info = self._info(dt)
        if truncated:
            info["metrics"] = sim.metrics()
            info["terminal_no_state"] = self.dec is None
        obs = self._obs() if self.dec is not None else np.zeros(self.obs_dim, np.float32)
        return obs, float(r), truncated, info

    # ------------------------------------------------------------- shaping
    def _cover(self):
        sim = self.sim
        if not sim.closed:
            return self._cover_static[sim.hour]
        key = (sim.hour, sim.closed)
        if key not in self._cover_cache:
            rows = self.r.key_rows(self.r.st_keys, sim.hour, sim.closed)[:, self.r.c_keys]
            self._cover_cache = {key: rows <= self.t_star}          # keep only the latest
        return self._cover_cache[key]

    def _phi_vec(self, occ_batch):
        """Phi for a batch of station-count vectors, shape (B, S) -> (B,)."""
        sim = self.sim
        cov = self._cover().astype(np.float64)                     # (S, C)
        n_c = occ_batch @ cov                                        # (B, C)
        rho = min(max(sim.busy_fraction(), 0.05), 0.95)
        w = self.lam_share[sim.hour]
        return self.eta * ((1.0 - rho ** n_c) * w).sum(-1)

    def _phi(self, occ):
        return float(self._phi_vec(np.asarray(occ, np.float64)[None])[0])

    # ---------------------------------------------------------- observation
    def _obs(self):
        sim, d = self.sim, self.dec
        h = sim.hour
        occ = sim.occ.astype(np.float64)
        cov = self._cover().astype(np.float64)
        n_c = occ @ cov
        cell = np.c_[self.lam_bar[h] / self.lam_scale,
                     np.clip(sim.recent_counts(self.C) / 3.0, 0, 3),
                     np.clip(n_c / 5.0, 0, 2)].ravel()
        disp = np.zeros((self.K, 3))
        red = np.zeros((self.S, 3))
        base = self.phi
        if d.kind == "D":
            occs = []
            for i, (aid, tt, _) in enumerate(d.cand):
                a = sim.ambs[aid]
                o = occ.copy()
                if a.station >= 0:
                    o[a.station] -= 1
                occs.append(o)
                disp[i, 0] = min(tt, 60) / self.rt_norm
                disp[i, 2] = 1.0 if a.status == RELOC else 0.0
            if occs:
                disp[: len(occs), 1] = (base - self._phi_vec(np.stack(occs))) / self.eta
        else:
            occs = np.repeat(occ[None], self.S, 0) + np.eye(self.S)
            red[:, 0] = np.where(np.isfinite(d.st_tt), np.minimum(d.st_tt, 60), 60) / self.rt_norm
            red[:, 1] = (self._phi_vec(occs) - base) / self.eta
            red[:, 2] = sim.occ / sim.cap
        prio = 0.0 if d.kind == "R" else (1.0 if d.call.prio == 1 else 0.5)
        glob = np.array([math.sin(2 * math.pi * (sim.t % 1440) / 1440), math.cos(2 * math.pi * (sim.t % 1440) / 1440),
                         sim.busy_fraction(), min(len(sim.queue) / max(sim.N, 1), 2.0), prio,
                         1.0 if d.kind == "D" else 0.0, 1.0 if d.kind == "R" else 0.0])
        return np.concatenate([cell, disp.ravel() * 1.0, red.ravel() * 1.0, glob]).astype(np.float32)

    def _info(self, dt):
        d = self.dec
        if d is None:
            return {"type": DISPATCH, "mask": np.zeros(self.K, bool), "dt": dt, "t": self.sim.t}
        if d.kind == "D":
            m = np.zeros(self.K, bool)
            m[: len(d.cand)] = True
            return {"type": DISPATCH, "mask": m, "dt": dt, "t": d.t}
        return {"type": REDEPLOY, "mask": d.st_mask.copy(), "dt": dt, "t": d.t}

    # ------------------------------------------------------- reference rule
    def rule_action(self):
        """Simulator test rule: nearest ambulance; return to home station (or nearest open)."""
        d = self.dec
        if d.kind == "D":
            return 0
        home = d.amb.home
        if d.st_mask[home]:
            return int(home)
        return int(np.argmin(np.where(d.st_mask, d.st_tt, np.inf)))
