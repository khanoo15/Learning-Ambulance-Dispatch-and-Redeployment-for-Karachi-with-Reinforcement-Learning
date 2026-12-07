"""Stage 2: synthetic calls, road closures and service times.

Each day is fully determined by (seed, scenario). Separate random streams are
used for calls, closures and service so different policies see exactly the
same day (common random numbers).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .network import ROAD_CLASSES, NetworkData, Router


@dataclass
class DayInputs:
    call_t: np.ndarray        # minutes since midnight, sorted
    call_cell: np.ndarray     # cell index
    call_prio: np.ndarray     # 1 = urgent, 2 = non-urgent
    closures: list            # list of (t_start, t_end, [edge ids])
    service_seed: int


def surge_multiplier(net: NetworkData, scen: dict) -> tuple[np.ndarray, tuple[int, int], float]:
    """zeta_c for the surge scenario: factor applied to cells in one zone."""
    zeta = np.ones(len(net.cells))
    hours = tuple(scen.get("surge_hours", (0, 0)))
    f = float(scen.get("surge_factor", 1.0))
    if f != 1.0:
        zeta[net.cell_zone == int(scen.get("surge_zone", 0))] = f
    return zeta, hours, f


def mean_rate_per_min(net: NetworkData, cfg) -> np.ndarray:
    """Historical average lambda-bar_c(h) in calls per minute: shape (24, C)."""
    lam_day = cfg["demand"]["calls_per_day"]
    prof = np.asarray(cfg["demand"]["hourly_profile"])
    return lam_day / 1440.0 * prof[:, None] * net.cell_w[None, :]


def generate_day(net: NetworkData, router: Router, cfg, scen: dict, seed: int) -> DayInputs:
    ss = np.random.SeedSequence(seed)
    r_call, r_clos, r_serv = (np.random.default_rng(s) for s in ss.spawn(3))
    horizon = cfg["episode"]["call_horizon_min"]
    lam = mean_rate_per_min(net, cfg)
    zeta, (h0, h1), _ = surge_multiplier(net, scen)

    ts, cs = [], []
    for hh in range(int(np.ceil(horizon / 60))):
        h = hh % 24
        rate = lam[h].copy()
        if h0 <= h < h1:
            rate = rate * zeta
        n = r_call.poisson(rate.sum() * 60.0)
        if n == 0:
            continue
        ts.append(hh * 60.0 + r_call.random(n) * 60.0)
        cs.append(r_call.choice(len(rate), size=n, p=rate / rate.sum()))
    t = np.concatenate(ts) if ts else np.zeros(0)
    c = np.concatenate(cs) if cs else np.zeros(0, int)
    o = np.argsort(t)
    t, c = t[o], c[o]
    t = t[t < horizon]
    c = c[: len(t)]
    prio = np.where(r_call.random(len(t)) < cfg["demand"]["p_urgent"], 1, 2)

    # closures on major/secondary roads, both directions
    ccfg = cfg["closures"]
    mult = float(scen.get("closure_multiplier", 1.0))
    eligible_cls = [ROAD_CLASSES.index(x) for x in ccfg["classes"]]
    eligible = np.where(np.isin(net.edge_cls, eligible_cls))[0]
    closures = []
    if len(eligible) and ccfg["per_day"] > 0:
        rate = ccfg["per_day"] * mult / 1440.0
        tt = 0.0
        while True:
            tt += r_clos.exponential(1.0 / rate)
            if tt >= horizon:
                break
            e = int(r_clos.choice(eligible))
            edges = [e]
            r = router.reverse_edge(e)
            if r is not None:
                edges.append(int(r))
            dur = r_clos.exponential(ccfg["mean_duration_min"])
            closures.append((float(tt), float(tt + dur), edges))
    return DayInputs(t, c.astype(np.int64), prio.astype(np.int64), closures,
                     int(r_serv.integers(2**31 - 1)))
