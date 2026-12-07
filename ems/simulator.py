"""Stage 3: discrete-event simulator of ambulance operations.

The simulator runs events until a decision is needed, then pauses:
  * dispatch     - a call arrives and at least one available ambulance can reach it
  * redeployment - an ambulance becomes free and the queue is empty
Fixed rules (no decision): queue service, hospital choice, re-routing on closures.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import station_capacity
from .generators import DayInputs

IDLE, RELOC, TO_SCENE, ON_SCENE, TO_HOSP, HANDOVER = range(6)
STATUS_NAMES = ["idle", "relocating", "to_scene", "on_scene", "to_hospital", "handover"]
MOVING = (RELOC, TO_SCENE, TO_HOSP)

# event kinds
EV_CALL, EV_ARR_SCENE, EV_END_SCENE, EV_ARR_HOSP, EV_END_HANDOVER, EV_ARR_STATION, \
    EV_CLOSE_START, EV_CLOSE_END = range(8)


@dataclass
class Call:
    id: int
    t: float
    cell: int
    node: int
    prio: int
    zone: int
    t_dispatch: float = math.nan
    t_scene: float = math.nan
    amb: int = -1
    pred_tt: float = math.nan
    queued: bool = False


@dataclass
class Amb:
    id: int
    home: int                  # home station index
    station: int               # station it is idle at / relocating to (-1 otherwise)
    status: int = IDLE
    node: int = -1             # node at trip start, or current node when stationary
    dest: int = -1
    t0: float = 0.0
    t1: float = 0.0
    hour: int = 0
    closed: frozenset = frozenset()
    path: tuple | None = None  # (nodes, edges, cum_minutes), computed lazily
    call: int = -1
    ver: int = 0


@dataclass
class Decision:
    kind: str                  # "D" or "R"
    t: float
    call: Call | None = None
    amb: Amb | None = None
    cand: list = field(default_factory=list)       # dispatch: list of (amb_id, travel_min, node)
    st_tt: np.ndarray | None = None                 # redeploy: travel min to each station
    st_mask: np.ndarray | None = None


class Simulator:
    def __init__(self, net, router, cfg, day: DayInputs, n_ambulances: int | None = None, log: bool = False):
        self.net, self.r, self.cfg, self.day = net, router, cfg, day
        self.S = len(net.station_node)
        base_n = cfg["fleet"]["n_ambulances"]
        self.N = int(n_ambulances or base_n)
        self.cap = np.full(self.S, station_capacity(base_n, self.S, cfg["fleet"]["station_capacity_extra"]))
        self.K = cfg["mdp"]["K"]
        self.log = log
        self.rng = np.random.default_rng(day.service_seed)
        m = cfg["mdp"]
        self.omega, self.rt_max, self.rt_norm = m["omega"], m["rt_max"], m["rt_norm"]
        self.t_end = cfg["episode"]["length_min"]
        self.horizon = cfg["episode"]["call_horizon_min"]
        self.recent = deque()
        self.recent_window = cfg["demand"]["recent_window_min"]
        self._reset()

    # ------------------------------------------------------------------ setup
    def _reset(self):
        self.t = 0.0
        self.closed: frozenset = frozenset()
        self.ev: list = []
        self.seq = 0
        self.queue: list[Call] = []
        self.calls: list[Call] = []
        self.occ = np.zeros(self.S, np.int64)          # idle at j + relocating to j
        self.ambs: list[Amb] = []
        for i in range(self.N):
            s = i % self.S
            a = Amb(id=i, home=s, station=s, node=int(self.net.station_node[s]))
            self.ambs.append(a)
            self.occ[s] += 1
        self.pending_reward = 0.0
        self.reloc_km = 0.0
        self.legs: list = []          # event log (log=True)
        self.status_log: list = []
        self._open_leg: dict = {}
        for i, (t, c, p) in enumerate(zip(self.day.call_t, self.day.call_cell, self.day.call_prio)):
            self._push(float(t), EV_CALL, i)
            self.calls.append(Call(i, float(t), int(c), int(self.net.cell_node[c]), int(p),
                                   int(self.net.cell_zone[c])))
        for k, (t0, t1, edges) in enumerate(self.day.closures):
            self._push(t0, EV_CLOSE_START, k)
            self._push(t1, EV_CLOSE_END, k)
        if self.log:
            for a in self.ambs:
                self.status_log.append((0.0, a.id, IDLE))

    def _push(self, t, kind, a, ver=0):
        heapq.heappush(self.ev, (t, self.seq, kind, a, ver))
        self.seq += 1

    @property
    def hour(self):
        return int(self.t // 60) % 24

    # ---------------------------------------------------------------- helpers
    def _set_status(self, a: Amb, st: int):
        a.status = st
        if self.log:
            self.status_log.append((self.t, a.id, st))

    def _ensure_path(self, a: Amb):
        if a.path is None:
            a.path = self.r.path(a.node, a.dest, a.hour, a.closed)
            # scale so the path ends exactly at t1 (matrix and path use the same weights)
            nodes, edges, cum = a.path
            total = cum[-1] if cum[-1] > 0 else 1.0
            span = a.t1 - a.t0
            a.path = (nodes, edges, [c * span / total for c in cum])
        return a.path

    def current_node(self, a: Amb) -> int:
        if a.status not in MOVING:
            return a.node
        nodes, _, cum = self._ensure_path(a)
        i = int(np.searchsorted(cum, self.t - a.t0, side="right")) - 1
        return nodes[max(0, min(i, len(nodes) - 1))]

    def _start_trip(self, a: Amb, dest: int, tt: float, status: int, arrive_kind: int):
        if self.log and a.status in MOVING and a.id in self._open_leg:
            leg = self.legs[self._open_leg[a.id]]
            if leg["cut"] is None and leg["t1"] > self.t:
                leg["cut"] = self.t                        # interrupted (redirect or re-route)
        a.node = self.current_node(a) if a.status in MOVING else a.node
        a.dest, a.t0, a.t1 = int(dest), self.t, self.t + tt
        a.hour, a.closed, a.path = self.hour, self.closed, None
        a.ver += 1
        self._set_status(a, status)
        self._push(a.t1, arrive_kind, a.id, a.ver)
        if self.log:
            nodes, _, cum = self._ensure_path(a)
            self._open_leg[a.id] = len(self.legs)
            self.legs.append({"amb": a.id, "status": status, "t0": a.t0, "t1": a.t1,
                              "nodes": nodes, "times": [a.t0 + c for c in cum], "cut": None})

    def _penalty(self, prio, rt):
        return -self.omega[prio - 1] * min(rt, self.rt_max) / self.rt_norm

    def available(self):
        return [a for a in self.ambs if a.status in (IDLE, RELOC)]

    # ------------------------------------------------------------- main loop
    def run_until_decision(self) -> Decision | None:
        while self.ev:
            t, _, kind, x, ver = heapq.heappop(self.ev)
            if kind in (EV_ARR_SCENE, EV_END_SCENE, EV_ARR_HOSP, EV_END_HANDOVER, EV_ARR_STATION) \
                    and self.ambs[x].ver != ver:
                continue                                  # stale event
            self.t = t
            d = self._handle(kind, x)
            if d is not None:
                return d
        return None

    def _handle(self, kind, x):
        if kind == EV_CALL:
            return self._on_call(self.calls[x])
        if kind == EV_ARR_SCENE:
            a = self.ambs[x]
            c = self.calls[a.call]
            c.t_scene = self.t
            a.node = a.dest
            self._set_status(a, ON_SCENE)
            mean, k = self.cfg["service"]["on_scene_mean"], self.cfg["service"]["gamma_shape"]
            a.ver += 1
            self._push(self.t + self.rng.gamma(k, mean / k), EV_END_SCENE, a.id, a.ver)
            return None
        if kind == EV_END_SCENE:
            a = self.ambs[x]
            c = self.calls[a.call]
            if self.rng.random() < self.cfg["service"]["p_transport"][c.prio - 1]:
                ck = self.r.node2key[c.node]
                row = self.r.key_row(ck, self.hour, self.closed)[self.r.h_keys]
                ok = self.net.hosp_urgent if c.prio == 1 else np.ones(len(row), bool)
                row = np.where(ok, row, np.inf)
                if not np.isfinite(row).any():
                    row = self.r.key_row(ck, self.hour, self.closed)[self.r.h_keys]
                h = int(np.argmin(row))
                self._start_trip(a, int(self.net.hosp_node[h]), float(row[h]), TO_HOSP, EV_ARR_HOSP)
                return None
            return self._on_free(a)
        if kind == EV_ARR_HOSP:
            a = self.ambs[x]
            a.node = a.dest
            self._set_status(a, HANDOVER)
            mean, k = self.cfg["service"]["handover_mean"], self.cfg["service"]["gamma_shape"]
            a.ver += 1
            self._push(self.t + self.rng.gamma(k, mean / k), EV_END_HANDOVER, a.id, a.ver)
            return None
        if kind == EV_END_HANDOVER:
            return self._on_free(self.ambs[x])
        if kind == EV_ARR_STATION:
            a = self.ambs[x]
            a.node = a.dest
            self._set_status(a, IDLE)
            return None
        if kind == EV_CLOSE_START:
            self.closed = self.closed | frozenset(self.day.closures[x][2])
            self._reroute(frozenset(self.day.closures[x][2]))
            return None
        if kind == EV_CLOSE_END:
            self.closed = self.closed - frozenset(self.day.closures[x][2])
            return None
        raise ValueError(kind)

    # ------------------------------------------------------------- handlers
    def _on_call(self, c: Call):
        self.recent.append((self.t, c.cell))
        d = self._dispatch_decision(c)
        if d is None:
            c.queued = True
            self.queue.append(c)
        return d

    def _dispatch_decision(self, c: Call):
        avail = self.available()
        if not avail:
            return None
        rev = self.r.to_target_all(c.node, self.hour, self.closed)
        cand = []
        for a in avail:
            n = self.current_node(a)
            tt = float(rev[n])
            if np.isfinite(tt):
                cand.append((tt, a.id, n))
        if not cand:
            return None
        cand.sort()
        return Decision("D", self.t, call=c, cand=[(i, tt, n) for tt, i, n in cand[: self.K]])

    def _on_free(self, a: Amb):
        a.node = a.dest if a.status in MOVING else a.node
        a.call = -1
        if self.queue:
            c = min(self.queue, key=lambda q: (q.prio, q.t))
            tt = self.r.travel_time(a.node, c.node, self.hour, self.closed)
            if np.isfinite(tt):
                self.queue.remove(c)
                self._assign(a, c, tt)
                self.pending_reward += self._penalty(c.prio, (self.t - c.t) + tt)
                return None
        # redeployment decision
        row = self.r.key_rows([self.r.node2key.get(a.node, 0)], self.hour, self.closed)[0] \
            if a.node in self.r.node2key else None
        if row is not None:
            st_tt = row[self.r.st_keys]
        else:
            st_tt = np.array([self.r.travel_time(a.node, int(s), self.hour, self.closed)
                              for s in self.net.station_node])
        mask = (self.occ < self.cap) & np.isfinite(st_tt)
        if not mask.any():
            mask = np.isfinite(st_tt)
        if not mask.any():
            # Cut off from every station by closures: allow all stations with a slow-detour time
            # (same idea as the 1.5x detour used when re-routing). Without this the mask is empty.
            st_tt = np.full(self.S, 60.0)
            mask = np.ones(self.S, bool)
        self._set_status(a, IDLE)        # momentarily free at its location
        a.station = -1
        return Decision("R", self.t, amb=a, st_tt=st_tt, st_mask=mask)

    def _assign(self, a: Amb, c: Call, tt: float):
        if a.status in (IDLE, RELOC) and a.station >= 0:
            self.occ[a.station] -= 1
        a.station = -1
        a.call = c.id
        c.amb, c.t_dispatch, c.pred_tt = a.id, self.t, tt
        self._start_trip(a, c.node, tt, TO_SCENE, EV_ARR_SCENE)

    def _reroute(self, new_closed: frozenset):
        for a in self.ambs:
            if a.status not in MOVING:
                continue
            nodes, edges, cum = self._ensure_path(a)
            i = int(np.searchsorted(cum, self.t - a.t0, side="right")) - 1
            remaining = edges[max(i, 0):]
            if not new_closed.intersection(remaining):
                continue
            cur = nodes[max(0, min(i, len(nodes) - 1))]
            tt = self.r.travel_time(cur, a.dest, self.hour, self.closed)
            if not np.isfinite(tt):                       # fully cut off: assume a slow detour
                tt = 1.5 * (a.t1 - self.t)
            kind = {RELOC: EV_ARR_STATION, TO_SCENE: EV_ARR_SCENE, TO_HOSP: EV_ARR_HOSP}[a.status]
            a_status = a.status
            self._start_trip(a, a.dest, tt, a_status, kind)

    # ----------------------------------------------------------- actions
    def apply_dispatch(self, d: Decision, action: int) -> float:
        amb_id, tt, _ = d.cand[action]
        a = self.ambs[amb_id]
        self._assign(a, d.call, tt)
        return self._penalty(d.call.prio, tt)

    def apply_redeploy(self, d: Decision, station: int) -> float:
        a = d.amb
        tt = float(d.st_tt[station])
        a.station = int(station)
        self.occ[station] += 1
        dest = int(self.net.station_node[station])
        km = self.r.distance_km(a.node, dest) if tt > 0 else 0.0
        self.reloc_km += km
        if tt <= 0:
            a.dest = dest
            self._set_status(a, IDLE)
            return 0.0
        self._start_trip(a, dest, tt, RELOC, EV_ARR_STATION)
        m = self.cfg["mdp"]
        return -m["beta"] * km / m["d_norm_km"]

    def take_pending_reward(self) -> float:
        r, self.pending_reward = self.pending_reward, 0.0
        return r

    # ----------------------------------------------------------- observation helpers
    def recent_counts(self, n_cells):
        while self.recent and self.recent[0][0] < self.t - self.recent_window:
            self.recent.popleft()
        out = np.zeros(n_cells)
        for _, c in self.recent:
            out[c] += 1
        return out

    def busy_fraction(self):
        return sum(a.status not in (IDLE, RELOC) for a in self.ambs) / self.N

    # ----------------------------------------------------------- metrics
    def metrics(self):
        warm, end = self.cfg["episode"]["warmup_min"], self.t_end
        tgt = self.cfg["mdp"]["target_min"]
        rows = [c for c in self.calls if warm <= c.t < end]
        out = {"calls": len(rows)}
        for p in (1, 2, None):
            sel = [c for c in rows if p is None or c.prio == p]
            rt = np.array([c.t_scene - c.t for c in sel if not math.isnan(c.t_scene)])
            tag = "all" if p is None else f"p{p}"
            out[f"mean_rt_{tag}"] = float(rt.mean()) if len(rt) else math.nan
            out[f"p90_rt_{tag}"] = float(np.percentile(rt, 90)) if len(rt) else math.nan
            if p is not None:
                out[f"within_target_{tag}"] = float((rt <= tgt[p - 1]).mean()) if len(rt) else math.nan
        ok = [c for c in rows if not math.isnan(c.t_scene)]
        out["within_target_all"] = float(np.mean([c.t_scene - c.t <= tgt[c.prio - 1] for c in ok])) if ok else math.nan
        out["queued_calls"] = int(sum(c.queued for c in rows))
        out["unserved_at_end"] = int(len(rows) - len(ok))
        out["reloc_km"] = float(self.reloc_km)
        zm = {}
        for c in ok:
            zm.setdefault(c.zone, []).append(c.t_scene - c.t)
        zmeans = [np.mean(v) for v in zm.values() if len(v) >= 5]
        out["zone_gap_min"] = float(max(zmeans) - min(zmeans)) if len(zmeans) > 1 else math.nan
        return out

    def event_log(self):
        return {
            "legs": self.legs,
            "status": self.status_log,
            "calls": [{"id": c.id, "t": c.t, "node": c.node, "prio": c.prio, "zone": c.zone,
                       "t_dispatch": None if math.isnan(c.t_dispatch) else c.t_dispatch,
                       "t_scene": None if math.isnan(c.t_scene) else c.t_scene,
                       "amb": c.amb, "queued": c.queued} for c in self.calls],
            "closures": [{"t0": t0, "t1": t1, "edges": e} for t0, t1, e in self.day.closures],
            "ambulances": [{"id": a.id, "home": a.home} for a in self.ambs],
        }
