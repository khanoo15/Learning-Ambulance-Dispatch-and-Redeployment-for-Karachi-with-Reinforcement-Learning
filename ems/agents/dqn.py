"""Method 1: Masked Double DQN for the semi-MDP, with Rainbow-lite switches
(dueling heads, prioritised replay, n-step returns).

Target (Section 16):  a* = argmax_{a' valid} Q_online^{(e')}(s', a')
                      y  = R + gamma^{sum dt} * Q_target^{(e')}(s', a*)
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .nets import QNet, pad_mask


class SumTree:
    def __init__(self, cap):
        self.cap = 1
        while self.cap < cap:
            self.cap *= 2
        self.t = np.zeros(2 * self.cap)

    def update(self, idx, p):
        i = idx + self.cap
        self.t[i] = p
        i //= 2
        while i >= 1:
            self.t[i] = self.t[2 * i] + self.t[2 * i + 1]
            i //= 2

    def total(self):
        return self.t[1]

    def find(self, v):
        i = 1
        while i < self.cap:
            left = 2 * i
            if v <= self.t[left]:
                i = left
            else:
                v -= self.t[left]
                i = left + 1
        return i - self.cap


class Replay:
    def __init__(self, cap, obs_dim, M, per=False, alpha=0.6):
        self.cap, self.n, self.i, self.per, self.alpha = cap, 0, 0, per, alpha
        self.o = np.zeros((cap, obs_dim), np.float32)
        self.o2 = np.zeros((cap, obs_dim), np.float32)
        self.ty = np.zeros(cap, np.int64)
        self.ty2 = np.zeros(cap, np.int64)
        self.m2 = np.zeros((cap, M), bool)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.disc = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, np.float32)
        if per:
            self.tree = SumTree(cap)
            self.maxp = 1.0

    def add(self, o, ty, a, r, disc, o2, ty2, m2, done):
        j = self.i
        self.o[j], self.ty[j], self.a[j], self.r[j], self.disc[j] = o, ty, a, r, disc
        self.o2[j], self.ty2[j], self.m2[j], self.done[j] = o2, ty2, m2, done
        if self.per:
            self.tree.update(j, self.maxp ** self.alpha)
        self.i = (j + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, B, beta):
        if not self.per:
            idx = np.random.randint(0, self.n, B)
            return idx, np.ones(B, np.float32)
        seg = self.tree.total() / B
        idx = np.array([self.tree.find(np.random.uniform(seg * k, seg * (k + 1))) for k in range(B)])
        idx = np.minimum(idx, self.n - 1)
        p = self.tree.t[idx + self.tree.cap] / self.tree.total()
        w = (self.n * np.maximum(p, 1e-12)) ** (-beta)
        return idx, (w / w.max()).astype(np.float32)

    def update_priorities(self, idx, td):
        if self.per:
            pr = np.abs(td) + 1e-4
            self.maxp = max(self.maxp, float(pr.max()))
            for j, p in zip(idx, pr):
                self.tree.update(int(j), float(p) ** self.alpha)


class DQNAgent:
    def __init__(self, obs_dim, K, S, cfg, gamma, device="cpu"):
        c = cfg
        self.c, self.gamma, self.device = c, gamma, device
        self.M = max(K, S)
        self.q = QNet(obs_dim, K, S, c["hidden"], c["dueling"]).to(device)
        self.qt = QNet(obs_dim, K, S, c["hidden"], c["dueling"]).to(device)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=c["lr"])
        self.buf = Replay(c["buffer_size"], obs_dim, self.M, c["per"], c["per_alpha"])
        self.nq: deque = deque()
        self.steps = 0
        self.updates = 0

    # ----------------------------------------------------------- acting
    def epsilon(self):
        c = self.c
        f = min(1.0, self.steps / c["eps_decay_steps"])
        return c["eps_start"] + f * (c["eps_end"] - c["eps_start"])

    @torch.no_grad()
    def act(self, obs, ty, mask, greedy=False):
        valid = np.flatnonzero(mask)
        if not greedy and np.random.rand() < self.epsilon():
            return int(np.random.choice(valid))
        o = torch.as_tensor(obs, device=self.device)[None]
        m = pad_mask(mask, self.M)[None].to(self.device)
        q = self.q(o, torch.tensor([ty], device=self.device), m)
        return int(q.argmax(1).item())

    # ----------------------------------------------------------- storing (n-step)
    def observe(self, o, ty, a, r, dt, o2, ty2, m2, truncated, terminal):
        """Store one environment step; aggregates into n-step transitions."""
        self.steps += 1
        self.nq.append((o, ty, a, r, dt))
        m2p = pad_mask(m2, self.M).numpy()
        n = self.c["n_step"]
        if len(self.nq) >= n:
            self._emit(o2, ty2, m2p, terminal)
        if truncated or terminal:
            while self.nq:
                self._emit(o2, ty2, m2p, terminal)

    def _emit(self, o2, ty2, m2p, terminal):
        R, elapsed = 0.0, 0.0
        for (_, _, _, r, dt) in self.nq:
            R += (self.gamma ** elapsed) * r
            elapsed += dt
        o, ty, a, _, _ = self.nq.popleft()
        self.buf.add(o, ty, a, R, self.gamma ** elapsed, o2, ty2, m2p, float(terminal))

    # ----------------------------------------------------------- learning
    def update(self):
        """One gradient step; returns diagnostics or None if not trained this step."""
        c = self.c
        if self.buf.n < c["learning_starts"] or self.steps % c["train_every"]:
            return None
        beta = min(1.0, c["per_beta0"] + (1 - c["per_beta0"]) * self.steps / max(c["eps_decay_steps"] * 3, 1))
        idx, w = self.buf.sample(c["batch_size"], beta)
        b = self.buf
        t = lambda x: torch.as_tensor(x, device=self.device)  # noqa: E731
        o, o2 = t(b.o[idx]), t(b.o2[idx])
        ty, ty2, a = t(b.ty[idx]), t(b.ty2[idx]), t(b.a[idx])
        r, disc, done, m2 = t(b.r[idx]), t(b.disc[idx]), t(b.done[idx]), t(b.m2[idx])
        full = torch.ones(len(idx), self.M, dtype=torch.bool, device=self.device)
        q = self.q(o, ty, full).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            m2_safe = m2.clone()
            m2_safe[m2.sum(1) == 0, 0] = True
            a_star = self.q(o2, ty2, m2_safe).argmax(1, keepdim=True)          # online selects
            q_next = self.qt(o2, ty2, m2_safe).gather(1, a_star).squeeze(1)   # target evaluates
            y = r + disc * (1 - done) * q_next
        td = y - q
        loss = (t(w) * F.smooth_l1_loss(q, y, reduction="none")).mean()
        self.opt.zero_grad()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(self.q.parameters(), c["grad_clip"])
        self.opt.step()
        b.update_priorities(idx, td.detach().cpu().numpy())
        self.updates += 1
        if self.updates % c["target_update"] == 0:
            self.qt.load_state_dict(self.q.state_dict())
        return {"td_loss": float(loss.item()), "mean_q": float(q.mean().item()),
                "mean_abs_td": float(td.abs().mean().item()), "grad_norm": float(gnorm.item())}

    # ----------------------------------------------------------- io
    def state_dict(self):
        return {"q": self.q.state_dict(), "cfg": self.c}

    def load_state_dict(self, sd):
        self.q.load_state_dict(sd["q"])
        self.qt.load_state_dict(sd["q"])
