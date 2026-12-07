"""Shared trunk with two action heads (dispatch: K, redeploy: S)."""
from __future__ import annotations

import torch
import torch.nn as nn

NEG = -1e9


def trunk(obs_dim, hidden):
    return nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())


class QNet(nn.Module):
    """Q-values per head; optional dueling streams within each head."""

    def __init__(self, obs_dim, K, S, hidden=256, dueling=False):
        super().__init__()
        self.K, self.S, self.M, self.dueling = K, S, max(K, S), dueling
        self.body = trunk(obs_dim, hidden)
        self.qd = nn.Linear(hidden, K)
        self.qr = nn.Linear(hidden, S)
        if dueling:
            self.vd = nn.Linear(hidden, 1)
            self.vr = nn.Linear(hidden, 1)

    def forward(self, obs, types, masks):
        """obs (B, D), types (B,) long, masks (B, M) bool -> masked Q (B, M)."""
        h = self.body(obs)
        qd, qr = self.qd(h), self.qr(h)
        if self.dueling:
            qd = self.vd(h) + qd - qd.mean(1, keepdim=True)
            qr = self.vr(h) + qr - qr.mean(1, keepdim=True)
        out = obs.new_full((obs.shape[0], self.M), NEG)
        d = types == 0
        out[d, : self.K] = qd[d]
        out[~d, : self.S] = qr[~d]
        return out.masked_fill(~masks, NEG)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, K, S, hidden=256):
        super().__init__()
        self.K, self.S, self.M = K, S, max(K, S)
        self.body = trunk(obs_dim, hidden)
        self.pd = nn.Linear(hidden, K)
        self.pr = nn.Linear(hidden, S)
        self.v = nn.Linear(hidden, 1)
        for layer in (self.pd, self.pr):
            nn.init.orthogonal_(layer.weight, 0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, obs, types, masks):
        h = self.body(obs)
        logits = obs.new_full((obs.shape[0], self.M), NEG)
        d = types == 0
        logits[d, : self.K] = self.pd(h)[d]
        logits[~d, : self.S] = self.pr(h)[~d]
        return logits.masked_fill(~masks, NEG), self.v(h).squeeze(-1)


def pad_mask(mask, M):
    out = torch.zeros(M, dtype=torch.bool)
    out[: len(mask)] = torch.as_tensor(mask)
    return out
