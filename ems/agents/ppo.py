"""Method 2: Masked PPO with variable-discount GAE (Section 16).

  delta_k = r_k + gamma^{dt_k} V(s_{k+1}) - V(s_k)
  A_k     = delta_k + gamma^{dt_k} * lambda * A_{k+1}
At a day boundary (truncation) the chain is cut and V(s_final) is the bootstrap.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.distributions import Categorical

from .nets import ActorCritic, pad_mask


def compute_gae(r, v, g, end, boot, last_value, lam):
    """GAE with a per-step discount g_k = gamma^{dt_k}; the chain is cut at day ends."""
    n = len(r)
    adv = np.zeros(n)
    last = 0.0
    for k in reversed(range(n)):
        if end[k]:
            nv, carry = boot[k], 0.0
        else:
            nv = v[k + 1] if k + 1 < n else last_value
            carry = last
        last = r[k] + g[k] * nv - v[k] + g[k] * lam * carry
        adv[k] = last
    return adv


class PPOAgent:
    def __init__(self, obs_dim, K, S, cfg, gamma, device="cpu"):
        self.c, self.gamma, self.device = cfg, gamma, device
        self.M = max(K, S)
        self.net = ActorCritic(obs_dim, K, S, cfg["hidden"]).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], eps=1e-5)
        self.reset_buffer()
        self.steps = 0

    def reset_buffer(self):
        self.b = {k: [] for k in ("o", "ty", "m", "a", "logp", "v", "r", "dt", "end", "boot")}

    @torch.no_grad()
    def act(self, obs, ty, mask, greedy=False):
        o = torch.as_tensor(obs, device=self.device)[None]
        m = pad_mask(mask, self.M)[None].to(self.device)
        logits, v = self.net(o, torch.tensor([ty], device=self.device), m)
        if greedy:
            a = int(logits.argmax(1).item())
            return a, 0.0, float(v.item())
        dist = Categorical(logits=logits)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(v.item())

    @torch.no_grad()
    def value(self, obs, ty, mask):
        o = torch.as_tensor(obs, device=self.device)[None]
        m = pad_mask(mask, self.M)[None].to(self.device)
        return float(self.net(o, torch.tensor([ty], device=self.device), m)[1].item())

    def store(self, o, ty, mask, a, logp, v, r, dt, end, boot_value):
        """end=True when this step ends the day; boot_value = V(s_final) (0 if no state)."""
        b = self.b
        b["o"].append(o); b["ty"].append(ty); b["m"].append(pad_mask(mask, self.M).numpy())
        b["a"].append(a); b["logp"].append(logp); b["v"].append(v); b["r"].append(r)
        b["dt"].append(dt); b["end"].append(end); b["boot"].append(boot_value)
        self.steps += 1

    def ready(self):
        return len(self.b["r"]) >= self.c["rollout_steps"]

    def update(self, last_value):
        """last_value: V of the state after the final stored step (if that day continues)."""
        c, b = self.c, self.b
        n = len(b["r"])
        r, v = np.array(b["r"], np.float64), np.array(b["v"], np.float64)
        g = self.gamma ** np.array(b["dt"], np.float64)
        end, boot = np.array(b["end"], bool), np.array(b["boot"], np.float64)
        adv = compute_gae(r, v, g, end, boot, last_value, c["gae_lambda"])
        ret = adv + v
        t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=self.device)  # noqa: E731
        O, TY, Mk = t(np.stack(b["o"])), t(b["ty"], torch.long), t(np.stack(b["m"]), torch.bool)
        A, LP = t(b["a"], torch.long), t(b["logp"])
        ADV, RET = t(adv), t(ret)
        stats = []
        for _ in range(c["epochs"]):
            perm = torch.randperm(n)
            for s in range(0, n, c["minibatch"]):
                i = perm[s: s + c["minibatch"]]
                logits, val = self.net(O[i], TY[i], Mk[i])
                dist = Categorical(logits=logits)
                lp = dist.log_prob(A[i])
                ratio = (lp - LP[i]).exp()
                a_n = (ADV[i] - ADV[i].mean()) / (ADV[i].std() + 1e-8)
                pl = -torch.min(ratio * a_n, ratio.clamp(1 - c["clip"], 1 + c["clip"]) * a_n).mean()
                vl = 0.5 * (val - RET[i]).pow(2).mean()
                # entropy only over valid actions (masked logits give ~0 probability elsewhere)
                ent = dist.entropy().mean()
                loss = pl + c["vf_coef"] * vl - c["ent_coef"] * ent
                self.opt.zero_grad()
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), c["grad_clip"])
                self.opt.step()
                with torch.no_grad():
                    logr = lp - LP[i]
                    kl = ((logr.exp() - 1) - logr).mean()                       # approx KL(old || new)
                    clipf = ((ratio - 1).abs() > c["clip"]).float().mean()
                stats.append((pl.item(), vl.item(), ent.item(), kl.item(), clipf.item(), gnorm.item()))
        self.reset_buffer()
        s = np.mean(stats, 0)
        ev = 1.0 - np.var(ret - v) / np.var(ret) if np.var(ret) > 0 else float("nan")
        return {"policy_loss": s[0], "value_loss": s[1], "entropy": s[2], "approx_kl": s[3],
                "clip_frac": s[4], "grad_norm": s[5], "explained_var": float(ev)}

    def state_dict(self):
        return {"net": self.net.state_dict(), "cfg": self.c}

    def load_state_dict(self, sd):
        self.net.load_state_dict(sd["net"])
