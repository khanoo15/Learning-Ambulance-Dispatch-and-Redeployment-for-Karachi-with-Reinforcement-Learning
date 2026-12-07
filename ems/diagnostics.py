"""Action-behaviour statistics, recorded for each decision before env.step()."""
from __future__ import annotations

import numpy as np

from .simulator import RELOC

ACTION_KEYS = ["n_dispatch", "n_redeploy", "share_dispatch_nearest", "share_redeploy_home",
               "share_redeploy_nearest", "n_redirects"]


class ActionStats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.nd = self.nr = self.near = self.home = self.rnear = self.redir = 0

    def record(self, env, action: int):
        d = env.dec
        if d.kind == "D":
            self.nd += 1
            self.near += int(action == 0)
            amb = env.sim.ambs[d.cand[action][0]]
            self.redir += int(amb.status == RELOC)       # relocating ambulance diverted to a call
        else:
            self.nr += 1
            self.home += int(action == d.amb.home)
            nearest = int(np.argmin(np.where(d.st_mask, d.st_tt, np.inf)))
            self.rnear += int(action == nearest)

    def summary(self) -> dict:
        return {
            "n_dispatch": self.nd,
            "n_redeploy": self.nr,
            "share_dispatch_nearest": self.near / self.nd if self.nd else float("nan"),
            "share_redeploy_home": self.home / self.nr if self.nr else float("nan"),
            "share_redeploy_nearest": self.rnear / self.nr if self.nr else float("nan"),
            "n_redirects": self.redir,
        }
