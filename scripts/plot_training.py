"""Learning curves and training diagnostics from one or more runs.

    python scripts/plot_training.py runs/dqn_s0 runs/ppo_s0 --out runs/learning_curves.png

Writes <out> (response time, training and validation) and <out stem>_diagnostics.png
(action behaviour and algorithm diagnostics).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

DIAG = [  # (column, title, which algorithm)
    ("share_dispatch_nearest", "Share of dispatches sending the nearest ambulance", None),
    ("share_redeploy_home", "Share of redeployments to the home station", None),
    ("share_redeploy_nearest", "Share of redeployments to the nearest station", None),
    ("n_redirects", "Relocating ambulances diverted to calls (per day)", None),
    ("td_loss", "DQN: TD loss (Huber)", "dqn"),
    ("mean_q", "DQN: mean Q(s, a) in training batches", "dqn"),
    ("value_loss", "PPO: value loss", "ppo"),
    ("approx_kl", "PPO: approximate KL per update", "ppo"),
    ("clip_frac", "PPO: clip fraction", "ppo"),
    ("explained_var", "PPO: explained variance of the value function", "ppo"),
    ("entropy", "PPO: policy entropy", "ppo"),
    ("grad_norm", "Gradient norm (before clipping)", None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="runs/learning_curves.png")
    ap.add_argument("--smooth", type=int, default=10)
    a = ap.parse_args()
    logs = {Path(r).name: (pd.read_csv(Path(r) / "train_log.csv"), Path(r)) for r in a.runs}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, (tr, r) in logs.items():
        axes[0].plot(tr["day"], tr["mean_rt_all"].rolling(a.smooth, min_periods=1).mean(), label=name)
        vf = r / "val_log.csv"
        if vf.exists() and vf.stat().st_size:
            va = pd.read_csv(vf)
            axes[1].plot(va["day"], va["mean_rt_all"], marker="o", label=name)
    axes[0].set_title(f"Training days: mean response time ({a.smooth}-day average)")
    axes[1].set_title("Validation days: mean response time (greedy policy)")
    for ax in axes:
        ax.set_xlabel("training day")
        ax.set_ylabel("minutes")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print("wrote", out)

    panels = [d for d in DIAG if any(d[0] in tr.columns and tr[d[0]].notna().any() for tr, _ in logs.values())]
    if not panels:
        return
    ncol = 3
    nrow = (len(panels) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.4 * nrow), squeeze=False)
    for ax, (col, title, _) in zip(axes.ravel(), panels):
        for name, (tr, _) in logs.items():
            if col in tr.columns and tr[col].notna().any():
                s = tr[["day", col]].dropna()
                ax.plot(s["day"], s[col].rolling(a.smooth, min_periods=1).mean(), label=name)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("training day")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    dpath = out.with_name(out.stem + "_diagnostics" + out.suffix)
    fig.savefig(dpath, dpi=110)
    print("wrote", dpath)


if __name__ == "__main__":
    main()
