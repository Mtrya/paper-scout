"""Finalize training figures: inject the kla/kla_p0 loss series recorded in
the first (crashed) run's log, then redraw the three training figures with
all three arms.

The kla/kla_p0 loss series below are measured values from the original run
log (printed every 100 steps); the arm crash only lost the JSON record, not
the measurements. gla's full series is already in train_results.json.

Run (workspace root):
  code/kla-env/bin/python runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/finalize_figs.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PKG = Path("runs/2026-12-12-kla-wm4vla/kla-2602.10743")
OUT_DIR = PKG / "code/results"
ASSET_DIR = Path("runs/2026-12-12-kla-wm4vla/assets")

MEASURED_LOSSES = {
    "kla": [2.0842, 2.1051, 1.8718, 1.7333, 1.2024, 1.0530, 0.9698, 0.9450, 0.7818, 0.6751],
    "kla_p0": [2.0949, 1.9754, 1.6228, 1.3423, 1.0402, 1.1007, 1.1342, 1.0929, 1.1156, 0.9450],
}


def main():
    data = json.loads((OUT_DIR / "train_results.json").read_text())
    for name, losses in MEASURED_LOSSES.items():
        if name in data and not data[name].get("losses"):
            data[name]["losses"] = losses
            data[name]["losses_note"] = ("recorded every 100 steps in the original "
                                         "run log (JSON was lost in the crashed "
                                         "first attempt; values are as printed)")
    (OUT_DIR / "train_results.json").write_text(json.dumps(data, indent=2))

    # training curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, out in data.items():
        ls = out.get("losses") or []
        if ls:
            xs = np.arange(100, 100 * (len(ls) + 1), 100)[: len(ls)] if len(ls) == 10 else np.arange(1, len(ls) + 1)
            ax.plot(xs, ls, label=name, lw=1.3)
    ax.set_xlabel("step")
    ax.set_ylabel("query CE loss")
    ax.set_yscale("log")
    ax.set_title("In-context recall with conflicting re-writes (T=96, d_model=64, CPU)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "train_curves.png", dpi=150)
    plt.close(fig)

    # accuracy bars
    fig, ax = plt.subplots(figsize=(6.5, 4))
    names = list(data)
    clean = [data[n]["acc"]["clean"] for n in names]
    rew = [data[n]["acc"]["rewritten"] for n in names]
    xp = np.arange(len(names))
    ax.bar(xp - 0.18, clean, 0.36, label="clean keys")
    ax.bar(xp + 0.18, rew, 0.36, label="rewritten keys (needs overwrite)")
    ax.axhline(0.125, ls="--", lw=0.8, color="gray", label="chance 1/8")
    ax.set_xticks(xp, names)
    ax.set_ylabel("query accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Latest-value retrieval after conflict (256 eval sequences)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "train_accuracy.png", dpi=150)
    plt.close(fig)

    # spectra
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, out in data.items():
        if out.get("spec_lam"):
            axes[0].semilogy(out["spec_lam"], marker="o", ms=3, label=name)
            axes[1].semilogy(out["spec_mu"], marker="o", ms=3, label=name)
    axes[0].set_title("SVD spectrum of posterior precision Λ (M×S)")
    axes[1].set_title("SVD spectrum of posterior mean state μ (M×S)")
    for ax in axes:
        ax.set_xlabel("singular value index")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "train_spectra.png", dpi=150)
    plt.close(fig)

    for name, out in data.items():
        dyn = out.get("dynamics")
        extra = (f" a_bar~{dyn['a_bar_mean']:.3f} p~{dyn['p_mean']:.4g} "
                 f"lam*~{dyn['lam_star_mean']:.3g}") if dyn else ""
        print(f"RESULT {name}: acc={out['acc']}{extra}")


if __name__ == "__main__":
    main()
