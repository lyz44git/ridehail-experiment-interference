"""Noise-free paths that show the carryover mechanism: active supply relative to global control under a
2-hour switchback, for a short and a long supply-response lag. Writes figures/fig4_carryover_paths.png."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from interference import Params, load_calibration, simulate  # noqa: E402
from interference import designs  # noqa: E402

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"


def main():
    cal = load_calibration()
    base = Params(utilization=0.5, supply_elasticity=1.2, noise=False, n_days=14)
    T = base.n_days * 144
    W = designs.switchback_path(T, 12, np.random.default_rng(5))
    days = 2
    t = np.arange(days * 144) / 6.0
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.2), sharex=True)
    for ax, tau in zip(axes, (0.5, 8.0)):
        p = replace(base, supply_lag_hours=tau)
        ctrl = simulate(cal, p, 0.0, 0)
        glob = simulate(cal, p, 1.0, 0)
        sb = simulate(cal, p, designs.switchback_share(W, cal.Z), 0)
        n = days * 144
        for k in range(n):
            if W[k]:
                ax.axvspan(t[k], t[k] + 1 / 6, color="#e8e8e8", lw=0)
        ax.plot(t, 100 * (glob.supply_t[:n] / ctrl.supply_t[:n] - 1), color=BLUE, lw=2, label="Global treatment")
        ax.plot(t, 100 * (sb.supply_t[:n] / ctrl.supply_t[:n] - 1), color=ORANGE, lw=2,
                label="2-hour switchback")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_ylabel("Active drivers vs\nglobal control (%)", color=INK)
        ax.set_title(f"Supply-response lag {tau:g} h (supply elasticity 1.2)", loc="left", fontsize=10, color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#ececec", lw=0.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=2, fontsize=9)
    axes[1].set_xlabel("Hours from experiment start (shaded: treated blocks)")
    fig.text(0.01, 0.005, "Simulated, noise-free paths; parameters are assumptions, not estimates.", fontsize=8,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    out = ROOT / "figures" / "fig4_carryover_paths.png"
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
