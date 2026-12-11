"""Tables (markdown) and figures from results/summary.csv.

    python -I scripts/03_tables_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#ececec"
CENTRAL = "grid_eps0.6_eta0.5_tau2.0"

ORDER = [
    ("rider", "p=0.5", "Rider-level"),
    ("cluster", "K=72", "Cluster, K=72"),
    ("cluster", "K=24", "Cluster, K=24"),
    ("cluster", "K=6", "Cluster, K=6"),
    ("switchback", "block=60min,lag=0min", "Switchback 1 h, lag 0"),
    ("switchback", "block=60min,lag=60min", "Switchback 1 h, lag 1 h"),
    ("switchback", "block=120min,lag=0min", "Switchback 2 h, lag 0"),
    ("switchback", "block=120min,lag=120min", "Switchback 2 h, lag 2 h"),
    ("switchback", "block=240min,lag=0min", "Switchback 4 h, lag 0"),
    ("switchback", "block=240min,lag=240min", "Switchback 4 h, lag 4 h"),
]
COLOR = {"rider": BLUE, "cluster": ORANGE, "switchback": AQUA}
MARK = {"rider": "o", "cluster": "s", "switchback": "D"}


def label_of(d, v):
    for dd, vv, lab in ORDER:
        if dd == d and vv == v:
            return lab
    return f"{d} {v}"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def design_table(s: pd.DataFrame, cell: str, outcome: str) -> pd.DataFrame:
    g = s[(s.cell == cell) & (s.outcome == outcome)].set_index(["design", "variant"])
    rows = []
    for d, v, lab in ORDER:
        r = g.loc[(d, v)]
        rows.append({
            "Design": lab,
            "Mean estimate (%)": f"{100 * r.mean_est:.2f}",
            "Bias (pp)": f"{100 * r.bias:+.2f}",
            "Relative bias (%)": f"{100 * r.rel_bias:+.0f}" if np.isfinite(r.rel_bias) else "n/a",
            "SD (pp)": f"{100 * r.sd:.2f}",
            "RMSE (pp)": f"{100 * r.rmse:.2f}",
            "Coverage": f"{r.coverage:.2f}",
            "Rejection rate": f"{r.power:.2f}",
        })
    return pd.DataFrame(rows)


def main():
    s = pd.read_csv(RES / "summary.csv")
    gte = json.loads((RES / "gte.json").read_text())
    reps = int(s.reps.max())
    out = []

    out.append(f"## Central cell ({CENTRAL}); global effect on completed trips {100 * gte[CENTRAL]['trips']:.2f}%, "
               f"on gross bookings {100 * gte[CENTRAL]['bookings']:.2f}%; {reps} replications\n")
    out.append("### Completed trips\n")
    out.append(md_table(design_table(s, CENTRAL, "trips")))
    out.append("\n### Gross bookings (rider-paid)\n")
    out.append(md_table(design_table(s, CENTRAL, "bookings")))

    # grid table: relative bias for selected variants, trips
    sel = [ORDER[0], ORDER[1], ORDER[3], ORDER[5], ORDER[7], ORDER[9]]
    grid = s[s.cell.str.startswith("grid") & (s.outcome == "trips")]
    rows = []
    for cell, g in grid.groupby("cell", sort=False):
        r0 = g.iloc[0]
        row = {"eps": r0.demand_elasticity, "eta": r0.supply_elasticity,
               "tau (h)": r0.supply_lag_hours if r0.supply_elasticity > 0 else "-",
               "GTE (%)": f"{100 * gte[cell]['trips']:.2f}"}
        gi = g.set_index(["design", "variant"])
        for d, v, lab in sel:
            row[lab] = f"{100 * gi.loc[(d, v)].rel_bias:+.0f}"
        rows.append(row)
    gt = pd.DataFrame(rows).sort_values(["eps", "eta", "tau (h)"], key=lambda c: c.astype(str))
    out.append("\n## Relative bias (% of the global effect) across the grid, completed trips\n")
    out.append(md_table(gt))

    # coverage across grid
    rows = []
    for cell, g in grid.groupby("cell", sort=False):
        r0 = g.iloc[0]
        row = {"eps": r0.demand_elasticity, "eta": r0.supply_elasticity,
               "tau (h)": r0.supply_lag_hours if r0.supply_elasticity > 0 else "-"}
        gi = g.set_index(["design", "variant"])
        for d, v, lab in sel:
            row[lab] = f"{gi.loc[(d, v)].coverage:.2f}"
        rows.append(row)
    ct = pd.DataFrame(rows).sort_values(["eps", "eta", "tau (h)"], key=lambda c: c.astype(str))
    out.append("\n## Coverage of the global effect by nominal 95% intervals across the grid, completed trips\n")
    out.append(md_table(ct))

    # supplementary cells
    for cell in ("tight_u0.4", "tight_u0.6", "pricecut_passthrough1", "aa_no_discount"):
        if cell not in gte:
            continue
        out.append(f"\n## {cell}; global effect on completed trips {100 * gte[cell]['trips']:.2f}%\n")
        out.append(md_table(design_table(s, cell, "trips")))
    (RES / "tables.md").write_text("\n".join(out) + "\n")

    # ---- Figure 1: central cell sampling distributions ----
    rep = pd.read_csv(RES / "replications.csv.gz")
    rc = rep[(rep.cell == CENTRAL) & (rep.outcome == "trips")]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (d, v, lab) in enumerate(ORDER):
        e = 100 * rc[(rc.design == d) & (rc.variant == v)].est
        lo, hi = np.percentile(e, [2.5, 97.5])
        y = len(ORDER) - 1 - i
        ax.plot([lo, hi], [y, y], color=COLOR[d], lw=2, solid_capstyle="round")
        ax.plot(e.mean(), y, MARK[d], color=COLOR[d], ms=8, mec="white", mew=1.5)
    g = 100 * gte[CENTRAL]["trips"]
    ax.axvline(g, color=INK, lw=1.2, ls="--")
    ax.text(g, len(ORDER) - 0.4, f" global effect {g:.2f}%", color=INK, fontsize=9, va="bottom")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([lab for _, _, lab in ORDER][::-1])
    ax.set_xlabel("Estimated effect on completed trips (%): mean and central 95% of replications", color=INK)
    ax.set_ylim(-0.6, len(ORDER) + 0.2)
    ax.grid(axis="x", color=GRID)
    style(ax)
    fig.text(0.01, 0.005, f"Simulated; central assumptions (demand elasticity 0.6, supply elasticity 0.5, lag 2 h); "
                          f"{reps} replications.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig1_central_estimates.png", dpi=160)
    plt.close(fig)

    # ---- Figure 2: relative bias vs supply lag, by supply elasticity ----
    lines = [ORDER[0], ORDER[2], ORDER[5], ORDER[7], ORDER[9]]
    lcolor = {ORDER[0][2]: BLUE, ORDER[2][2]: ORANGE, ORDER[5][2]: AQUA, ORDER[7][2]: YELLOW, ORDER[9][2]: "#8a63d2"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, eta in zip(axes, (0.5, 1.2)):
        sub = grid[(grid.supply_elasticity == eta) & (grid.demand_elasticity == 0.6)]
        for d, v, lab in lines:
            q = sub[(sub.design == d) & (sub.variant == v)].sort_values("supply_lag_hours")
            ax.plot(q.supply_lag_hours, 100 * q.rel_bias, marker=MARK[d], color=lcolor[lab], lw=2, ms=7,
                    mec="white", mew=1.2, label=lab)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 2, 8])
        ax.set_xticklabels(["0.5", "2", "8"])
        ax.set_xlabel("Supply-response lag (hours)", color=INK)
        ax.set_title(f"Supply elasticity {eta}", loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID)
        style(ax)
    axes[0].set_ylabel("Relative bias (% of global effect)", color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=3, fontsize=8.5)
    fig.text(0.01, 0.005, "Simulated; demand elasticity 0.6; switchback rows use the lag-m estimator.", fontsize=8,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.86))
    fig.savefig(FIG / "fig2_bias_vs_supply_lag.png", dpi=160)
    plt.close(fig)

    # ---- Figure 3: bias-variance: |bias| and SD at the central cell ----
    c = s[(s.cell == CENTRAL) & (s.outcome == "trips")].set_index(["design", "variant"])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for d, v, lab in ORDER:
        r = c.loc[(d, v)]
        ax.plot(100 * r.sd, 100 * r.bias, MARK[d], color=COLOR[d], ms=9, mec="white", mew=1.5)
        off = (6, -11) if lab == "Switchback 4 h, lag 0" else (6, 3)
        ax.annotate(lab, (100 * r.sd, 100 * r.bias), xytext=off, textcoords="offset points", fontsize=8,
                    color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Standard deviation of the estimate (pp)", color=INK)
    ax.set_ylabel("Bias (pp)", color=INK)
    ax.grid(color=GRID)
    style(ax)
    fig.text(0.01, 0.005, "Simulated; central assumptions; completed trips.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig3_bias_vs_sd.png", dpi=160)
    plt.close(fig)
    print((RES / "tables.md").read_text())


if __name__ == "__main__":
    sys.exit(main())
