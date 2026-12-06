"""J1 B8 figure: selector MAE by population (internal class A).

Small multiples: rows are populations (represented-family test agents; all
original test agents), columns are domain x target. Each panel is a dot plot of
MAE per selector for the two readouts. Random is the draw-averaged per-agent
MAE with a thin p5-p95 range of the 100 draw-level MAEs. Writes PNG, SVG and
the exact source rows.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "rebuttal_20261027"
SELECTORS = [("rulereveal", "RuleReveal"), ("unweighted_disagreement", "Unweighted"),
             ("score_profile_coreset", "Score-profile coreset"), ("random", "Random (100 draws)"),
             ("max_average_regret", "Max. mean regret"), ("kcenter", "Feature k-center"),
             ("facility_location", "Feature facility loc.")]
READOUTS = [("action_signature", "Action signature", "#2a78d6", "o"),
            ("score_nn_l1", "Regret vector (L1)", "#eb6834", "D")]
POPULATIONS = [("represented_family_test", "Represented-family test agents (56 / 55)"),
               ("all_original_test", "All test agents (60 / 61)")]
PANELS = [("subset", "matched_deployment"), ("subset", "shifted_deployment"),
          ("scheduling", "matched_deployment"), ("scheduling", "shifted_deployment")]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def main():
    summary = pd.read_csv(RESULTS / "cross_selector_summary.csv", float_precision="round_trip")
    draws = pd.read_csv(RESULTS / "random_draw_distribution.csv", float_precision="round_trip")
    rows = summary[(summary.budget == 8) & summary.method.isin([m for m, _ in SELECTORS])
                   & summary.population.isin([p for p, _ in POPULATIONS])]
    source = rows[["domain", "target", "population", "method", "readout", "agent_count", "mae"]].copy()
    spread = (draws[draws.budget == 8].groupby(["domain", "target", "population", "readout"]).mae
              .quantile([.05, .95]).unstack().rename(columns={.05: "random_draw_p05", .95: "random_draw_p95"}).reset_index())
    source = source.merge(spread.assign(method="random"), on=["domain", "target", "population", "readout", "method"], how="left")
    source.to_csv(RESULTS / "figure_source_b8_by_population.csv", index=False, float_format="%.17g", lineterminator="\n")

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), facecolor=SURFACE)
    labels = [label for _, label in SELECTORS]
    for r, (population, population_label) in enumerate(POPULATIONS):
        for c, (domain, target) in enumerate(PANELS):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            ax.axhspan(-0.5, 0.5, color="#f0efec", zorder=0)
            cell = source[(source.population == population) & (source.domain == domain) & (source.target == target)]
            for k, (readout, _, color, marker) in enumerate(READOUTS):
                offset = -0.14 if k == 0 else 0.14
                for i, (method, _) in enumerate(SELECTORS):
                    row = cell[(cell.method == method) & (cell.readout == readout)].iloc[0]
                    if method == "random":
                        ax.plot([row.random_draw_p05, row.random_draw_p95], [i + offset] * 2, color=color, lw=1.2, alpha=.55, zorder=2)
                    ax.scatter(row.mae, i + offset, s=46, color=color, marker=marker, edgecolors=SURFACE, linewidths=1.5, zorder=3)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels if c == 0 else [])
            if c == 0:
                ax.get_yticklabels()[0].set_fontweight("bold")
            ax.set_ylim(len(labels) - 0.5, -0.5)
            ax.grid(axis="x", color=GRID, lw=.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.set_xlim(left=0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.4g}"))
            if r == 0:
                ax.set_title(f"{domain.capitalize()} / {target.split('_')[0]}", fontsize=10.5, color=INK, pad=8)
            if r == 1:
                ax.set_xlabel("Mean absolute prediction error")
        axes[r, 0].annotate(population_label, xy=(-0.42, 1.17 if r == 0 else 1.05), xycoords="axes fraction", fontsize=10, fontweight="bold", color=INK)
    handles = [plt.Line2D([], [], ls="", marker=m, color=col, markersize=7, label=lab) for _, lab, col, m in READOUTS]
    handles.append(plt.Line2D([], [], color=MUTED, lw=1.2, alpha=.55, label="Random: p5–p95 of 100 draw MAEs"))
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.99, 0.995))
    fig.suptitle("B = 8 downstream prediction across selectors, by test population", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.01, 0.005, "Internal class A reanalysis of submitted observations; same predictor, budget and reference targets for every selector. "
             "Lower is better. x-axes differ by panel.\nOutside-family agents (4 subset / 6 scheduling) drive the all-agent row. "
             "Source: results/rebuttal_20261027/figure_source_b8_by_population.csv.", fontsize=8, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95), h_pad=3.4)
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "cross_selector_b8_by_population.png", dpi=170, facecolor=SURFACE)
    fig.savefig(out / "cross_selector_b8_by_population.svg", facecolor=SURFACE)
    print(f"wrote {out / 'cross_selector_b8_by_population.png'}")


if __name__ == "__main__":
    main()
