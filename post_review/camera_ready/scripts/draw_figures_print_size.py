"""Draw Figures 1 and 2 at their printed size, with lettering of at least 9 pt.

The AAAI formatting rules ask for at least nine-point type inside figures, a
contrast ratio above 4.5:1, and figures that survive greyscale printing. The
figures of the submitted paper were drawn larger than the page and scaled
down, which left their lettering at 4 to 7 pt. This script draws the same data
on a canvas that is exactly as wide as the text block (7.0 in), so the file is
placed at its natural size (\\includegraphics[width=\\textwidth]) and every
letter is printed at the size set here.

What is drawn is unchanged: the same series, points, bands, counts, means,
standard errors and thresholds, read from the two source-data files.
Only the presentation differs:
  * every label is 9 pt or larger, and no label is written in a data colour;
  * the orange and the grey are darker (contrast with white 4.9:1 and 5.1:1;
    the blue is unchanged at 5.2:1);
  * Figure 1: panels (a) and (b) share one vertical axis; decade ticks are
    written out (0.0001 rather than a power of ten with a small exponent);
    line markers sit at B = 1, 2, 4, 8, 16 (the lines still pass through
    every budget from 1 to 16); the two lines of panel (c) are solid with
    different markers, so that the parity line is the only dashed line;
  * Figure 2: one bubble-size scale for both domains (area linear in the
    count, as before); the count is printed above each bubble; the three
    risk curves are labelled at their right ends and have three different
    line styles, so the figure can be read without colour.

Inputs
  --fig1-data  fig_efficiency_source_data.json    (make_fig1_source_data.py)
  --fig2-data  fig_outoflibrary_source_data.json  (render_fig2_camera_ready.py)
  --out        output directory; writes fig_efficiency.pdf/.png and
               fig_outoflibrary.pdf/.png

The PDF files embed the plotting library's fonts. The copies used in the paper
have their text converted to outlines with tools/outline_fonts.py.

Usage
  python draw_figures_print_size.py --fig1-data <json> --fig2-data <json> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.text  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

# ---- page geometry and type -------------------------------------------------
TEXTWIDTH_IN = 7.0            # \textwidth of aaai2027.sty
FIG1_HEIGHT_IN = 1.69
FIG2_HEIGHT_IN = 2.43
FS = 9.0                      # every label
FS_HEAD = 9.5                 # panel headings

INK = "#1a1a1a"               # all text
AXIS = "#4d4d4d"
GRID = "#e3e3e3"
BLUE = "#0072B2"              # contrast with white 5.2:1
ORANGE = "#BF4E00"            # 4.9:1 (the submitted figures used #D55E00, 3.9:1)
GREY = "#6E6E6E"              # 5.1:1 (was #7A7A7A, 4.3:1)

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "font.size": FS,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.labelsize": FS,
    "ytick.labelsize": FS,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.2,
    "lines.markeredgewidth": 0.0,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 100,
    "savefig.dpi": 400,
}


class Canvas:
    """A figure whose axes are placed in points from the lower left corner."""

    def __init__(self, width_in: float, height_in: float):
        self.w = width_in * 72.0
        self.h = height_in * 72.0
        self.fig = plt.figure(figsize=(width_in, height_in))

    def axes(self, left: float, bottom: float, width: float, height: float, **kw):
        return self.fig.add_axes([left / self.w, bottom / self.h, width / self.w, height / self.h], **kw)

    def text(self, x: float, y: float, s: str, **kw):
        kw.setdefault("fontsize", FS)
        kw.setdefault("color", INK)
        return self.fig.text(x / self.w, y / self.h, s, **kw)

    def heading(self, x: float, y: float, tag: str, title: str):
        label = (r"$\mathbf{%s}$ " % tag if tag else "") + title
        return self.text(x, y, label, fontsize=FS_HEAD, ha="left", va="baseline")

    def check_text(self) -> int:
        """Every visible label must be 9 pt or larger and lie inside the canvas."""
        self.fig.canvas.draw()                     # settle label positions before measuring
        renderer = self.fig.canvas.get_renderer()
        px_w, px_h = self.fig.get_size_inches() * self.fig.dpi
        count = 0
        for artist in self.fig.findobj(matplotlib.text.Text):
            if not artist.get_visible() or not artist.get_text().strip():
                continue
            count += 1
            if artist.get_fontsize() < FS - 1e-9:
                raise SystemExit("label below %.1f pt: %r" % (FS, artist.get_text()))
            box = artist.get_window_extent(renderer)
            if box.x0 < -0.5 or box.y0 < -0.5 or box.x1 > px_w + 0.5 or box.y1 > px_h + 0.5:
                raise SystemExit("label outside the canvas: %r" % artist.get_text())
        return count

    def save(self, out: Path, stem: str):
        self.labels_checked = self.check_text()
        self.fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None})
        self.fig.savefig(out / f"{stem}.png")
        plt.close(self.fig)


def plain(value: float) -> str:
    """0.0001 rather than 1e-04."""
    return f"{value:.10f}".rstrip("0").rstrip(".")


# =============================================================================
# Figure 1
# =============================================================================
METHODS = (
    # key, label, colour, marker, line style, marker size
    ("random", "Random", GREY, "^", (0, (1.2, 1.4)), 4.6),
    ("rulereveal_direct", "RuleReveal", BLUE, "o", "-", 4.2),
    ("unweighted_disagreement", "Unweighted disagreement", ORANGE, "s", (0, (4.2, 1.8)), 3.9),
)
MARKED_BUDGETS = (1, 2, 4, 8, 16)


def draw_figure1(data: dict, out: Path) -> dict:
    rows = data["figure1_ambiguity_rows"]
    pen = data["figure1_penalty_rows"]
    cv = Canvas(TEXTWIDTH_IN, FIG1_HEIGHT_IN)
    top, bottom = 14.5, 38.5                       # points above and below the plots
    ph = cv.h - top - bottom
    left_a, w_ab, gap_ab, gap_bc, w_c, right = 57.0, 134.0, 11.0, 49.0, 113.0, 6.0
    assert abs(left_a + 2 * w_ab + gap_ab + gap_bc + w_c + right - cv.w) < 0.6
    left_b = left_a + w_ab + gap_ab
    left_c = left_b + w_ab + gap_bc

    ax_a = cv.axes(left_a, bottom, w_ab, ph)
    ax_b = cv.axes(left_b, bottom, w_ab, ph)
    ax_c = cv.axes(left_c, bottom, w_c, ph)

    drawn = {}
    lows, highs = [], []
    for ax, domain in ((ax_a, "subset"), (ax_b, "scheduling")):
        for key, _label, colour, marker, style, msize in METHODS:
            pts = sorted((r["budget"], r) for r in rows if r["domain"] == domain and r["method"] == key and r["budget"] >= 1)
            xs = [b for b, _ in pts]
            ys = [r["residual_weighted_ambiguity"] for _, r in pts]
            band = [(b, r["residual_se_lower"], r["residual_se_upper"]) for b, r in pts
                    if r["residual_se_lower"] is not None and r["residual_se_upper"] is not None]
            if band:
                ax.fill_between([b[0] for b in band], [b[1] for b in band], [b[2] for b in band],
                                color=colour, alpha=0.22, linewidth=0, zorder=2)
                lows += [b[1] for b in band]
                highs += [b[2] for b in band]
            ax.plot(xs, ys, color=colour, linestyle=style, zorder=3, solid_capstyle="round")
            mk = [(x, y) for x, y in zip(xs, ys) if x in MARKED_BUDGETS]
            ax.plot([m[0] for m in mk], [m[1] for m in mk], linestyle="none", marker=marker, color=colour,
                    markersize=msize, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
            lows += ys
            highs += ys
            drawn[f"{domain}:{key}"] = list(zip(xs, ys))
    lo_dec = math.floor(math.log10(min(lows)))
    hi_dec = math.ceil(math.log10(max(highs)))
    decades = [10.0 ** e for e in range(lo_dec + 1, hi_dec)]
    for ax in (ax_a, ax_b):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(0.88, 18.2)
        ax.set_ylim(min(lows) / 2.2, max(highs) * 1.9)
        ax.xaxis.set_major_locator(FixedLocator(MARKED_BUDGETS))
        ax.xaxis.set_major_formatter(lambda v, _p: f"{int(round(v))}")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator(decades))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(True, which="major")
        ax.set_xlabel("Menu budget $B$", labelpad=2.0)
    ax_a.yaxis.set_major_formatter(lambda v, _p: plain(v))
    ax_b.yaxis.set_major_formatter(NullFormatter())
    ax_b.tick_params(axis="y", length=0)
    ax_a.set_ylabel("Residual ambiguity", labelpad=3.0)

    # Both lines are solid, so that the parity line is the only dashed line of the panel (the caption calls
    # it "the dashed line"). They differ in marker shape and in filled against open markers, which reads
    # without colour; listed in the order of the line ends.
    domain_style = {"subset": (ORANGE, "s", 3.9, {"markerfacecolor": ORANGE, "markeredgecolor": "white",
                                                  "markeredgewidth": 0.5}),
                    "scheduling": (BLUE, "o", 4.4, {"markerfacecolor": "white", "markeredgecolor": BLUE,
                                                    "markeredgewidth": 1.3})}
    handles_c = []
    for domain in ("subset", "scheduling"):
        colour, marker, msize, face = domain_style[domain]
        pts = sorted((r["budget"], r["wrong_regime_penalty_ratio"]) for r in pen if r["domain"] == domain)
        ax_c.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, linestyle="-", marker=marker,
                  markersize=msize, zorder=3, clip_on=False, **face)
        handles_c.append(Line2D([], [], color=colour, linestyle="-", marker=marker, markersize=msize,
                                label=domain.capitalize(), **face))
        drawn[f"penalty:{domain}"] = pts
    ax_c.axhline(1.0, color=AXIS, linewidth=0.8, linestyle=(0, (5, 3)), zorder=1)
    ax_c.set_xscale("log", base=2)
    ax_c.set_xlim(3.55, 17.6)
    ax_c.set_ylim(0.72, 3.62)
    ax_c.xaxis.set_major_locator(FixedLocator([4, 8, 16]))
    ax_c.xaxis.set_major_formatter(lambda v, _p: f"{int(round(v))}")
    ax_c.xaxis.set_minor_locator(NullLocator())
    ax_c.yaxis.set_major_locator(FixedLocator([1, 2, 3]))
    ax_c.yaxis.set_major_formatter(lambda v, _p: f"{int(round(v))}")
    ax_c.grid(True, which="major")
    ax_c.set_xlabel("Menu budget $B$", labelpad=2.0)
    ax_c.set_ylabel("Penalty ratio", labelpad=3.0)
    ax_c.annotate("parity", xy=(1.0, 1.0), xycoords=("axes fraction", "data"), xytext=(-1.5, 2.0),
                  textcoords="offset points", ha="right", va="bottom", fontsize=FS, color=INK)
    ax_c.legend(handles=handles_c, loc="upper left", bbox_to_anchor=(0.0, 1.04), frameon=False, fontsize=FS,
                handlelength=2.2, handletextpad=0.5, labelspacing=0.25, borderpad=0.0, borderaxespad=0.3)

    head_y = cv.h - 10.2
    cv.heading(left_a, head_y, "(a)", "Subset")
    cv.heading(left_b, head_y, "(b)", "Scheduling")
    cv.heading(left_c - 34.0, head_y, "(c)", "Wrong-regime penalty")

    handles = [Line2D([], [], color=c, linestyle=s, marker=m, markersize=ms, markeredgecolor="white",
                      markeredgewidth=0.5, label=lab) for _k, lab, c, m, s, ms in METHODS]
    cv.fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=FS, handlelength=2.6,
                  handletextpad=0.5, columnspacing=1.8, borderpad=0.0, borderaxespad=0.0,
                  bbox_to_anchor=((left_a + w_ab + gap_ab / 2.0) / cv.w, 2.6 / cv.h))
    cv.save(out, "fig_efficiency")
    return drawn


# =============================================================================
# Figure 2
# =============================================================================
ORIGINS = (
    # key, row label lines, marker of the mean
    ("in_library_family", ("Represented", "family"), "D"),
    ("outside_family", ("Outside-family",), "s"),
    ("deployed_algorithm", ("External",), "o"),
    ("llm", ("LLM",), "^"),
)
DOMAINS = (("subset", "Subset", ORANGE), ("scheduling", "Scheduling", BLUE))
BUBBLE_MIN_AREA = 13.0        # points^2, a count of one
BUBBLE_MAX_AREA = 118.0       # the largest count in the figure
RISK_SERIES = (
    # domain, population, label lines, colour, marker, line style, marker size
    # The marker follows the population as in panel (a) (circle external, triangle LLM) and the colour the
    # domain; the three line styles differ so that the curves can be told apart without colour.
    ("subset", "llm", ("Subset", "LLM"), ORANGE, "^", (0, (4.2, 1.8)), 4.8),
    ("scheduling", "deployed_algorithm", ("Scheduling", "external"), BLUE, "o", (0, (5.0, 1.5, 1.2, 1.5)), 4.2),
    ("subset", "deployed_algorithm", ("Subset", "external"), ORANGE, "o", "-", 4.2),
)


def mean_and_se(values: list) -> tuple:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    return mean, (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5 / n ** 0.5


def draw_figure2(data: dict, out: Path) -> dict:
    nov = data["figure2_novelty_rows"]
    risk = data["figure2_risk_coverage_rows"]
    cv = Canvas(TEXTWIDTH_IN, FIG2_HEIGHT_IN)
    top, bottom = 15.0, 26.5
    ph = cv.h - top - bottom
    labels_w, facet_w, facet_gap, gap_b, w_b, right = 74.0, 112.0, 9.0, 50.0, 88.0, 59.0
    assert abs(labels_w + 2 * facet_w + facet_gap + gap_b + w_b + right - cv.w) < 0.6
    n_rows = len(ORIGINS)
    row_h = ph / n_rows
    x_lo, x_hi = -0.085, 1.075
    per_unit = facet_w / (x_hi - x_lo)             # points per unit of novelty

    groups = {}
    thresholds = {}
    for r in nov:
        groups.setdefault((r["domain"], r["origin"]), []).append(r["novelty_score"])
        if r.get("threshold") is not None:
            thresholds.setdefault(r["domain"], r["threshold"])
    max_count = max(max(Counter(v).values()) for v in groups.values())

    def area(count: int) -> float:
        return BUBBLE_MIN_AREA + (count - 1) / (max_count - 1) * (BUBBLE_MAX_AREA - BUBBLE_MIN_AREA)

    # vertical positions inside one row, in points below the row's top edge
    bubble_dy = 10.6 + math.sqrt(BUBBLE_MAX_AREA / math.pi)
    mean_dy = row_h - 4.6
    drawn = {"bubbles": {}, "means": {}, "thresholds": thresholds, "risk": {}}

    for d_index, (domain, title, colour) in enumerate(DOMAINS):
        left = labels_w + d_index * (facet_w + facet_gap)
        ax = cv.axes(left, bottom, facet_w, ph)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(ph, 0)                          # y in points from the top of the plot
        ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
        ax.xaxis.set_major_formatter(lambda v, _p: f"{v:g}")
        ax.yaxis.set_major_locator(NullLocator())
        ax.spines["left"].set_visible(False)
        ax.grid(True, axis="x")
        for k in range(1, n_rows):
            ax.axhline(k * row_h, color=GRID, linewidth=0.5, zorder=0)
        ax.set_xlabel("Novelty score", labelpad=2.0)
        # facet title with a dot in the domain's colour: the key to the colours of both panels
        title_x = left + (0.5 - x_lo) * per_unit + 5.0
        cv.text(title_x, cv.h - 10.2, title, fontsize=FS_HEAD, ha="center", va="baseline")
        title_w = {"Subset": 32.8, "Scheduling": 52.4}.get(title, 6.0 * len(title))
        cv.fig.add_artist(Line2D([(title_x - title_w / 2.0 - 6.5) / cv.w], [(cv.h - 6.9) / cv.h], marker="o",
                                 markersize=5.4, markerfacecolor=colour, markeredgecolor=colour, alpha=1.0,
                                 linestyle="none", transform=cv.fig.transFigure))

        thr = thresholds[domain]
        ax.plot([thr, thr], [1.5, ph], color=AXIS, linewidth=0.9, linestyle=(0, (4, 2.5)), zorder=1)
        ax.annotate("threshold", xy=(thr, bubble_dy), xytext=(4.0, 0.0), textcoords="offset points",
                    ha="left", va="center", fontsize=FS, color=INK)

        for row, (origin, _lines, marker) in enumerate(ORIGINS):
            values = groups.get((domain, origin))
            if not values:
                continue
            y0 = row * row_h
            counts = sorted(Counter(values).items())
            drawn["bubbles"][f"{domain}:{origin}"] = counts
            ax.scatter([s for s, _ in counts], [y0 + bubble_dy] * len(counts), s=[area(c) for _, c in counts],
                       facecolor=colour, alpha=0.42, linewidths=0, zorder=2)
            ax.scatter([s for s, _ in counts], [y0 + bubble_dy] * len(counts), s=[area(c) for _, c in counts],
                       facecolor="none", edgecolor=colour, linewidths=0.7, zorder=3)
            # count above each bubble; neighbouring labels are nudged apart when they would touch
            boxes = []
            for s, c in counts:
                width = 5.73 * len(str(c)) * FS / 9.0
                boxes.append([s * per_unit, width, math.sqrt(area(c) / math.pi), c, s])
            for i in range(len(boxes) - 1):
                a, b = boxes[i], boxes[i + 1]
                free = (b[0] - b[1] / 2.0) - (a[0] + a[1] / 2.0)
                if free < 3.2:
                    shift = (3.2 - free) / 2.0
                    a[0] -= shift
                    b[0] += shift
            for x_pt, _w, radius, c, s in boxes:
                ax.annotate(str(c), xy=(s, y0 + bubble_dy), xytext=(x_pt - s * per_unit, radius + 1.3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=FS, color=INK, zorder=5,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
            mean, se = mean_and_se(values)
            drawn["means"][f"{domain}:{origin}"] = (mean, se, len(values))
            ax.plot([mean - se, mean + se], [y0 + mean_dy] * 2, color=colour, linewidth=1.3, zorder=3,
                    solid_capstyle="butt")
            ax.plot([mean], [y0 + mean_dy], marker=marker, markersize=5.2, color=colour, markeredgecolor="white",
                    markeredgewidth=0.5, linestyle="none", zorder=4)

    # shared row labels, with the two counts (subset / scheduling)
    for row, (origin, lines, _marker) in enumerate(ORIGINS):
        ns = []
        for domain, _t, _c in DOMAINS:
            values = groups.get((domain, origin))
            ns.append(str(len(values)) if values else chr(0x2013))   # en dash: no such population
        text = "\n".join(lines + ("(%s / %s)" % tuple(ns),))
        y_mid = bottom + ph - (row + 0.5) * row_h
        cv.text(labels_w - 6.5, y_mid, text, ha="right", va="center", linespacing=1.12)
    cv.heading(0.8, cv.h - 10.2, "(a)", "Novelty by origin")

    # panel (b)
    left_b = labels_w + 2 * facet_w + facet_gap + gap_b
    ax = cv.axes(left_b, bottom, w_b, ph)
    y_max = 0.0
    ends = []
    for domain, population, lines, colour, marker, style, msize in RISK_SERIES:
        rows = sorted((r for r in risk if r["domain"] == domain and r["population"] == population
                       and r["accepted_mae"] is not None), key=lambda r: (r["coverage"], r["threshold"]))
        xs = [r["coverage"] for r in rows]
        ys = [r["accepted_mae"] for r in rows]
        lo = [r["accepted_mae"] - (r.get("accepted_mae_se") or 0.0) for r in rows]
        hi = [r["accepted_mae"] + (r.get("accepted_mae_se") or 0.0) for r in rows]
        if any(r.get("accepted_mae_se") is not None for r in rows):
            ax.fill_between(xs, lo, hi, color=colour, alpha=0.16, linewidth=0, zorder=2)
        ax.plot(xs, ys, color=colour, linestyle=style, zorder=3)
        ax.plot(xs, ys, linestyle="none", marker=marker, markersize=msize, color=colour, markeredgecolor="white",
                markeredgewidth=0.5, zorder=4, clip_on=False)
        y_max = max(y_max, max(hi))
        ends.append((ys[-1], lines))
        drawn["risk"][f"{domain}:{population}"] = list(zip(xs, ys, lo, hi))
    ax.set_xlim(0, 103)
    ax.set_ylim(0, math.ceil(y_max * 20) / 20.0 + 0.02)
    ax.xaxis.set_major_locator(FixedLocator([0, 50, 100]))
    ax.yaxis.set_major_locator(FixedLocator([0, 0.1, 0.2, 0.3, 0.4]))
    ax.yaxis.set_major_formatter(lambda v, _p: f"{v:g}")
    ax.grid(True)
    ax.set_xlabel("Coverage (%)", labelpad=2.0)
    ax.set_ylabel("Accepted MAE", labelpad=3.0)
    for y_end, lines in ends:
        ax.annotate("\n".join(lines), xy=(100, y_end), xytext=(6.0, 0.0), textcoords="offset points",
                    ha="left", va="center", fontsize=FS, color=INK, linespacing=1.12, annotation_clip=False)
    cv.heading(left_b - 33.0, cv.h - 10.2, "(b)", "Selective risk")
    cv.save(out, "fig_outoflibrary")
    return drawn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig1-data")
    ap.add_argument("--fig2-data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RC):
        if args.fig1_data:
            d = draw_figure1(json.loads(Path(args.fig1_data).read_text(encoding="utf-8")), out)
            print("Figure 1: %d series drawn -> %s" % (len(d), out / "fig_efficiency.pdf"))
        if args.fig2_data:
            d = draw_figure2(json.loads(Path(args.fig2_data).read_text(encoding="utf-8")), out)
            print("Figure 2: %d bubble rows, %d risk series -> %s"
                  % (len(d["bubbles"]), len(d["risk"]), out / "fig_outoflibrary.pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
