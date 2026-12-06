"""The single, shared visual style for every rendered paper-bundle figure
and table.

Every chart in every bundle goes through this module, so a reader flipping
between Figure 1, Figure 2 and the robustness tables sees one consistent
system -- the conventions the NeurIPS/AAAI reference figures follow: small
plain type, a deliberate colorblind-safe SEMANTIC palette (a name always
means the same color everywhere it appears, never an arbitrary index), a
distinct marker/linestyle per series (so series survive grayscale printing
and photocopying), round tick values, a faint solid grid, and compact
frameless legends -- either one shared legend per multi-panel figure or a
small in-axes legend, never a legend that competes visually with the data.

Reproducibility (this module exists as much for this as for looks):

* Fonts. matplotlib's bundled DejaVu ships inside the matplotlib wheel and
  is byte-identical on every deployment target, so figure bytes do not
  depend on which fonts a particular machine happens to have installed.
  Never name a system font here (Helvetica/Times/Arial) -- that silently
  reintroduces per-machine variation, and matplotlib falls back without
  raising, so the drift would be invisible.
* Text stays text. ``svg.fonttype="none"`` emits real <text> elements
  instead of converting glyphs to <path> outlines. That keeps the SVG
  searchable/greppable (bundle tests assert on tick and label text), keeps
  the file small, and lets the figure be restyled downstream. PDF uses
  fonttype 42 (embedded TrueType, not a bitmap fallback) for the same
  reason: a searchable, vector PDF a paper's typesetting can rely on.
* No timestamps. ``save_figure`` writes ``Date: None`` metadata and pins
  hash randomization off for SVG ids, so re-rendering identical data
  produces identical bytes. Without this, every rebuild would churn the
  sha256 of every figure in the bundle manifest's file_list for no reason,
  which would make a genuine data change indistinguishable from a rebuild.

This module NEVER computes, aggregates, filters or transforms chart data.
It sets appearance only. Callers pass already-computed values.
"""

from __future__ import annotations

import io
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: the server renders bundles with no display

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator  # noqa: E402

# =============================================================================
# AAAI-27 page geometry
#
# Measured from the OFFICIAL AAAI-27 Author Kit (downloaded from
# https://aaai.org/authorkit27/, sha256 of the kit zip:
# e28c6ac9bc6eb3b4e2d849547d2cefb5162610ee39d0a12e0dc62d1126b44a7d), never
# guessed and never carried over from an older AAAI year's values.
#
# \textwidth and \columnsep are literal, font-metric-independent
# \setlength values in the kit's own aaai2027.sty:
#   \setlength\textwidth{7.0in}     (aaai2027.sty)
#   \setlength\columnsep{0.375in}   (aaai2027.sty)
# \columnwidth is the LaTeX kernel's standard twocolumn arithmetic,
# (\textwidth - \columnsep) / 2 -- CONFIRMED, not assumed, by compiling the
# kit's own required preamble (aaai2027.sty + \maketitle, real \author/
# \affiliations, real TeX Gyre Termes fonts) with actual pdfTeX (TeX Live
# 2026, not a XeTeX-based engine, which aaai2027.sty explicitly refuses)
# and reading back:
#   \typeout{AAAI27-TEXTWIDTH=\the\textwidth}     -> 505.89pt
#   \typeout{AAAI27-COLUMNWIDTH=\the\columnwidth} -> 239.39438pt
#   \typeout{AAAI27-LINEWIDTH=\the\linewidth}     -> 239.39438pt
# Converted at 72.27 TeX points per inch (NOT 72 -- that is the "big
# point"/PostScript-point conversion, a different unit): 505.89/72.27 =
# 7.0in exactly; 239.39438/72.27 = 3.3125in to within pdfTeX's internal
# fixed-point rounding. Both match the analytical (\textwidth -
# \columnsep)/2 derivation from the .sty's literal values exactly.
AAAI_TEXTWIDTH_IN = 7.0
AAAI_COLUMNSEP_IN = 0.375
AAAI_COLUMNWIDTH_IN = (AAAI_TEXTWIDTH_IN - AAAI_COLUMNSEP_IN) / 2.0  # 3.3125in
AAAI_LINEWIDTH_IN = AAAI_COLUMNWIDTH_IN  # \linewidth == \columnwidth in the twocolumn body

# =============================================================================
# Semantic palette
#
# Colors and markers are looked up by NAME (method / domain / population),
# never assigned by a series' position in a dict -- so "RuleReveal" is
# always the same primary blue whether it happens to sort first or last in
# whatever dict a caller builds, and a domain's color means the same thing
# in Figure 1 panel (c) and Figure 2 panel (b).
# =============================================================================

METHOD_COLORS: dict[str, str] = {
    "rulereveal_direct": "#0072B2",        # primary blue -- the paper's method, visually strongest
    "unweighted_disagreement": "#D55E00",  # vermillion -- primary baseline
    "random": "#7A7A7A",                   # neutral gray -- floor baseline
}
METHOD_MARKERS: dict[str, str] = {
    "rulereveal_direct": "o",
    "unweighted_disagreement": "s",
    "random": "^",
}
METHOD_LINESTYLES: dict[str, str] = {
    "rulereveal_direct": "-",
    "unweighted_disagreement": "--",
    "random": (0, (1, 1)),  # dotted -- redundant with gray + triangle in grayscale
}
METHOD_DISPLAY_LABELS: dict[str, str] = {
    "rulereveal_direct": "RuleReveal",
    "unweighted_disagreement": "Unweighted disagreement",
    "random": "Random",
}

DOMAIN_COLORS: dict[str, str] = {
    "scheduling": "#0072B2",
    "subset": "#D55E00",
}
DOMAIN_DISPLAY_LABELS: dict[str, str] = {
    "scheduling": "Scheduling",
    "subset": "Subset",
}

# Populations distinguish within a domain by marker + linestyle, never by an
# unrelated new hue -- a domain's color must mean the same thing wherever a
# population from it appears.
POPULATION_MARKERS: dict[str, str] = {
    "deployed_algorithm": "o",
    "llm": "^",
    # Diamond, not circle: in_library_family used to share circle with
    # deployed_algorithm, which made Figure 2 panel (a)'s marker-shape
    # legend ambiguous (the senior author feedback, 2026-07: unclear what shape
    # a represented-family/in-library agent is drawn with) -- every
    # origin now has its OWN unambiguous shape, so every marker in that
    # legend has exactly one meaning.
    "in_library_family": "D",
    "outside_family": "s",
}
POPULATION_LINESTYLES: dict[str, str] = {
    "deployed_algorithm": "-",
    "llm": "--",
}
POPULATION_DISPLAY_LABELS: dict[str, str] = {
    "deployed_algorithm": "Deployed algorithm",
    "llm": "LLM",
    "in_library_family": "Represented family",
    "outside_family": "Outside-family",
}

# Fallback palette for any series name that is not a recognized method,
# domain, or population (keeps every series drawn with a distinct color and
# marker rather than silently reusing one -- the alternative, running out
# and drawing nothing, would silently omit data).
SERIES_COLORS = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#000000")
SERIES_MARKERS = ("o", "s", "^", "D", "v", "P", "X")

# Typography, tuned for legibility at final paper size (a standalone panel
# placed at roughly AAAI_COLUMNWIDTH_IN, a multi-panel figure at
# AAAI_TEXTWIDTH_IN), per the target ranges: base/tick/legend text 7-8pt,
# axis labels 8-9pt, compact panel titles 8-9pt, panel tags ~9pt bold.
# Set at the top of each range (the senior author feedback, 2026-07: "probably a
# bit larger font") rather than the bottom -- still within the originally
# declared target, never exceeding it.
FONT_SIZE_BASE = 8.0
FONT_SIZE_TICK = 7.5
FONT_SIZE_LEGEND = 7.5
FONT_SIZE_AXIS_LABEL = 9.0
FONT_SIZE_TITLE = 9.0
FONT_SIZE_PANEL_LABEL = 9.5

# Default panel geometry, in inches, for a STANDALONE single-panel figure
# placed at roughly AAAI_COLUMNWIDTH_IN.
PANEL_WIDTH_IN = AAAI_COLUMNWIDTH_IN
PANEL_HEIGHT_IN = 2.5

# Panels inside a multi-panel figure are narrower, so the whole row comes
# out at AAAI_TEXTWIDTH_IN and can be placed at 100% scale instead of being
# shrunk until its axis text stops being legible.
PANEL_WIDTH_IN_MULTI = AAAI_TEXTWIDTH_IN / 3.0
PANEL_HEIGHT_IN_MULTI = 2.15

_RC_PARAMS: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "font.size": FONT_SIZE_BASE,
    "axes.labelsize": FONT_SIZE_AXIS_LABEL,
    "axes.titlesize": FONT_SIZE_TITLE,
    "xtick.labelsize": FONT_SIZE_TICK,
    "ytick.labelsize": FONT_SIZE_TICK,
    "legend.fontsize": FONT_SIZE_LEGEND,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    # Only left/bottom spines, the convention in all three reference papers.
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.labelpad": 3.0,
    "axes.axisbelow": True,  # grid behind the data, never drawn over a line
    # Faint SOLID major-axis gridlines, not a prominent dotted grid in both
    # directions -- the color alone (very light gray) is what keeps it
    # quiet; a heavier dash pattern would compete with the data regardless
    # of color.
    "grid.color": "#d9d9d9",
    "grid.linestyle": "-",
    "grid.linewidth": 0.5,
    "grid.alpha": 1.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.3,
    "lines.markersize": 3.5,
    "lines.markeredgewidth": 0.0,
    # Frameless legends throughout -- a box around the legend is one more
    # rule competing with the axes' own spines.
    "legend.frameon": False,
    "legend.borderpad": 0.3,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.3,
    "legend.borderaxespad": 0.4,
    "legend.columnspacing": 1.2,
    "figure.dpi": 100,
    "savefig.dpi": 300,  # the "high-resolution PNG" the bundle promises
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "svg.fonttype": "none",  # real <text>, not glyph outlines -- see docstring
    # Without a fixed salt, matplotlib derives SVG element ids from a
    # per-process random hash, so the same figure re-rendered twice differs
    # byte-for-byte and every bundle rebuild churns its manifest sha256s.
    "svg.hashsalt": "rulereveal-paper-bundles",
    "pdf.fonttype": 42,  # embed TrueType, so the PDF is not bitmap-fallback and stays searchable
    "path.simplify": True,
}


def paper_rc() -> dict[str, Any]:
    """The rcParams every bundle figure is rendered under. Returned as a
    fresh copy so a caller mutating it cannot leak style changes into
    other figures."""
    return dict(_RC_PARAMS)


def series_style(index: int) -> dict[str, Any]:
    """Fallback color + marker for the index-th series in a chart, used
    only when a series name is not a recognized method/domain/population
    (see named_style). Wraps around for charts with more series than the
    palette defines, which keeps every series drawn."""
    return {
        "color": SERIES_COLORS[index % len(SERIES_COLORS)],
        "marker": SERIES_MARKERS[index % len(SERIES_MARKERS)],
        "linestyle": "-",
    }


def named_style(name: str, index: int) -> dict[str, Any]:
    """Color + marker + linestyle for a series identified by NAME.

    Checks the semantic method/domain palettes first (a name always means
    the same encoding everywhere), and falls back to the positional
    palette (see series_style) for any other name -- so a caller with a
    composite series key (e.g. "domain: population") that does not match
    either dictionary still gets a distinct, deterministic style rather
    than an error.
    """
    if name in METHOD_COLORS:
        return {
            "color": METHOD_COLORS[name],
            "marker": METHOD_MARKERS.get(name, series_style(index)["marker"]),
            "linestyle": METHOD_LINESTYLES.get(name, "-"),
        }
    if name in DOMAIN_COLORS:
        return {
            "color": DOMAIN_COLORS[name],
            "marker": series_style(index)["marker"],
            "linestyle": "-",
        }
    return series_style(index)


def display_label(name: str) -> str:
    """Human-readable label for an internal identifier, e.g.
    'rulereveal_direct' -> 'RuleReveal'. Falls back to the identifier
    itself for anything not in the semantic label maps -- callers building
    composite names (e.g. 'domain: population') look up each part
    separately and compose their own display string; this only covers a
    single, whole identifier."""
    return (
        METHOD_DISPLAY_LABELS.get(name)
        or DOMAIN_DISPLAY_LABELS.get(name)
        or POPULATION_DISPLAY_LABELS.get(name)
        or name
    )


def _log_tick_formatter(value: float, _pos: int = 0) -> str:
    """Powers of ten as 10^n, the convention the reference figures use --
    never the previous raw 3-significant-figure data extremes
    ('0.000998', '9.61e-05') that made the axis look like a debug dump."""
    import math

    if value <= 0:
        return ""
    exponent = math.log10(value)
    nearest = round(exponent)
    if abs(exponent - nearest) > 1e-9:
        return ""  # a minor tick between decades: unlabeled, by design
    if -3 <= nearest <= 3:
        # Within everyday magnitudes a plain number reads better than 10^n.
        return f"{value:g}"
    return f"$10^{{{nearest}}}$"


def apply_log_axis(ax: Any, axis: str) -> None:
    """Put `axis` ("x" or "y") on a log10 scale with labeled decade major
    ticks and unlabeled minor ticks between them.

    Must be called AFTER the data is plotted: whether the decade ticks are
    enough to label the axis depends on the data's range, and that is
    checked here (see finalize_log_axis, called at draw time).
    """
    target = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    target.set_major_locator(LogLocator(base=10.0))
    target.set_major_formatter(FuncFormatter(_log_tick_formatter))
    target.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=100))
    target.set_minor_formatter(FuncFormatter(lambda *_: ""))


def finalize_log_axis(ax: Any, axis: str) -> None:
    """Guarantee a log axis ends up with readable tick labels.

    Data spanning less than a decade (or barely more) puts zero or one
    power of ten inside the view, which would leave the axis with tick
    marks and NO numbers at all -- an unreadable axis, and one that looks
    like a rendering failure rather than a narrow range. When that
    happens, label the minor (2x..9x) ticks too, using plain numbers.

    Call after limits are final; harmless when the range is wide.
    """
    import matplotlib.ticker as mticker

    target = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    lo, hi = min(lo, hi), max(lo, hi)
    in_view = [t for t in target.get_majorticklocs() if lo <= t <= hi]
    if len(in_view) >= 2:
        return
    target.set_minor_formatter(mticker.FuncFormatter(
        lambda v, _p: f"{v:g}" if v > 0 else ""
    ))
    target.set_tick_params(which="minor", labelsize=FONT_SIZE_TICK)


def apply_integer_axis(ax: Any, axis: str, *, values: list[float] | None = None, log: bool = False) -> None:
    """Force whole-number ticks on an axis measuring a count.

    The menu budget B is an integer number of menus, but the previous
    even-split tick algorithm labeled it '4, 5.66, 8, 11.3, 16' -- budgets
    that cannot exist. When `values` is given, tick at real data positions
    rather than at an arbitrary round grid.

    On a LOG axis, ticking at every integer bunches the labels into an
    unreadable smear at the high end (1..16 crams eight labels into the
    last fifth of the axis). There, tick at the powers of two present in
    the data instead: they are evenly spaced in log space, and doubling
    the budget is the meaningful step for this quantity anyway. If the
    data has too few powers of two to make a usable axis, fall back to
    every integer rather than shipping an axis with two ticks on it.
    """
    target = ax.xaxis if axis == "x" else ax.yaxis
    if not values:
        target.set_major_locator(MaxNLocator(integer=True, nbins=6))
        return

    ticks = sorted({int(round(v)) for v in values})
    if log:
        lo, hi = ticks[0], ticks[-1]
        powers = []
        power = 1
        while power <= hi:
            if power >= lo:
                powers.append(power)
            power *= 2
        if len(powers) >= 3:
            ticks = powers
    target.set_ticks(ticks)
    target.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(round(v))}"))
    target.set_minor_locator(matplotlib.ticker.NullLocator())


def sparse_markevery(n_points: int, *, target_markers: int = 7) -> int | None:
    """A `markevery` stride that thins markers to roughly `target_markers`
    regardless of how many points a series has, while the LINE PASSED TO
    matplotlib still connects every computed point -- markevery only
    controls which vertices additionally get a marker glyph drawn on them.
    Returns None (mark every point) when there are already few enough
    points that thinning would do nothing.
    """
    if n_points <= target_markers:
        return None
    return max(1, round(n_points / target_markers))


def add_panel_heading(ax: Any, label: str, title: str) -> None:
    """The combined '(a) Subset' heading: a bold panel tag immediately
    followed by a short, plain-weight title, as ONE compact left-aligned
    heading above the axes -- replacing the previous convention of a
    separate panel-label text and a matplotlib axes title, which could
    land at different heights and read as two unrelated annotations.

    Descriptive prose ('median + IQR', 'both domains') belongs in the
    LaTeX caption, not here -- see captions.md in the bundle.
    """
    if not label and not title:
        return
    shown_title = title[:1].upper() + title[1:] if title else ""
    if label and shown_title:
        heading = f"$\\mathbf{{{label}}}$ {shown_title}"
    else:
        heading = f"$\\mathbf{{{label}}}$" if label else shown_title
    ax.set_title(heading, loc="left", fontsize=FONT_SIZE_TITLE, pad=4.0)


def add_panel_label(ax: Any, label: str) -> None:
    """The '(a)' / '(b)' marker alone, with no title -- kept for panels
    that carry a heading through add_panel_heading's label-only path is
    preferred; this remains for any direct caller that only has a tag."""
    add_panel_heading(ax, label, "")


def add_facet_title(ax: Any, title: str) -> None:
    """A short title alone, with no panel tag -- see add_panel_heading."""
    add_panel_heading(ax, "", title)


def save_figure_keep_open(fig: Any, fmt: str) -> bytes:
    """Serialize a figure to `fmt` ("svg", "png" or "pdf") bytes, leaving
    the figure open so the same figure can be written to several formats.

    Deterministic: no creation timestamp is embedded, so re-rendering the
    same data yields identical bytes and the bundle manifest's per-file
    sha256 only changes when the data actually changes. The SVG and PDF
    backends recognize DIFFERENT metadata keys for this ("Date" for SVG,
    "CreationDate" for PDF) -- passing only "Date" silently no-ops on PDF,
    which was a real defect (caught by comparing a bundle built by the
    live server against one built by a one-off script in the same
    process: identical data and code, yet every figure PDF's sha256 still
    differed, because each carried its own process's wall-clock
    /CreationDate).
    """
    buf = io.BytesIO()
    if fmt == "svg":
        metadata = {"Date": None}
    elif fmt == "pdf":
        metadata = {"CreationDate": None}
    else:
        metadata = None
    fig.savefig(buf, format=fmt, metadata=metadata)
    return buf.getvalue()


def save_figure(fig: Any, fmt: str) -> bytes:
    """save_figure_keep_open, then close the figure. Use when only one
    output format is needed -- closing matters because matplotlib keeps
    every un-closed figure alive for the life of the process."""
    data = save_figure_keep_open(fig, fmt)
    plt.close(fig)
    return data


def new_figure(*, width_in: float = PANEL_WIDTH_IN, height_in: float = PANEL_HEIGHT_IN, ncols: int = 1, nrows: int = 1) -> tuple[Any, Any]:
    """A figure + axes under the paper style, laid out with
    constrained_layout.

    constrained_layout measures real rendered text extents and reserves
    space for them. That is what structurally prevents label collisions --
    a y-axis title an unrelated tick label overran, or a shared legend
    reserved space for below the axes -- rather than patching them with
    hand-tuned margin constants that break again on the next long label.
    """
    with plt.rc_context(paper_rc()):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(width_in * ncols, height_in * nrows),
            layout="constrained",
        )
    return fig, axes
