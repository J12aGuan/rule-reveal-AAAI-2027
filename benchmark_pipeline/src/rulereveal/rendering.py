"""Rendering helpers for paper-bundle figures and tables.

Charts are drawn with matplotlib under the single shared style defined in
rulereveal.paper_style, so every figure across every bundle reads as one
system in the paper. Tables remain plain, standalone HTML -- no CSS
framework, no JS, viewable in any browser with no server.

These helpers render already-computed data verbatim. They never compute,
aggregate, filter or transform anything: callers pass finished values and
get back pixels. The apparent exceptions -- the interquartile range in
_draw_categorical_panel, and the deterministic categorical-axis jitter
offsets for raw-point overlays -- are presentation choices about how to
place or summarize already-given values, computed here so every figure
does it identically; neither ever changes a plotted data VALUE.

Panel composition is a real multi-panel matplotlib figure (one set of axes
per panel in a shared canvas), not pasting finished SVG documents into a
grid. That is what lets axes line up and a legend be shared across panels.
"""

from __future__ import annotations

import html as _html
import math
from dataclasses import dataclass, field
from typing import Any

from rulereveal import paper_style

# Re-exported so existing callers that referenced the old palette constant
# keep working, and so there is exactly one definition of series colors.
_CHART_COLORS = paper_style.SERIES_COLORS


def _svg_escape(text: str) -> str:
    return _html.escape(str(text), quote=True)


class RenderedFigure(str):
    """A figure's SVG text, carrying its PNG and PDF companions.

    This subclasses str and *is* the SVG markup, so every caller that
    treats a rendered figure as an SVG string -- writing it to a .svg
    file, checking it starts with "<svg", asserting a label appears in it
    -- keeps working unchanged.

    The companions matter for correctness, not just convenience. All
    three formats are written by matplotlib from the same in-memory
    figure, so they cannot disagree about what they show.
    """

    __slots__ = ("_png", "_pdf")

    def __new__(cls, svg_text: str, png: bytes = b"", pdf: bytes = b"") -> RenderedFigure:
        obj = super().__new__(cls, svg_text)
        obj._png = png
        obj._pdf = pdf
        return obj

    def png_bytes(self) -> bytes:
        return self._png

    def pdf_bytes(self) -> bytes:
        return self._pdf


@dataclass
class LinePanel:
    """One line-chart panel's complete, already-computed contents.

    series: {series_name: [(x, y), ...]} with each series already sorted
    by x. bands: {series_name: [(x, lo, hi), ...]} draws a shaded
    uncertainty band behind that series -- supplied by the caller from
    real interval data, never derived here.

    series_colors/series_markers/series_linestyles let the caller pin an
    exact style per series name, overriding the automatic
    paper_style.named_style lookup -- needed for composite series keys
    (e.g. "domain: population") that are not themselves a recognized
    method/domain name. Any series name absent from these overrides falls
    back to the automatic semantic lookup.
    """

    series: dict[str, list[tuple[float, float]]]
    x_label: str
    y_label: str
    facet_title: str = ""
    panel_label: str = ""
    log_x: bool = False
    log_y: bool = False
    integer_x: bool = False
    reference_line_y: float | None = None
    reference_line_label: str = ""
    bands: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    # "panel": this panel draws its own legend (in-axes, at legend_loc, or
    # below the axes when legend_loc="below"). "shared": this panel draws
    # NO legend of its own; its handles/labels are contributed to ONE
    # legend drawn once for the whole figure by render_panels (dedup by
    # label, in draw order) -- this is what stops the same three-method
    # legend appearing twice under Figure 1 panels (a) and (b). "none": no
    # legend at all (e.g. when series are labeled directly on the chart).
    legend_mode: str = "panel"
    # "best" lets matplotlib find the emptiest corner. "below" moves a
    # panel-mode legend under its own axes instead, for panels whose
    # series names are too long to sit inside the plot without covering
    # data.
    legend_loc: str = "best"
    display_labels: dict[str, str] = field(default_factory=dict)
    series_colors: dict[str, str] = field(default_factory=dict)
    series_markers: dict[str, str] = field(default_factory=dict)
    series_linestyles: dict[str, Any] = field(default_factory=dict)
    # Cap the number of MARKER glyphs drawn per series to roughly this
    # many, spaced evenly along the series' own points -- the underlying
    # line still passes through every computed point regardless; only
    # which vertices additionally get a marker glyph is affected. None
    # disables thinning (mark every point).
    target_markers_per_series: int | None = 7


@dataclass
class CategoricalPanel:
    """One median-point-with-IQR-whisker panel's contents.

    groups: {category_name: [values, ...]}, unsorted and non-empty per
    included category. Categories with no values are omitted entirely --
    never plotted as a fabricated zero.
    """

    groups: dict[str, list[float]]
    x_label: str
    y_label: str
    facet_title: str = ""
    panel_label: str = ""
    category_order: list[str] | None = None
    reference_line_y: float | None = None
    reference_line_label: str = ""
    show_counts: bool = True
    # Short axis text per category, keyed by the full category name. The
    # category key stays the full, unambiguous identity; only what is
    # DRAWN gets shortened, so long names cannot sprawl diagonally across
    # half the canvas. Categories with no entry fall back to their key.
    display_labels: dict[str, str] = field(default_factory=dict)
    # Draw a faint divider before each of these category indices, to show
    # grouping (e.g. where the subset categories end and the scheduling
    # ones begin) without repeating the group name in every single tick
    # label.
    group_boundaries: list[int] = field(default_factory=list)
    # {starting category index: header text}, e.g. {0: "Subset",
    # 4: "Scheduling"} -- a bold section header drawn once above/before
    # that index's block, replacing a domain name repeated in every
    # category label in the block.
    group_headers: dict[int, str] = field(default_factory=dict)
    # Degrees to rotate category labels in the VERTICAL orientation. 0
    # works when display_labels are short, and is far easier to read than
    # the diagonal text long labels used to require. Unused when
    # orient="horizontal" (labels there are always horizontal, on the
    # category axis).
    label_rotation: float = 30.0
    # "vertical": categories on the x-axis, values on the y-axis (the
    # original layout). "horizontal": categories on the y-axis, values on
    # the x-axis -- a forest-plot layout that reads better for many
    # categories with short value ranges and long category names.
    orient: str = "vertical"
    # Suppress this panel's own category tick labels. For a logical panel
    # split across several axes that share one category axis (Figure 2's
    # panel (a), one column per domain), only the leftmost column draws
    # the labels and the rest inherit them by alignment -- repeating a
    # column of long names beside every column is what made that figure
    # look like several unrelated charts instead of one.
    hide_category_tick_labels: bool = False
    # Keep a category that has no observations as an empty ROW rather than
    # dropping it. Required whenever several axes must share one category
    # axis: a column missing one category (scheduling has no LLM
    # population) would otherwise have fewer rows and its rows would stop
    # lining up with the shared labels.
    keep_empty_categories: bool = False
    # Draw each group's raw observations as small translucent points
    # behind the median/IQR summary marker, with deterministic
    # categorical-axis jitter (see _deterministic_jitter_offsets) so
    # overlapping points remain visible without perturbing any value.
    show_points: bool = False
    category_colors: dict[str, str] = field(default_factory=dict)
    category_markers: dict[str, str] = field(default_factory=dict)
    # "median_iqr" (default, unchanged): summary marker is the median with
    # asymmetric Q1/Q3 whiskers. "mean_se": summary marker is the mean with
    # a symmetric +/-1-standard-error whisker (Work Packet J8's requirement
    # for Figure 2 panel (a)). Never changes which VALUES are plotted, only
    # how the summary marker/whisker over those same values is computed.
    summary_statistic: str = "median_iqr"
    # When True, replaces the raw-jittered-point overlay (show_points) with
    # one frequency bubble per category per DISTINCT observed value: area
    # (not radius) proportional to how many observations share that exact
    # value, on one consistent size scale across every category in this
    # panel, with the count labeled beside each bubble. Mutually exclusive
    # with show_points -- both are presentation-only views of the same
    # per-category values, never a value transformation.
    show_frequency_bubbles: bool = False
    # Per-group-header threshold reference lines (keyed by the SAME header
    # text used in group_headers, e.g. {"Subset": 0.375, "Scheduling":
    # 0.25}), each drawn only across that group's own category rows --
    # never one shared line across groups whose calibrated thresholds
    # differ. Only meaningful with orient="horizontal"; takes precedence
    # over the single shared reference_line_y when non-empty.
    reference_line_y_by_group: dict[str, float] = field(default_factory=dict)
    # Small in-axes legend explaining what each category_markers SHAPE
    # means (e.g. {"D": "Represented family", "s": "Outside-family",
    # "o": "Deployed algorithm", "^": "LLM"}), keyed by the exact marker
    # used in category_markers -- drawn once, in a corner empty of data,
    # never duplicated per category. Only meaningful with orient=
    # "horizontal"; omitted entirely (no legend at all) when empty, since
    # a panel whose categories all share one marker has nothing to explain.
    marker_shape_legend: dict[str, str] = field(default_factory=dict)


def _mean_and_se(values: list[float]) -> tuple[float, float]:
    """Sample mean and standard error of the mean (sample standard
    deviation, ddof=1, divided by sqrt(n)). SE is 0.0 for n<2 (nothing to
    vary) -- no numpy/scipy dependency, matching _quantile's own
    convention for this rendering module."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, (variance ** 0.5) / (n ** 0.5)


# Frequency-bubble size scale, in matplotlib scatter's "s" units (points^2 =
# AREA, not radius): a count of 1 draws at _BUBBLE_MIN_AREA, and area grows
# linearly with count up to _BUBBLE_MAX_AREA at the panel-wide max count, so
# the same count maps to the same area everywhere in the panel.
_BUBBLE_MIN_AREA = 18.0
_BUBBLE_MAX_AREA = 260.0


def _bubble_area(count: int, max_count: int, max_area: float = _BUBBLE_MAX_AREA) -> float:
    if max_count <= 1:
        return min(_BUBBLE_MIN_AREA, max_area)
    frac = (count - 1) / (max_count - 1)
    return min(_BUBBLE_MIN_AREA + frac * (max_area - _BUBBLE_MIN_AREA), max_area)


# Fraction of the gap between two adjacent scores that a bubble pair may
# occupy. Below 1.0 so the closest pair keeps visible daylight rather than
# merely touching -- two tangent circles read as one blob at print size.
_BUBBLE_GAP_FILL = 0.85


def _shrink_bubbles_to_fit(fig, axes_grid) -> None:
    """Cap every frequency-bubble scale to its OWN axes' drawn geometry.

    Bubble area is in points^2, so it does not shrink when a panel does. A
    layout change that narrows a panel pushes neighbouring scores closer
    together in points while the bubbles stay the same size, and adjacent
    large bubbles start to overlap -- exactly what happened when Figure 2's
    panel (a) went from one wide column to two narrow ones.

    Run AFTER the layout pass and measured through ax.transData, because
    that is the only point at which the data-to-points scale is real: the
    axes' final width and its x-limits (including matplotlib's own margins)
    are both settled. Estimating either beforehand -- from width ratios, or
    from the score range without margins -- overstates the available gap
    and leaves the bubbles overlapping anyway.

    A no-op wherever the bubbles already fit.
    """
    fig.canvas.draw()
    for row in axes_grid:
        for ax in row:
            recorded = getattr(ax, "_rulereveal_bubbles", None)
            if not recorded or not ax.get_visible():
                continue
            all_scores = sorted({s for _, scores, _ in recorded for s in scores})
            if len(all_scores) < 2:
                continue
            gaps_pt = []
            for left, right in zip(all_scores, all_scores[1:]):
                if right <= left:
                    continue
                (x0, _), (x1, _) = ax.transData.transform([(left, 0.0), (right, 0.0)])
                gaps_pt.append(abs(x1 - x0) * 72.0 / fig.dpi)
            if not gaps_pt:
                continue
            allowed_diameter_pt = min(gaps_pt) * _BUBBLE_GAP_FILL
            max_area = math.pi * (allowed_diameter_pt / 2.0) ** 2
            if max_area >= _BUBBLE_MAX_AREA:
                continue
            for collection, scores, counts in recorded:
                collection.set_sizes([
                    _bubble_area(counts[s], counts["__max__"], max_area) for s in scores
                ])


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation quantile over an already-sorted list -- the
    standard method used for reporting IQR (Q1=0.25, median=0.5, Q3=0.75)
    without adding a numpy/scipy dependency to this rendering module."""
    if not sorted_values:
        raise ValueError("cannot take a quantile of an empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


# Half-width, in category-index units, of the deterministic categorical-
# axis jitter applied to raw-point overlays.
_JITTER_HALF_WIDTH = 0.28


def _deterministic_jitter_offsets(n: int) -> list[float]:
    """n evenly spaced offsets across [-_JITTER_HALF_WIDTH,
    _JITTER_HALF_WIDTH], assigned by RANK position in the caller's
    (already value-sorted) list. Fully deterministic given the same input
    values -- the same data re-rendered produces the same offsets -- and
    touches only the categorical-perpendicular coordinate: the plotted
    VALUE (novelty score) is never altered, only where along the category
    band its point is drawn."""
    if n <= 1:
        return [0.0] * n
    return [-_JITTER_HALF_WIDTH + 2 * _JITTER_HALF_WIDTH * i / (n - 1) for i in range(n)]


def _empty_figure(message: str = "No data") -> RenderedFigure:
    """A small, explicit placeholder. Rendering nothing at all would leave
    a bundle with a missing file; rendering an empty axes would look like
    a real result that happened to be flat."""
    fig, ax = paper_style.new_figure()
    ax.set_axis_off()
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    return _finish(fig)


def _finish(fig: Any) -> RenderedFigure:
    """Serialize one finished figure into all three formats and close it.

    All three come from this same figure object, before it is closed, so
    the SVG, PNG and PDF are guaranteed to show identical content.
    """
    import matplotlib.pyplot as plt

    svg = paper_style.save_figure_keep_open(fig, "svg").decode("utf-8")
    png = paper_style.save_figure_keep_open(fig, "png")
    pdf = paper_style.save_figure_keep_open(fig, "pdf")
    plt.close(fig)
    return RenderedFigure(svg, png, pdf)


def _draw_reference_line(ax: Any, y: float, label: str, *, orient: str = "vertical") -> None:
    """A dashed parity/threshold reference line, labeled just past its far
    end so the label sits outside the data's usual path. Horizontal in the
    "vertical" orientation (a y-value reference); vertical in the
    "horizontal" orientation (an x-value reference, e.g. Figure 2 panel
    (a)'s calibrated threshold on its now-horizontal value axis)."""
    if orient == "horizontal":
        ax.axvline(x=y, color="#666666", linewidth=0.9, linestyle=(0, (5, 3)), zorder=1)
        if label:
            ax.annotate(
                label, xy=(y, 1.0), xycoords=("data", "axes fraction"),
                xytext=(3, -2), textcoords="offset points",
                ha="left", va="top", fontsize=paper_style.FONT_SIZE_TICK, color="#555555",
            )
        return
    ax.axhline(y=y, color="#666666", linewidth=0.9, linestyle=(0, (5, 3)), zorder=1)
    if label:
        ax.annotate(
            label, xy=(1.0, y), xycoords=("axes fraction", "data"),
            xytext=(-2, 2), textcoords="offset points",
            ha="right", va="bottom", fontsize=paper_style.FONT_SIZE_TICK, color="#555555",
        )


def _draw_line_panel(ax: Any, panel: LinePanel) -> tuple[list[Any], list[str]]:
    if panel.log_x:
        paper_style.apply_log_axis(ax, "x")
    if panel.log_y:
        paper_style.apply_log_axis(ax, "y")

    all_x: list[float] = []
    handles: list[Any] = []
    labels: list[str] = []
    for index, (name, points) in enumerate(sorted(panel.series.items())):
        if not points:
            continue
        auto_style = paper_style.named_style(name, index)
        color = panel.series_colors.get(name, auto_style["color"])
        marker = panel.series_markers.get(name, auto_style["marker"])
        linestyle = panel.series_linestyles.get(name, auto_style["linestyle"])
        xs = [x for x, _ in points]
        ys = [y for _, y in points]
        all_x.extend(xs)
        band = panel.bands.get(name)
        if band:
            # Behind the line, same hue, no edge -- the reference papers'
            # convention for a confidence/interval band.
            band_x = [b[0] for b in band]
            band_lo = [b[1] for b in band]
            band_hi = [b[2] for b in band]
            ax.fill_between(
                band_x, band_lo, band_hi, color=color, alpha=0.18,
                linewidth=0.0, zorder=2,
            )
        markevery = (
            paper_style.sparse_markevery(len(xs), target_markers=panel.target_markers_per_series)
            if panel.target_markers_per_series
            else None
        )
        label = panel.display_labels.get(name, name)
        (line,) = ax.plot(
            xs, ys, label=label, color=color, marker=marker, linestyle=linestyle,
            markevery=markevery, markeredgecolor="none", zorder=3,
        )
        handles.append(line)
        labels.append(label)

    if panel.integer_x and all_x:
        paper_style.apply_integer_axis(ax, "x", values=all_x, log=panel.log_x)

    if panel.reference_line_y is not None:
        _draw_reference_line(ax, panel.reference_line_y, panel.reference_line_label)

    ax.set_xlabel(panel.x_label)
    ax.set_ylabel(panel.y_label)
    ax.grid(True, which="major")
    # After the data is in and the limits are settled: a log axis whose
    # data spans less than a decade has no decade tick inside the view and
    # would otherwise render with tick marks but no numbers at all.
    if panel.log_x:
        paper_style.finalize_log_axis(ax, "x")
    if panel.log_y:
        paper_style.finalize_log_axis(ax, "y")
    paper_style.add_panel_heading(ax, panel.panel_label, panel.facet_title)

    if panel.series and panel.legend_mode == "panel":
        if panel.legend_loc == "below":
            ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=len(labels))
        else:
            ax.legend(handles, labels, loc=panel.legend_loc)

    return handles, labels


def _draw_categorical_panel(ax: Any, panel: CategoricalPanel) -> tuple[list[Any], list[str]]:
    """Returns (handles, labels) for a marker-shape legend -- always
    ([], []) except for a horizontal panel with panel.marker_shape_legend
    set (see _draw_categorical_panel_horizontal)."""
    if panel.orient == "horizontal":
        return _draw_categorical_panel_horizontal(ax, panel)

    categories = _panel_categories(panel)
    if not categories:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return [], []

    labels: list[str] = []
    for index, category in enumerate(categories):
        values = sorted(panel.groups[category])
        median = _quantile(values, 0.5)
        q1 = _quantile(values, 0.25)
        q3 = _quantile(values, 0.75)
        auto_style = paper_style.named_style(category, index)
        color = panel.category_colors.get(category, auto_style["color"])
        marker = panel.category_markers.get(category, auto_style["marker"])
        # An asymmetric error bar from the median to each quartile, which
        # is what the whisker represents -- not a symmetric +/- interval.
        # Whisker (fmt="none", NO capsize) and marker are two separate
        # calls, marker drawn LAST (higher zorder). capsize=0 is
        # deliberate: a pointed marker shape (diamond/triangle) tapers to
        # near-zero height at its own left/right edges, so when the IQR is
        # tight, perpendicular error-bar CAPS sitting at those same edges
        # poke out past the marker's fill regardless of which is drawn on
        # top -- a real rendered PDF showed exactly this, an 8-pointed
        # gear/star glyph, not a clean marker. A capless line has no such
        # perpendicular protrusion: it is cleanly hidden under the marker
        # for a tight IQR (still real, just narrower than the marker's own
        # footprint -- an honest, not fabricated, encoding) and reads
        # identically to before for a wide one.
        ax.errorbar(
            [index], [median],
            yerr=[[max(median - q1, 0.0)], [max(q3 - median, 0.0)]],
            fmt="none", ecolor=color, elinewidth=1.0, zorder=3,
        )
        ax.plot([index], [median], marker=marker, color=color, markersize=3.5, linestyle="none", zorder=4)
        shown = panel.display_labels.get(category, category)
        # The count goes on its own line. Appended inline it doubles the
        # label's width, which is exactly what forces labels to be rotated
        # and then to collide with each other.
        labels.append(f"{shown}\n(n={len(values)})" if panel.show_counts else shown)

    for boundary in panel.group_boundaries:
        if 0 < boundary < len(categories):
            ax.axvline(boundary - 0.5, color="#d0d0d0", linewidth=0.6, zorder=0)

    ax.set_xticks(range(len(categories)))
    # constrained_layout reserves whatever space these labels need, so they
    # cannot run off the canvas or into the plot however long they get.
    if panel.label_rotation:
        # Right-anchored so each label ends beneath its own point.
        ax.set_xticklabels(labels, rotation=panel.label_rotation, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticklabels(labels, rotation=0, ha="center")
    ax.set_xlim(-0.6, len(categories) - 0.4)

    if panel.reference_line_y is not None:
        _draw_reference_line(ax, panel.reference_line_y, panel.reference_line_label)

    ax.set_xlabel(panel.x_label)
    ax.set_ylabel(panel.y_label)
    ax.grid(True, which="major", axis="y")
    paper_style.add_panel_heading(ax, panel.panel_label, panel.facet_title)
    return [], []


# Forest-plot vertical geometry (Figure 2 panel (a) and any other
# horizontal CategoricalPanel with show_frequency_bubbles + group headers).
# Every category row gets two separate lanes -- a bubble+count lane above
# its tick, and a mean/SE marker+whisker lane below it -- so the summary
# marker's whisker never runs through the bubbles or their count labels.
# A row that starts a new domain group gets extra space inserted BEFORE it
# (never uniformly on every row) so its bold header and per-domain
# threshold label have clear whitespace above the bubble lane, without
# padding out every ordinary row-to-row gap to fit that same content.
# _INCHES_PER_UNIT converts this abstract y-data-unit scale directly to
# real inches on the page (see _min_panel_height_in), so tuning these
# offsets is the same as tuning physical spacing.
_INCHES_PER_UNIT = 0.26
# _ROW_SPACING must clear the worst-case count-label reach (the far tier
# of _count_label_tiers, on the panel-wide max bubble radius) above the
# NEXT row's bubble lane, without touching the PREVIOUS row's own
# marker/whisker lane -- a real collision (a count label's leader stem
# grazing the previous row's mean/SE whisker) was caught only by a real
# rendered PDF at these exact constants' prior, tighter values; see
# _COUNT_LABEL_FAR_EXTRA_PT's comment for the other half of this budget.
_ROW_SPACING = 2.0          # y-data-units between consecutive category ticks
_HEADER_EXTRA_SPACING = 1.5  # extra inserted before a row that starts a group
_BUBBLE_OFFSET = -0.42      # bubble+count lane, relative to its row's tick
_MARKER_OFFSET = 0.42       # mean/SE lane, relative to its row's tick
_HEADER_OFFSET = -2.0       # group header text, relative to its first row's tick
_THRESHOLD_LABEL_OFFSET = -1.4  # per-group threshold label, same reference
_VLINE_TOP_PAD = 0.15       # gap between a threshold line's top and the bubble lane
_VLINE_BOTTOM_PAD = 0.15    # gap between a threshold line's bottom and the last marker lane
# The marker-shape legend (when present) is no longer drawn in this
# margin at all -- render_panels places it as a shared, figure-level
# legend below the panel instead (see _draw_categorical_panel_horizontal
# and render_panels), so WITH_HEADER only needs to fit the group header
# and threshold-label text itself.
_TOP_MARGIN_WITH_HEADER = 0.5
_TOP_MARGIN_NO_HEADER = 0.3
_BOTTOM_MARGIN = 0.3
# Count-label placement above a bubble: a near tier (BASE_GAP past the
# bubble's own edge) and, for a run of bubbles closer together on the
# shared x-axis than CLOSE_THRESHOLD (slightly over one 1/8 novelty-score
# grid step), an alternating far tier with a short leader line -- so two
# adjacent large bubbles' counts never sit on top of one another.
# FAR_EXTRA_PT was 8.0 (a real rendered PDF caught its far-tier reach
# grazing the PREVIOUS row's own mean/SE whisker at the prior, tighter
# _ROW_SPACING); 5.0 combined with the new _ROW_SPACING keeps a verified
# safety margin against the largest far-tier bubble that actually occurs
# in the real data (~7pt radius -- the panel-wide largest bubble is
# always tier-0/near by construction, see _count_label_tiers).
_COUNT_LABEL_BASE_GAP_PT = 3.0
_COUNT_LABEL_FAR_EXTRA_PT = 5.0
_COUNT_LABEL_CLOSE_THRESHOLD = 0.14
# A count label whose score exactly equals its OWN domain's calibrated
# threshold sits directly on that domain's vertical dashed threshold line
# (a real coincidence of the data -- the threshold is itself an exact
# 1/8 novelty-score grid value in this panel's real data -- not something
# to hide by moving either the bubble or the line). Dodge the label
# sideways by this many points, with a short leader line back to its
# bubble, so the digit never visually merges with the line.
_COUNT_LABEL_THRESHOLD_DODGE_PT = 7.0
_COUNT_LABEL_ON_THRESHOLD_EPS = 1e-9
# Above this novelty score, dodge left instead of right so the label
# cannot be pushed past the axis's right edge.
_COUNT_LABEL_DODGE_RIGHT_EDGE = 0.875


def _threshold_for_category_index(
    index: int, group_headers: dict[int, str], reference_line_y_by_group: dict[str, float]
) -> float | None:
    """The calibrated threshold (if any) governing category `index`'s own
    domain group -- the last group_headers start at or before `index` --
    so a count label can tell whether its own score happens to coincide
    with its OWN domain's threshold (never another domain's)."""
    if not group_headers or not reference_line_y_by_group:
        return None
    header = None
    for start in sorted(group_headers):
        if start <= index:
            header = group_headers[start]
        else:
            break
    return reference_line_y_by_group.get(header) if header is not None else None


def _forest_row_geometry(
    n_categories: int, group_header_starts: set[int]
) -> tuple[list[float], list[float], list[float], dict[int, float]]:
    """Per-category tick/bubble-lane/marker-lane y-positions and per-group
    header-anchor y-positions, top-to-bottom in data-unit space (smaller
    value = higher on the eventually-inverted axis). Extra whitespace is
    inserted only immediately before a category index that starts a new
    domain group, never uniformly, so ordinary rows stay compact."""
    row_y: list[float] = []
    cum = 0.0
    for i in range(n_categories):
        if i > 0:
            cum += _ROW_SPACING
            if i in group_header_starts:
                cum += _HEADER_EXTRA_SPACING
        row_y.append(cum)
    bubble_y = [y + _BUBBLE_OFFSET for y in row_y]
    marker_y = [y + _MARKER_OFFSET for y in row_y]
    header_anchor_y = {i: row_y[i] + _HEADER_OFFSET for i in group_header_starts}
    return row_y, bubble_y, marker_y, header_anchor_y


def _count_label_tiers(sorted_scores: list[float]) -> list[int]:
    """0/1 vertical tier per score in `sorted_scores` (ascending, distinct
    x-positions on one panel's shared, never-jittered axis): tier alternates
    whenever a score sits closer than _COUNT_LABEL_CLOSE_THRESHOLD to the
    PREVIOUS score, so two count labels whose bubbles are close together
    never land at the same height above their bubbles. A score far from its
    predecessor always resets to the near tier (0) -- there is no crowding
    to avoid, so its label sits as close to its own bubble as possible."""
    tiers: list[int] = []
    tier = 0
    prev: float | None = None
    for score in sorted_scores:
        tier = (1 - tier) if (prev is not None and (score - prev) < _COUNT_LABEL_CLOSE_THRESHOLD) else 0
        tiers.append(tier)
        prev = score
    return tiers


def _draw_categorical_panel_horizontal(ax: Any, panel: CategoricalPanel) -> tuple[list[Any], list[str]]:
    """Forest-plot layout: categories top-to-bottom on the y-axis, values
    on the x-axis. Raw observations (when show_points) are drawn as small
    translucent points with deterministic categorical-axis jitter, behind
    an opaque median+IQR marker -- never altering the plotted value, only
    where within its category's band the point is drawn.

    Returns (handles, labels) for panel.marker_shape_legend -- ([], []) if
    empty -- for the caller (render_panels) to place as a shared,
    figure-level legend; this function never draws its own in-axes
    legend for it.

    When show_frequency_bubbles is set, each category gets its own bubble
    lane (above its tick) and marker/whisker lane (below its tick) via
    _forest_row_geometry, so the summary marker never runs through the
    bubbles or their count labels -- see that function's docstring."""
    categories = _panel_categories(panel)
    if not categories:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return

    # One consistent bubble size scale across every category in this panel
    # -- computed BEFORE the per-category loop so the same exact-score
    # count maps to the same bubble area everywhere, never a per-category
    # rescaling.
    max_count = 1
    if panel.show_frequency_bubbles:
        for category in categories:
            counts: dict[float, int] = {}
            for v in panel.groups[category]:
                counts[v] = counts.get(v, 0) + 1
            if counts:
                max_count = max(max_count, max(counts.values()))
    # Bubbles are drawn at the full scale here and shrunk afterwards by
    # _shrink_bubbles_to_fit, which is the only place the real data-to-
    # points scale is known (see its docstring). Each scatter is recorded
    # on the axes so that pass can rescale it.
    ax._rulereveal_bubbles = []
    # Extreme scores anywhere in the panel: their count labels are anchored
    # inward so they cannot overhang the axes (see the annotate call below).
    _all_scores = [v for c in categories for v in panel.groups.get(c, ())]
    panel_min_score = min(_all_scores) if _all_scores else 0.0
    panel_max_score = max(_all_scores) if _all_scores else 0.0

    group_header_starts = set(panel.group_headers)
    row_y, bubble_lane_y, marker_lane_y, header_anchor_y = _forest_row_geometry(
        len(categories), group_header_starts
    )

    # Built for EVERY row before drawing, so a skipped empty row cannot
    # leave labels out of step with row_y.
    labels = [
        (f"{panel.display_labels.get(c, c)} (n={len(panel.groups.get(c) or [])})"
         if panel.show_counts else panel.display_labels.get(c, c))
        for c in categories
    ]
    for index, category in enumerate(categories):
        values = sorted(panel.groups.get(category) or [])
        if not values:
            # A kept-empty row (see keep_empty_categories): it holds the
            # shared axis position and nothing is drawn on it. Never a
            # fabricated zero -- this domain simply has no such population.
            continue
        if panel.summary_statistic == "mean_se":
            center, half_width = _mean_and_se(values)
            lo_err, hi_err = half_width, half_width
        else:
            center = _quantile(values, 0.5)
            lo_err = max(center - _quantile(values, 0.25), 0.0)
            hi_err = max(_quantile(values, 0.75) - center, 0.0)
        auto_style = paper_style.named_style(category, index)
        color = panel.category_colors.get(category, auto_style["color"])
        marker = panel.category_markers.get(category, auto_style["marker"])

        if panel.show_frequency_bubbles:
            counts: dict[float, int] = {}
            for v in values:
                counts[v] = counts.get(v, 0) + 1
            scores = sorted(counts)
            sizes = [_bubble_area(counts[s], max_count) for s in scores]
            bubble_y = bubble_lane_y[index]
            collection = ax.scatter(
                scores, [bubble_y] * len(scores), s=sizes, color=color, alpha=0.45,
                linewidths=0.6, edgecolors=color, zorder=2,
            )
            ax._rulereveal_bubbles.append((collection, scores, {**counts, "__max__": max_count}))
            # Collision-aware count labels: each bubble's own label starts
            # just past that bubble's own radius (so it never sits inside a
            # large bubble), and whenever the NEXT score on this shared,
            # never-jittered x-axis is close enough on this panel's scale
            # that its bubble could crowd the previous one's label, the
            # tier alternates (near/far) with a short leader line on the
            # far tier -- keeping every count legible and next to its own
            # bubble without moving any bubble or score.
            tiers = _count_label_tiers(scores)
            category_threshold = _threshold_for_category_index(
                index, panel.group_headers, panel.reference_line_y_by_group
            )
            for score, size, tier in zip(scores, sizes, tiers):
                count = counts[score]
                radius_pt = math.sqrt(size / math.pi)
                offset_pt = radius_pt + _COUNT_LABEL_BASE_GAP_PT + (_COUNT_LABEL_FAR_EXTRA_PT if tier else 0.0)
                on_threshold = (
                    category_threshold is not None
                    and abs(score - category_threshold) < _COUNT_LABEL_ON_THRESHOLD_EPS
                )
                if on_threshold:
                    # Dodge sideways, off the domain's own threshold line,
                    # rather than stacking further away vertically -- a
                    # vertical-only escape would still leave the label's
                    # leader stem running right along the dashed line.
                    dodge_left = score >= _COUNT_LABEL_DODGE_RIGHT_EDGE
                    dx = -_COUNT_LABEL_THRESHOLD_DODGE_PT if dodge_left else _COUNT_LABEL_THRESHOLD_DODGE_PT
                    ha = "right" if dodge_left else "left"
                elif score <= panel_min_score:
                    # A centred label on the leftmost score hangs half its
                    # width past the axis spine, because that score sits ON
                    # the left edge. Anchor it inside instead. Same at the
                    # right edge, where it would run into the next panel.
                    dx, ha = 0.0, "left"
                elif score >= panel_max_score:
                    dx, ha = 0.0, "right"
                else:
                    dx, ha = 0.0, "center"
                ax.annotate(
                    str(count), xy=(score, bubble_y), xytext=(dx, offset_pt), textcoords="offset points",
                    ha=ha, va="bottom", fontsize=max(paper_style.FONT_SIZE_TICK - 2, 5), color=color,
                    arrowprops=(
                        dict(arrowstyle="-", color=color, linewidth=0.5, shrinkA=0, shrinkB=1)
                        if (tier or on_threshold) else None
                    ),
                )
        elif panel.show_points and len(values) > 1:
            offsets = _deterministic_jitter_offsets(len(values))
            ax.scatter(
                values, [row_y[index] + off for off in offsets],
                s=6.0, color=color, alpha=0.35, linewidths=0, zorder=2,
            )

        # Whisker (fmt="none", NO capsize) and marker are two separate
        # calls, marker drawn LAST (higher zorder): see the vertical
        # panel's identical pattern above for the full reasoning --
        # capsize=0 is deliberate, not an oversight. A pointed marker
        # (e.g. the "Represented family" diamond) tapers to near-zero
        # height at its own left/right edges, so a tight SE (this row's
        # large n and low variance) puts perpendicular caps right at
        # those tapered edges, poking out past the marker regardless of
        # which is drawn on top -- caught by a real rendered PDF as an
        # 8-pointed gear/star glyph, not a clean marker.
        ax.errorbar(
            [center], [marker_lane_y[index]],
            xerr=[[lo_err], [hi_err]],
            fmt="none", ecolor=color, elinewidth=1.0, zorder=3,
        )
        ax.plot(
            [center], [marker_lane_y[index]], marker=marker, color=color,
            markersize=4.0, linestyle="none", zorder=4,
        )

    for boundary in panel.group_boundaries:
        if 0 < boundary < len(categories):
            # Midpoint of the (possibly header-widened) gap before this
            # group's first row, not a fixed -0.5 -- rows are no longer
            # evenly spaced once a header inserts extra space above one.
            divider_y = (marker_lane_y[boundary - 1] + header_anchor_y.get(boundary, bubble_lane_y[boundary])) / 2.0
            ax.axhline(divider_y, color="#d0d0d0", linewidth=0.6, zorder=0)

    for start_index, header in sorted(panel.group_headers.items()):
        ax.text(
            0.0, header_anchor_y[start_index], header, transform=ax.get_yaxis_transform(),
            ha="left", va="top", fontsize=paper_style.FONT_SIZE_TICK, fontweight="bold",
        )

    ax.set_yticks(row_y)
    # Ticks stay (they anchor the rows); only the text is suppressed, so a
    # column sharing another's labels still lines up against them.
    ax.set_yticklabels([""] * len(labels) if panel.hide_category_tick_labels else labels)
    # bottom > top here is what places category index 0 near the TOP of
    # the panel (the forest-plot convention) -- an explicit extra
    # invert_yaxis() on top of this would cancel it back out to index 0 at
    # the bottom, which is the exact bug a real rendered PDF caught: every
    # row, and the Subset/Scheduling group order itself, came out reversed.
    if panel.group_headers:
        top = header_anchor_y[min(panel.group_headers)] - _TOP_MARGIN_WITH_HEADER
    else:
        top = bubble_lane_y[0] - _TOP_MARGIN_NO_HEADER
    bottom = marker_lane_y[-1] + _BOTTOM_MARGIN
    ax.set_ylim(bottom, top)

    if panel.reference_line_y_by_group:
        # Per-group threshold segments: each spans only its own group's
        # category rows, since different groups (domains) have different
        # calibrated thresholds and must never share one misleading line.
        # The line is confined to that group's bubble-to-marker band, and
        # the label sits ABOVE it in the same header whitespace as the
        # group's bold heading -- never crossing a bubble, count, marker,
        # or whisker.
        group_starts = sorted(panel.group_headers)
        for i, start_index in enumerate(group_starts):
            header = panel.group_headers[start_index]
            threshold = panel.reference_line_y_by_group.get(header)
            if threshold is None:
                continue
            end_index = group_starts[i + 1] if i + 1 < len(group_starts) else len(categories)
            vline_top = bubble_lane_y[start_index] - _VLINE_TOP_PAD
            vline_bottom = marker_lane_y[end_index - 1] + _VLINE_BOTTOM_PAD
            ax.vlines(
                x=threshold, ymin=vline_top, ymax=vline_bottom,
                color="#666666", linewidth=0.9, linestyle=(0, (5, 3)), zorder=1,
            )
            ax.annotate(
                f"{header} threshold", xy=(threshold, row_y[start_index] + _THRESHOLD_LABEL_OFFSET),
                xytext=(3, 0), textcoords="offset points",
                ha="left", va="center", fontsize=paper_style.FONT_SIZE_TICK, color="#555555",
            )
    elif panel.reference_line_y is not None:
        _draw_reference_line(ax, panel.reference_line_y, panel.reference_line_label, orient="horizontal")

    ax.set_xlabel(panel.x_label)
    # The category axis carries its own text labels; a redundant y-axis
    # title ("Population") next to labels that already read as population
    # names adds width without adding information.
    ax.grid(True, which="major", axis="x")
    paper_style.add_panel_heading(ax, panel.panel_label, panel.facet_title)

    if not panel.marker_shape_legend:
        return [], []
    # Proxy handles only (marker glyph, no line) in a single neutral gray
    # -- this legend explains SHAPE alone, which is the same meaning
    # regardless of which domain's color a row happens to be drawn in.
    # Handles/labels are RETURNED, not drawn here with ax.legend(): an
    # earlier version anchored this in-axes at the panel's own top-right
    # corner, which needed a much taller header margin to avoid
    # overlapping "Subset"/"Subset threshold" once the legend grew from 2
    # to 4 entries (caught by a real rendered PDF) -- render_panels now
    # places it as a shared, figure-level legend below the panel instead,
    # alongside any other panel's own shared legend, costing no in-axes
    # header space at all.
    from matplotlib.lines import Line2D

    # markeredgewidth is explicit here (not left to the shared paper_rc,
    # which sets lines.markeredgewidth=0 for the solid-fill markers used
    # everywhere else) -- a hollow marker with a zero-width edge renders
    # completely invisible, real defect caught by inspecting the rendered
    # SVG's <use> element, which had fill-opacity:0 and no stroke at all.
    handles = [
        Line2D(
            [], [], marker=m, linestyle="none", markersize=5,
            markerfacecolor="none", markeredgecolor="#555555", markeredgewidth=1.0,
        )
        for m in panel.marker_shape_legend
    ]
    return handles, list(panel.marker_shape_legend.values())


def _min_panel_width_in(panel: LinePanel | CategoricalPanel) -> float:
    """The narrowest this panel can be drawn without its category labels
    colliding. Only a VERTICAL categorical panel has this constraint (its
    category labels sit side by side along the x-axis); line panels and
    horizontal categorical panels return 0 -- a horizontal panel's
    categories stack along the y-axis instead, so adding categories costs
    height, not width."""
    if not isinstance(panel, CategoricalPanel) or panel.orient == "horizontal" or panel.label_rotation:
        return 0.0
    categories = _panel_categories(panel)
    if not categories:
        return 0.0
    def _lines(category: str) -> list[str]:
        drawn = panel.display_labels.get(category, category).split("\n")
        if panel.show_counts:
            # _draw_categorical_panel appends the count on its own line;
            # it can be the widest line of the label ("LLM" vs "(n=19)").
            drawn = [*drawn, f"(n={len(panel.groups[category])})"]
        return drawn

    widest_line = max((len(line) for c in categories for line in _lines(c)), default=0)
    # Roughly the em width of the tick font, plus room for the y-axis
    # label and tick column.
    per_category_in = (widest_line + 1) * paper_style.FONT_SIZE_TICK * 0.6 / 72.0
    return len(categories) * per_category_in + 1.0


def _panel_categories(panel: CategoricalPanel) -> list[str]:
    """This panel's category rows, in order.

    Empty categories are dropped unless keep_empty_categories -- see that
    field: several axes sharing one category axis must keep the same rows,
    or a column missing one category stops lining up with the shared
    labels.
    """
    ordered = panel.category_order or sorted(panel.groups)
    if panel.keep_empty_categories:
        return list(ordered)
    return [c for c in ordered if panel.groups.get(c)]


def _min_panel_height_in(panel: LinePanel | CategoricalPanel) -> float:
    """The shortest a HORIZONTAL categorical panel can be drawn without
    its category rows, bubble/count lanes, marker/whisker lanes, group
    headers, or per-group threshold labels colliding -- the height
    analogue of _min_panel_width_in. Computed from the SAME
    _forest_row_geometry the actual drawing function uses (never a
    separately hand-tuned estimate that could drift out of sync with it),
    converted to inches via _INCHES_PER_UNIT. Other panel kinds have no
    such constraint."""
    if not isinstance(panel, CategoricalPanel) or panel.orient != "horizontal":
        return 0.0
    categories = _panel_categories(panel)
    if not categories:
        return 0.0
    group_header_starts = set(panel.group_headers)
    _, bubble_lane_y, marker_lane_y, header_anchor_y = _forest_row_geometry(len(categories), group_header_starts)
    if panel.group_headers:
        top = header_anchor_y[min(panel.group_headers)] - _TOP_MARGIN_WITH_HEADER
    else:
        top = bubble_lane_y[0] - _TOP_MARGIN_NO_HEADER
    bottom = marker_lane_y[-1] + _BOTTOM_MARGIN
    data_span_in = (bottom - top) * _INCHES_PER_UNIT
    # Fixed margin for the axis title, x-axis tick labels, and panel
    # heading. Only a starting estimate: the real furniture (which also
    # includes any figure-level legend) is measured after layout by
    # _grow_until_categorical_axes_fit, which grows the figure if this
    # under-reserved.
    return data_span_in + 0.7


def _required_axes_height_in(panel: LinePanel | CategoricalPanel) -> float:
    """Inches the AXES ITSELF must have for this panel's row geometry to
    hold its documented collision budget -- excluding all figure furniture.
    0.0 for panels with no such constraint."""
    if not isinstance(panel, CategoricalPanel) or panel.orient != "horizontal":
        return 0.0
    return max(_min_panel_height_in(panel) - 0.7, 0.0)


def _grow_until_categorical_axes_fit(fig, flat_axes, panels) -> None:
    """Grow the figure until every horizontal categorical panel's AXES is
    at least as tall as its row geometry needs.

    _min_panel_height_in sizes the figure ROW, but the axes only gets what
    is left after the panel title, x tick labels, x label, and any
    figure-level legend. That furniture is roughly constant, so the
    fraction it consumes grows as the panel gets shorter: splitting Figure
    2's panel (a) into two columns halved its row count and left its axes
    at 0.198 in/unit against the 0.26 the geometry assumes -- a 24%
    compression, which is exactly what put the group header on top of a
    count label.

    Measured and corrected rather than estimated, because the furniture's
    real height depends on how many rows the legend wraps to, which is not
    known until it is laid out. Iterated a few times since growing the
    figure can itself reflow the legend.
    """
    for _ in range(4):
        fig.canvas.draw()
        shortfall = 0.0
        for ax, panel in zip(flat_axes, panels):
            required = _required_axes_height_in(panel)
            if required <= 0.0 or not ax.get_visible():
                continue
            actual = ax.get_window_extent().height / fig.dpi
            shortfall = max(shortfall, required - actual)
        if shortfall <= 0.01:
            return
        width_in, height_in = fig.get_size_inches()
        fig.set_size_inches(width_in, height_in + shortfall)


# Colour/width of the rule render_panels draws between two grid columns.
# Deliberately lighter and thinner than any data element: it is a layout
# cue about which axes belong together, and must never read as a plotted
# reference line.
_COLUMN_SEPARATOR_COLOR = "#808080"
_COLUMN_SEPARATOR_WIDTH = 1.1
# Width of the empty grid column the rule sits in, relative to a panel
# column. The rule has to read as a boundary between two groups of panels,
# which it cannot do if it sits as close to them as they sit to each other
# -- the gap around it is what makes it a separator rather than another
# gridline.
_COLUMN_SEPARATOR_GAP_RATIO = 0.16


def _draw_column_separator(fig, axes, spacer_column: int, rows: int, columns: int) -> None:
    """One vertical rule down the centre of the empty `spacer_column`.

    Placed from the REAL post-layout axes positions rather than a fraction
    computed from width_ratios: constrained_layout moves axes to make room
    for tick labels and titles, so a pre-layout estimate lands inside a
    panel instead of between two. Drawing it after the layout pass -- and
    forcing that pass first -- is what makes it land in the gap whatever
    the ratios are.
    """
    from matplotlib.lines import Line2D

    fig.canvas.draw()

    def _tight(column: int) -> list[Any]:
        # TIGHT bounding boxes, not get_position(): a panel's y-axis label
        # and tick labels sit OUTSIDE its axes rectangle, to its left. Using
        # the axes rectangle puts the midpoint inside the right-hand panel's
        # own label block -- the rule lands to the RIGHT of "Accepted MAE"
        # instead of before it, which reads as if the label belonged to the
        # panel on the left.
        boxes = []
        for r in range(rows):
            ax = axes[r][column]
            if not ax.get_visible():
                continue
            box = ax.get_tightbbox(fig.canvas.get_renderer())
            if box is not None:
                boxes.append(box.transformed(fig.transFigure.inverted()))
        return boxes

    left_boxes, right_boxes = _tight(spacer_column - 1), _tight(spacer_column + 1)
    if not left_boxes or not right_boxes:
        return
    # Midpoint of the true gap between the two visual blocks. max()/min()
    # rather than any single row's box, so a row whose axes are inset (a
    # shorter panel) cannot pull the rule over a neighbour's contents.
    x = (max(b.x1 for b in left_boxes) + min(b.x0 for b in right_boxes)) / 2.0
    positions = [
        axes[r][c].get_position()
        for c in (spacer_column - 1, spacer_column + 1)
        for r in range(rows) if axes[r][c].get_visible()
    ]
    # Height spans the AXES, not the tight boxes: a rule as tall as the
    # tick labels and axis titles would overshoot the plotted area.
    y0 = min(b.y0 for b in positions)
    y1 = max(b.y1 for b in positions)
    fig.add_artist(Line2D(
        [x, x], [y0, y1], transform=fig.transFigure,
        color=_COLUMN_SEPARATOR_COLOR, linewidth=_COLUMN_SEPARATOR_WIDTH,
        solid_capstyle="butt", zorder=0.5,
    ))


def render_panels(
    panels: list[LinePanel | CategoricalPanel],
    *,
    columns: int = 1,
    width_in: float | None = None,
    height_in: float | None = None,
    width_ratios: list[float] | None = None,
    separator_after_column: int | None = None,
) -> RenderedFigure:
    """Draw one or more panels into a single multi-panel figure.

    Panels are laid out row-major across `columns`. Every panel shares one
    canvas and one layout pass, so axes line up and the figure has no dead
    space.

    width_in/height_in size ONE panel, in inches. A multi-panel figure
    defaults to narrower panels than a standalone one so the whole figure
    still fits AAAI_TEXTWIDTH_IN at 100% scale.

    width_ratios gives panels in a row unequal widths -- for a row mixing
    a many-category panel with a two-series line panel, equal widths would
    crowd the former while leaving the latter half empty.

    separator_after_column draws one full-height vertical rule to the right
    of that 0-based column. It exists for a row whose panels are NOT all
    peers: when one logical panel is split across two grid columns (Figure
    2's panel (a), one column per domain), nothing else in the layout tells
    a reader where that panel ends and the next begins, and adjacent axes
    read as three equal siblings. The rule is drawn in figure coordinates
    AFTER the layout engine has run, so it lands on the real gap between
    the two columns rather than a position guessed before layout.

    Any LinePanel with legend_mode="shared" contributes its handles/labels
    (deduplicated by label, first occurrence wins) to ONE legend drawn once
    for the whole figure, placed outside and below every panel via
    constrained_layout's "outside lower center" anchor -- so a standalone
    single-panel figure and a multi-panel combined figure both get exactly
    one legend from the same panel spec, never a legend duplicated once
    per panel.
    """
    import matplotlib.pyplot as plt

    if not panels:
        return _empty_figure("No panels")

    columns = max(1, min(columns, len(panels)))
    rows = (len(panels) + columns - 1) // columns
    # An empty grid column carrying the separator rule, so the extra space
    # lands at THAT boundary only -- widening every gap instead would push
    # the panels the rule is meant to group together further apart too.
    spacer_column = (
        separator_after_column + 1
        if separator_after_column is not None and 0 <= separator_after_column < columns - 1
        else None
    )
    multi = len(panels) > 1
    panel_w = width_in if width_in is not None else (paper_style.PANEL_WIDTH_IN_MULTI if multi else paper_style.PANEL_WIDTH_IN)
    panel_h = height_in if height_in is not None else (paper_style.PANEL_HEIGHT_IN_MULTI if multi else paper_style.PANEL_HEIGHT_IN)
    if width_in is None:
        # A categorical panel needs a floor on its width set by how many
        # categories it has to fit side by side. Below that floor the tick
        # labels overlap no matter how they are styled, so grow the canvas
        # rather than shrink the text into illegibility.
        panel_w = max(panel_w, *(_min_panel_width_in(p) for p in panels))
    if height_in is None:
        panel_h = max(panel_h, *(_min_panel_height_in(p) for p in panels))
    with plt.rc_context(paper_style.paper_rc()):
        grid_columns = columns + (1 if spacer_column is not None else 0)
        grid_ratios = list(width_ratios) if width_ratios else [1.0] * columns
        if spacer_column is not None:
            grid_ratios.insert(spacer_column, _COLUMN_SEPARATOR_GAP_RATIO)
        fig, axes = plt.subplots(
            rows, grid_columns,
            figsize=(panel_w * columns, panel_h * rows),
            layout="constrained", squeeze=False,
            gridspec_kw={"width_ratios": grid_ratios},
        )
        panel_columns = [c for c in range(grid_columns) if c != spacer_column]
        flat = [axes[r][c] for r in range(rows) for c in panel_columns]
        if spacer_column is not None:
            for r in range(rows):
                axes[r][spacer_column].set_visible(False)
        shared_handles: list[Any] = []
        shared_labels: list[str] = []
        # Collected separately from shared_handles/labels (LinePanel's own
        # series legend): a CategoricalPanel's marker_shape_legend means
        # something different (shape, not method/domain), so it gets its
        # OWN legend rather than being merged into the same one.
        categorical_handles: list[Any] = []
        categorical_labels: list[str] = []
        for ax, panel in zip(flat, panels):
            if isinstance(panel, CategoricalPanel):
                handles, labels = _draw_categorical_panel(ax, panel)
                for handle, label in zip(handles, labels):
                    if label not in categorical_labels:
                        categorical_handles.append(handle)
                        categorical_labels.append(label)
            else:
                handles, labels = _draw_line_panel(ax, panel)
                if panel.legend_mode == "shared":
                    for handle, label in zip(handles, labels):
                        if label not in shared_labels:
                            shared_handles.append(handle)
                            shared_labels.append(label)
        # A grid slot with no panel would otherwise render as an empty
        # framed box that looks like a result with nothing in it.
        for ax in flat[len(panels):]:
            ax.set_visible(False)

        def _wrap_ncols(labels: list[str], avail_width_in: float) -> int:
            # A single row wide enough to hold every label can be WIDER
            # than the figure itself when labels are long relative to a
            # narrow (e.g. standalone, single-panel) figure. savefig's
            # tight bbox then silently grows the saved file past its
            # nominal size to fit the overflowing legend -- caught via a
            # real rendered PDF (figure2_selective_risk's standalone
            # export came out 4.55in wide against a 3.31in column width).
            # Placing that file at \linewidth in the paper would shrink
            # everything, including text, by the same factor -- exactly
            # the "no text below 7pt at final size" failure this module's
            # physical-size QA exists to catch. Wrapping the legend across
            # enough rows to fit the available width keeps the SAVED
            # file at its true physical size instead.
            char_width_in = paper_style.FONT_SIZE_LEGEND * 0.62 / 72.0
            per_label_width_in = max(
                (len(label) * char_width_in + 0.45 for label in labels), default=1.0
            )
            max_cols = max(1, int(avail_width_in // per_label_width_in))
            return max(1, min(len(labels), max_cols))

        if categorical_handles and shared_handles:
            # Both a categorical marker-shape legend (e.g. Figure 2 panel
            # (a)'s populations) and a line-series legend (panel (b)'s
            # methods) in the same combined figure: one at each outside
            # bottom corner, roughly under the panel each belongs to,
            # rather than merging two unrelated legends into one row or
            # stacking two rows of the same "outside lower center" anchor
            # (which would just overlap).
            fig.legend(
                categorical_handles, categorical_labels, loc="outside lower left",
                ncols=_wrap_ncols(categorical_labels, panel_w),
            )
            fig.legend(
                shared_handles, shared_labels, loc="outside lower right",
                ncols=_wrap_ncols(shared_labels, panel_w),
            )
        elif categorical_handles or shared_handles:
            handles = categorical_handles or shared_handles
            labels = categorical_labels or shared_labels
            fig.legend(
                handles, labels, loc="outside lower center",
                ncols=_wrap_ncols(labels, panel_w * columns),
            )
        # Order matters: grow first (it changes the axes geometry both
        # later passes measure), then size the bubbles to the final width,
        # then place the separator in the final gap.
        _grow_until_categorical_axes_fit(fig, flat, panels)
        _shrink_bubbles_to_fit(fig, axes)
        if spacer_column is not None:
            _draw_column_separator(fig, axes, spacer_column, rows, grid_columns)
        return _finish(fig)


def render_line_chart_svg(
    series: dict[str, list[tuple[float, float]]],
    *,
    title: str = "",
    x_label: str,
    y_label: str,
    log_y: bool = False,
    log_x: bool = False,
    integer_x: bool = False,
    reference_line_y: float | None = None,
    reference_line_label: str = "",
    bands: dict[str, list[tuple[float, float, float]]] | None = None,
    panel_label: str = "",
) -> RenderedFigure:
    """Render a single-panel multi-series line chart.

    series: {series_name: [(x, y), ...]}, each already sorted by x.
    log_x/log_y put that axis on a log10 scale with labeled decade ticks.
    integer_x ticks only at whole numbers (for a count like menu budget B).
    bands: optional {series_name: [(x, lo, hi), ...]} shaded interval,
    supplied from real interval data by the caller.
    `title` becomes the panel's short heading, alongside `panel_label`.
    """
    if not series or not any(series.values()):
        return _empty_figure()
    return render_panels([LinePanel(
        series=series, x_label=x_label, y_label=y_label, facet_title=title,
        panel_label=panel_label, log_x=log_x, log_y=log_y, integer_x=integer_x,
        reference_line_y=reference_line_y, reference_line_label=reference_line_label,
        bands=bands or {},
    )])


def render_categorical_points_with_iqr_svg(
    groups: dict[str, list[float]],
    *,
    title: str = "",
    x_label: str,
    y_label: str,
    category_order: list[str] | None = None,
    reference_line_y: float | None = None,
    reference_line_label: str = "",
    panel_label: str = "",
) -> RenderedFigure:
    """Render one median point + interquartile-range whisker per named
    category. groups: {category_name: [values, ...]}. Categories with zero
    values are omitted entirely, never plotted as a fabricated zero."""
    if not groups or not any(groups.values()):
        return _empty_figure()
    return render_panels([CategoricalPanel(
        groups=groups, x_label=x_label, y_label=y_label, facet_title=title,
        panel_label=panel_label, category_order=category_order,
        reference_line_y=reference_line_y, reference_line_label=reference_line_label,
    )])


def render_table_html(headers: list[str], rows: list[list], *, title: str) -> str:
    """A plain, standalone HTML page containing one table, styled to the
    booktabs conventions every table in the reference papers follows: no
    vertical rules at all, no shaded header fill, and exactly three
    horizontal rules -- a heavy rule above the header, a light one below
    it, and a heavy one closing the body. Numeric columns are right
    aligned and tabular-figure spaced so digits line up in a column; the
    first (label) column is left aligned.
    """
    def _is_numeric_column(index: int) -> bool:
        """Right-align a column only when every body value in it is a
        number, so digits line up. Decided per column from the data rather
        than by position, since a table can have several leading text
        columns."""
        values = [r[index] for r in rows if index < len(r) and str(r[index]) not in ("", "None")]
        if not values:
            return False
        for value in values:
            try:
                float(value)
            except (TypeError, ValueError):
                return False
        return True

    numeric = [_is_numeric_column(c) for c in range(len(headers))]

    def _cls(index: int) -> str:
        return "" if numeric[index] else ' class="l"'

    head_cells = "".join(f"<th{_cls(i)}>{_svg_escape(h)}</th>" for i, h in enumerate(headers))
    body_rows = "".join(
        "<tr>" + "".join(f"<td{_cls(i)}>{_svg_escape(cell)}</td>" for i, cell in enumerate(row)) + "</tr>"
        for row in rows
    )
    return (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        f"<title>{_svg_escape(title)}</title>"
        "<style>"
        "body{font-family:'DejaVu Sans',sans-serif;font-size:13px;color:#111;"
        "margin:24px;max-width:100%}"
        "caption{caption-side:top;text-align:left;font-weight:600;padding:0 0 8px 0}"
        "table{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}"
        "th,td{border:none;padding:4px 12px;text-align:right;white-space:nowrap}"
        "th{font-weight:600}"
        "th.l,td.l{text-align:left}"
        "thead tr{border-top:1.2px solid #111;border-bottom:0.6px solid #111}"
        "tbody tr:last-child{border-bottom:1.2px solid #111}"
        "</style></head><body>"
        f"<table><caption>{_svg_escape(title)}</caption>"
        f"<thead><tr>{head_cells}</tr></thead><tbody>{body_rows}</tbody></table>"
        "</body></html>"
    )
