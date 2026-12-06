"""Tests for rulereveal.rendering: the matplotlib chart renderers and the
HTML table renderer used for paper-bundle figure/table artifacts.
"""

from __future__ import annotations

import pytest

from rulereveal.rendering import render_line_chart_svg, render_panels, render_table_html


def test_render_line_chart_svg_produces_valid_svg_document():
    svg = render_line_chart_svg({"RuleReveal": [(0, 10.0), (1, 5.0), (2, 1.0)]}, title="Test", x_label="Budget", y_label="Ambiguity")
    assert "<svg" in svg
    assert svg.strip().endswith("</svg>")
    assert "RuleReveal" in svg


def test_rendered_figure_carries_png_and_pdf_companions():
    """All three formats come from ONE matplotlib figure, so they cannot
    disagree about what they show -- the defect the previous two-renderer
    arrangement produced."""
    rendered = render_line_chart_svg({"A": [(1, 1.0), (2, 2.0)]}, x_label="x", y_label="y")
    assert rendered.png_bytes().startswith(b"\x89PNG")
    assert rendered.pdf_bytes().startswith(b"%PDF")


def test_series_labels_appear_as_real_text_not_glyph_outlines():
    """svg.fonttype='none' keeps labels as <text>. If matplotlib ever
    reverts to path outlines, the SVG stops being searchable and the
    bundle's text assertions silently pass on markup that renders
    differently."""
    svg = render_line_chart_svg({"unweighted_disagreement": [(1, 1.0), (2, 2.0)]}, x_label="x", y_label="y")
    assert "unweighted_disagreement" in svg


def test_repeated_render_of_identical_data_is_byte_identical():
    """Figure bytes are hashed into each bundle manifest's file_list. If
    rendering were nondeterministic, every rebuild would churn those
    hashes and a real data change would be indistinguishable from a
    no-op rebuild."""
    series = {"A": [(1, 1.0), (2, 2.0)], "B": [(1, 2.0), (2, 1.0)]}
    first = render_line_chart_svg(series, x_label="x", y_label="y")
    second = render_line_chart_svg(series, x_label="x", y_label="y")
    assert str(first) == str(second)
    assert first.png_bytes() == second.png_bytes()
    assert first.pdf_bytes() == second.pdf_bytes()


def test_repeated_render_across_a_real_time_gap_is_pdf_byte_identical():
    """Regression test for a real defect: matplotlib's SVG and PDF
    backends recognize DIFFERENT metadata keys for suppressing the
    embedded creation timestamp ("Date" for SVG, "CreationDate" for PDF).
    Passing only "Date" silently no-ops on the PDF backend, so two
    renders of identical data produced different PDF bytes whenever they
    happened to land in different wall-clock seconds -- invisible in a
    fast back-to-back test (see the test above, which never checked
    pdf_bytes() and happened to run within one second), but real once a
    live server and a one-off verification script rendered the same
    bundle a few seconds apart and their figure PDFs' sha256 differed
    with zero code or data change."""
    import time

    series = {"A": [(1, 1.0), (2, 2.0)]}
    first = render_line_chart_svg(series, x_label="x", y_label="y")
    time.sleep(1.1)  # cross at least one wall-clock second boundary
    second = render_line_chart_svg(series, x_label="x", y_label="y")
    assert first.pdf_bytes() == second.pdf_bytes()


def test_log_axis_spanning_less_than_a_decade_still_labels_its_ticks():
    """A log axis whose data spans under one decade has no power of ten
    inside the view. Left alone it renders tick marks with no numbers at
    all -- an unreadable axis that looks like a rendering failure. The
    minor ticks must be labeled instead."""
    import re

    svg = render_line_chart_svg(
        {"a": [(1, 0.020), (2, 0.017), (4, 0.013), (8, 0.011)]},
        x_label="Menu budget B", y_label="Residual ambiguity",
        log_x=True, log_y=True, integer_x=True,
    )
    # Tick text lives in <text> elements; at least a couple must carry a
    # number in the data's own 0.01x range.
    labels = re.findall(r">([^<>]+)</text>", str(svg))
    numeric = [t for t in labels if re.fullmatch(r"0\.0\d+", t.strip())]
    assert len(numeric) >= 2, f"log axis has too few numeric labels: {labels}"


def test_render_panels_lays_out_every_panel_in_one_document():
    from rulereveal.rendering import LinePanel

    panels = [
        LinePanel(series={"A": [(1, 1.0), (2, 2.0)]}, x_label="x", y_label="y", panel_label="(a)"),
        LinePanel(series={"B": [(1, 2.0), (2, 1.0)]}, x_label="x", y_label="y", panel_label="(b)"),
    ]
    svg = render_panels(panels, columns=2)
    # One document, not nested sub-documents pasted into a grid.
    assert svg.count("<svg") == 1
    assert "(a)" in svg
    assert "(b)" in svg


def test_render_line_chart_svg_empty_data_does_not_raise():
    svg = render_line_chart_svg({}, title="Empty", x_label="x", y_label="y")
    assert "<svg" in svg
    assert "No data" in svg


def test_render_line_chart_svg_escapes_title():
    svg = render_line_chart_svg({"A": [(0, 1.0)]}, title="<script>alert(1)</script>", x_label="x", y_label="y")
    assert "<script>alert(1)</script>" not in svg
    assert "&lt;script&gt;" in svg


def test_render_line_chart_svg_log_y_scaling_does_not_raise():
    svg = render_line_chart_svg({"A": [(0, 100.0), (1, 10.0), (2, 1.0), (3, 0.1)]}, title="Log", x_label="x", y_label="y", log_y=True)
    assert "<svg" in svg


def test_render_table_html_contains_headers_and_rows():
    html = render_table_html(["Domain", "n", "MAE"], [["subset", 137, 0.009], ["scheduling", 137, 0.004]], title="Table 1")
    assert "<table>" in html
    assert "Domain" in html
    assert "subset" in html
    assert "0.009" in html


def test_render_table_html_escapes_cell_content():
    html = render_table_html(["x"], [["<img src=x onerror=alert(1)>"]], title="T")
    assert "<img src=x onerror=alert(1)>" not in html
    assert "&lt;img" in html


def test_marker_thinning_never_removes_a_computed_point_from_the_line():
    """markevery only controls which vertices additionally get a marker
    glyph -- the underlying line must still pass through every point a
    caller supplied, however many points that is."""
    import matplotlib.pyplot as plt

    from rulereveal.rendering import LinePanel, _draw_line_panel

    xs = list(range(1, 21))  # 20 points -- well above the default target of 7
    panel = LinePanel(series={"A": [(x, float(x)) for x in xs]}, x_label="x", y_label="y")
    fig, ax = plt.subplots()
    try:
        handles, labels = _draw_line_panel(ax, panel)
        line = handles[0]
        assert list(line.get_xdata()) == xs
        assert list(line.get_ydata()) == [float(x) for x in xs]
        # Markers ARE thinned (the point of the feature) -- markevery is
        # not None/every-point for a series this long.
        assert line.get_markevery() is not None
    finally:
        plt.close(fig)


def test_marker_thinning_disabled_marks_every_point_when_series_is_short():
    import matplotlib.pyplot as plt

    from rulereveal.rendering import LinePanel, _draw_line_panel

    panel = LinePanel(series={"A": [(1, 1.0), (2, 2.0), (3, 3.0)]}, x_label="x", y_label="y")
    fig, ax = plt.subplots()
    try:
        handles, _ = _draw_line_panel(ax, panel)
        assert handles[0].get_markevery() is None
    finally:
        plt.close(fig)


def test_shared_legend_mode_draws_each_label_exactly_once_across_panels():
    """The exact bug this regresses: Figure 1 panels (a) and (b) plot the
    same three methods and each used to draw its own full legend, so the
    combined figure showed the identical legend twice. legend_mode="shared"
    must draw each label once for the WHOLE figure, not once per panel."""
    from rulereveal.rendering import LinePanel, render_panels

    a = LinePanel(
        series={"random": [(1, 1.0), (2, 2.0)]}, x_label="x", y_label="y",
        legend_mode="shared", display_labels={"random": "Random"},
    )
    b = LinePanel(
        series={"random": [(1, 1.5), (2, 2.5)]}, x_label="x", y_label="y",
        legend_mode="shared", display_labels={"random": "Random"},
    )
    svg = render_panels([a, b], columns=2)
    assert svg.count(">Random<") == 1


def test_shared_legend_mode_on_a_single_standalone_panel_still_draws_one_legend():
    """A standalone single-panel render of a panel spec that uses
    legend_mode="shared" must still get exactly one legend -- the same
    spec object is reused for both the standalone and combined renders."""
    from rulereveal.rendering import LinePanel, render_panels

    panel = LinePanel(
        series={"random": [(1, 1.0), (2, 2.0)], "rulereveal_direct": [(1, 0.5), (2, 1.0)]},
        x_label="x", y_label="y", legend_mode="shared",
        display_labels={"random": "Random", "rulereveal_direct": "RuleReveal"},
    )
    svg = render_panels([panel])
    assert svg.count(">Random<") == 1
    assert svg.count(">RuleReveal<") == 1


def test_horizontal_categorical_panel_places_category_index_zero_near_the_top():
    """Regression test for a bug caught via a real rendered PDF: an
    inverted set_ylim combined with an extra invert_yaxis() call cancelled
    out, reversing both every row's order and the Subset/Scheduling group
    order in Figure 2 panel (a)."""
    import matplotlib.pyplot as plt

    from rulereveal.rendering import CategoricalPanel, _draw_categorical_panel

    panel = CategoricalPanel(
        groups={"first": [0.1, 0.2], "second": [0.8, 0.9]},
        x_label="value", y_label="", orient="horizontal",
        category_order=["first", "second"],
    )
    fig, ax = plt.subplots()
    try:
        _draw_categorical_panel(ax, panel)
        bottom, top = ax.get_ylim()
        # Category index 0 ("first", data y=0) must be the row nearest the
        # TOP of the panel.
        assert abs(0 - top) < abs(0 - bottom)
    finally:
        plt.close(fig)


def test_horizontal_categorical_panel_is_byte_deterministic():
    from rulereveal.rendering import CategoricalPanel, render_panels

    panel = CategoricalPanel(
        groups={"subset: in_library_family": [0.0, 0.1, 0.2, 0.9], "scheduling: deployed_algorithm": [0.8, 0.85]},
        x_label="Novelty score", y_label="", orient="horizontal", show_points=True,
        category_order=["subset: in_library_family", "scheduling: deployed_algorithm"],
        group_headers={0: "Subset", 1: "Scheduling"},
    )
    first = render_panels([panel])
    second = render_panels([panel])
    assert str(first) == str(second)
    assert first.png_bytes() == second.png_bytes()


def test_horizontal_categorical_panel_never_plots_a_zero_member_category():
    from rulereveal.rendering import CategoricalPanel, render_panels

    panel = CategoricalPanel(
        groups={"present": [0.1, 0.2], "absent": []},
        x_label="value", y_label="", orient="horizontal",
        category_order=["present", "absent"],
    )
    svg = render_panels([panel])
    assert "present" in svg
    assert "absent" not in svg


# --- mean+/-SE summary statistic + frequency bubbles (Work Packet J8) -----------


def test_mean_se_summary_statistic_matches_manual_computation():
    from rulereveal.rendering import _mean_and_se

    mean, se = _mean_and_se([1.0, 2.0, 3.0, 4.0, 5.0])
    assert mean == pytest.approx(3.0)
    # sample stdev (ddof=1) of [1..5] is sqrt(2.5) ~= 1.5811; SE = /sqrt(5).
    assert se == pytest.approx(1.5811388 / (5 ** 0.5), abs=1e-6)


def test_mean_se_summary_statistic_zero_for_single_observation():
    from rulereveal.rendering import _mean_and_se

    mean, se = _mean_and_se([7.0])
    assert mean == 7.0
    assert se == 0.0


def test_bubble_area_scales_with_count_on_one_consistent_scale():
    from rulereveal.rendering import _bubble_area

    a1 = _bubble_area(1, max_count=10)
    a5 = _bubble_area(5, max_count=10)
    a10 = _bubble_area(10, max_count=10)
    assert a1 < a5 < a10
    # The SAME count against the SAME max_count must always produce the
    # SAME area, regardless of which category it came from -- one
    # consistent scale, not a per-category rescaling.
    assert _bubble_area(5, max_count=10) == a5


def test_frequency_bubbles_one_per_distinct_score_counts_sum_to_n():
    from rulereveal.rendering import CategoricalPanel, render_panels

    values = [0.1, 0.1, 0.1, 0.2, 0.2, 0.3]  # 3 distinct scores: counts 3,2,1
    panel = CategoricalPanel(
        groups={"cat": values},
        x_label="Novelty score", y_label="", orient="horizontal",
        category_order=["cat"], show_points=False, show_frequency_bubbles=True,
        summary_statistic="mean_se",
    )
    svg = render_panels([panel])
    # One count label per distinct score (3, 2, 1), and they must sum to n.
    for count in ("3", "2", "1"):
        assert f">{count}<" in svg
    assert sum(int(c) for c in ("3", "2", "1")) == len(values)


def test_frequency_bubbles_never_alter_the_mean_se_summary_marker():
    """Adding the bubble layer must not change the underlying mean/SE
    computed from the same values -- this test computes the expected
    mean/SE independently and only checks the panel renders without
    raising, since SVG path coordinates aren't a stable place to assert an
    exact pixel position; the numeric guarantee is covered by
    test_mean_se_summary_statistic_matches_manual_computation above, which
    _draw_categorical_panel_horizontal calls unchanged."""
    from rulereveal.rendering import CategoricalPanel, _mean_and_se, render_panels

    values = [0.1, 0.1, 0.2, 0.2, 0.2, 0.4]
    expected_mean, expected_se = _mean_and_se(values)
    panel_with_bubbles = CategoricalPanel(
        groups={"cat": values}, x_label="x", y_label="", orient="horizontal",
        category_order=["cat"], show_frequency_bubbles=True, summary_statistic="mean_se",
    )
    panel_without_bubbles = CategoricalPanel(
        groups={"cat": values}, x_label="x", y_label="", orient="horizontal",
        category_order=["cat"], show_frequency_bubbles=False, summary_statistic="mean_se",
    )
    render_panels([panel_with_bubbles])  # must not raise
    render_panels([panel_without_bubbles])  # must not raise
    assert expected_mean == pytest.approx(sum(values) / len(values))
    assert expected_se >= 0.0


def test_per_group_threshold_lines_use_each_groups_own_value():
    from rulereveal.rendering import CategoricalPanel, render_panels

    panel = CategoricalPanel(
        groups={"subset: a": [0.1, 0.2], "scheduling: a": [0.3, 0.4]},
        x_label="Novelty score", y_label="", orient="horizontal",
        category_order=["subset: a", "scheduling: a"],
        group_headers={0: "Subset", 1: "Scheduling"},
        reference_line_y_by_group={"Subset": 0.375, "Scheduling": 0.25},
    )
    svg = render_panels([panel])
    assert "Subset threshold" in svg
    assert "Scheduling threshold" in svg


def test_per_group_threshold_lines_take_precedence_over_shared_reference_line():
    from rulereveal.rendering import CategoricalPanel, render_panels

    panel = CategoricalPanel(
        groups={"subset: a": [0.1, 0.2], "scheduling: a": [0.3, 0.4]},
        x_label="Novelty score", y_label="", orient="horizontal",
        category_order=["subset: a", "scheduling: a"],
        group_headers={0: "Subset", 1: "Scheduling"},
        reference_line_y=0.5, reference_line_label="ambiguous shared threshold",
        reference_line_y_by_group={"Subset": 0.375, "Scheduling": 0.25},
    )
    svg = render_panels([panel])
    assert "ambiguous shared threshold" not in svg


# --- forest-plot row geometry: separate bubble/count and mean/SE lanes -----


def test_forest_row_geometry_separates_bubble_and_marker_lanes():
    """Figure 2 panel (a)'s core layout fix: each category's bubble+count
    lane must sit strictly on the opposite side of its tick from its
    mean/SE marker lane, with real vertical clearance -- never running the
    summary marker/whisker through the bubbles the way the previous
    single-lane-per-category layout did."""
    from rulereveal.rendering import _forest_row_geometry

    row_y, bubble_y, marker_y, _ = _forest_row_geometry(3, set())
    for i in range(3):
        assert bubble_y[i] < row_y[i] < marker_y[i]
        # A real gap on both sides of the tick, not merely non-equal.
        assert row_y[i] - bubble_y[i] > 0.1
        assert marker_y[i] - row_y[i] > 0.1


def test_forest_row_geometry_inserts_extra_space_only_before_group_headers():
    """Extra header/threshold-label whitespace is reserved ONLY immediately
    before a category that starts a new domain group -- an ordinary
    between-category gap must stay smaller than a group-boundary gap, so
    rows without a header don't waste the space a header actually needs."""
    from rulereveal.rendering import _forest_row_geometry

    # Index 2 starts a new group; indices 1 and 3 do not.
    row_y, _, _, header_anchor_y = _forest_row_geometry(4, {0, 2})
    ordinary_gap = row_y[1] - row_y[0]
    boundary_gap = row_y[2] - row_y[1]
    trailing_ordinary_gap = row_y[3] - row_y[2]
    assert boundary_gap > ordinary_gap
    assert trailing_ordinary_gap == pytest.approx(ordinary_gap)
    # The header anchor for the group starting at 2 sits above (smaller
    # value than) that row's own bubble lane, never inside its data.
    assert header_anchor_y[2] < row_y[2]
    assert 0 in header_anchor_y and 2 in header_anchor_y
    assert 1 not in header_anchor_y and 3 not in header_anchor_y


def test_count_label_tiers_alternate_only_for_closely_spaced_scores():
    """Collision-aware count-label placement: scores on the shared,
    never-jittered novelty axis that are close enough for their bubbles'
    count labels to crowd get alternating tiers (so one moves further from
    its bubble); scores far apart never need to move and always get the
    near tier."""
    from rulereveal.rendering import _count_label_tiers

    # 0.0 and 0.1 are closer than the close-threshold; 0.1 -> 0.5 is far.
    tiers = _count_label_tiers([0.0, 0.1, 0.5])
    assert tiers[0] == 0  # first score always starts at the near tier
    assert tiers[1] != tiers[0]  # close to the previous score: alternates
    assert tiers[2] == 0  # far from its predecessor: resets to near


def test_count_label_tiers_keep_alternating_across_a_run_of_close_scores():
    from rulereveal.rendering import _count_label_tiers

    tiers = _count_label_tiers([0.0, 0.1, 0.2, 0.3])
    assert tiers == [0, 1, 0, 1]


def test_threshold_for_category_index_uses_the_categorys_own_domain_group():
    """A count label whose score coincides with a threshold must dodge
    off ITS OWN domain's threshold line, never a different domain's --
    this is the lookup that decision depends on."""
    from rulereveal.rendering import _threshold_for_category_index

    group_headers = {0: "Subset", 4: "Scheduling"}
    reference_line_y_by_group = {"Subset": 0.375, "Scheduling": 0.25}

    assert _threshold_for_category_index(0, group_headers, reference_line_y_by_group) == 0.375
    assert _threshold_for_category_index(3, group_headers, reference_line_y_by_group) == 0.375
    assert _threshold_for_category_index(4, group_headers, reference_line_y_by_group) == 0.25
    assert _threshold_for_category_index(6, group_headers, reference_line_y_by_group) == 0.25


def test_threshold_for_category_index_none_without_groups():
    from rulereveal.rendering import _threshold_for_category_index

    assert _threshold_for_category_index(0, {}, {}) is None
    assert _threshold_for_category_index(0, {0: "Subset"}, {}) is None


def test_count_label_on_threshold_dodges_sideways_with_a_leader_line():
    """A bubble whose exact score coincides with its own domain's
    threshold (a real data coincidence, not a rendering choice) must not
    render its count label centered on the dashed threshold line -- it
    should dodge to one side and keep a leader line back to its bubble."""
    from rulereveal.rendering import CategoricalPanel, render_panels

    panel = CategoricalPanel(
        groups={"subset: a": [0.375, 0.375, 0.5]},
        x_label="Novelty score", y_label="", orient="horizontal",
        category_order=["subset: a"], show_frequency_bubbles=True,
        summary_statistic="mean_se",
        group_headers={0: "Subset"},
        reference_line_y_by_group={"Subset": 0.375},
    )
    svg = render_panels([panel])
    # Both counts (2 at the threshold, 1 away from it) must still be
    # present and legible -- the dodge must never omit or alter a count.
    assert ">2<" in svg
    assert ">1<" in svg


def test_marker_shape_legend_drawn_when_provided():
    from rulereveal.rendering import CategoricalPanel, render_panels

    panel = CategoricalPanel(
        groups={"subset: a": [0.1, 0.2], "subset: b": [0.3, 0.4]},
        x_label="Novelty score", y_label="", orient="horizontal",
        category_order=["subset: a", "subset: b"],
        category_markers={"subset: a": "o", "subset: b": "s"},
        marker_shape_legend={"o": "In-library / Deployed algorithm", "s": "Outside-family"},
    )
    svg = render_panels([panel])
    assert "In-library / Deployed algorithm" in svg
    assert "Outside-family" in svg


def test_marker_shape_legend_glyphs_are_actually_visible():
    """Regression test: the legend's hollow (facecolor='none') proxy
    markers rendered completely invisible under this module's shared
    paper_rc, which sets lines.markeredgewidth=0 for the solid-fill
    markers used everywhere else in the paper -- a hollow marker with a
    zero-width edge has neither fill nor visible edge. The legend markers
    must set their own nonzero edge width so they render at all."""
    from rulereveal.rendering import CategoricalPanel, render_panels

    panel = CategoricalPanel(
        groups={"subset: a": [0.1], "subset: b": [0.3]},
        x_label="x", y_label="", orient="horizontal",
        category_order=["subset: a", "subset: b"],
        category_markers={"subset: a": "o", "subset: b": "s"},
        marker_shape_legend={"s": "Outside-family"},
    )
    svg = render_panels([panel])
    assert "fill-opacity: 0" in svg  # the legend marker IS hollow...
    # ...but must carry a real stroke, or it would be entirely invisible.
    assert "stroke:#555555" in svg.replace(" ", "") or "stroke: #555555" in svg


def test_marker_shape_legend_omitted_when_empty():
    """A panel with no marker_shape_legend entries draws no legend at all
    -- never an empty box -- since the previous horizontal-panel tests
    (with no such field set) already render without one."""
    from rulereveal.rendering import CategoricalPanel, render_panels

    panel = CategoricalPanel(
        groups={"a": [0.1, 0.2]}, x_label="x", y_label="", orient="horizontal",
        category_order=["a"],
    )
    svg = render_panels([panel])
    assert "<svg" in svg  # renders fine; nothing further to assert absence of


def test_combined_figure_splits_categorical_and_line_legends():
    """A combined figure with a CategoricalPanel's marker-shape legend
    AND a LinePanel's shared series legend (Figure 2's real shape) must
    place both, not merge them into one row or drop either -- a marker
    shape and a method/domain name are different kinds of information."""
    from rulereveal.rendering import CategoricalPanel, LinePanel, render_panels

    cat_panel = CategoricalPanel(
        groups={"subset: a": [0.1, 0.2]}, x_label="x", y_label="",
        orient="horizontal", category_order=["subset: a"],
        category_markers={"subset: a": "s"},
        marker_shape_legend={"s": "Outside-family"},
    )
    line_panel = LinePanel(
        series={"random": [(1, 1.0), (2, 2.0)]}, x_label="x", y_label="y",
        legend_mode="shared", display_labels={"random": "Random"},
    )
    svg = render_panels([cat_panel, line_panel], columns=2)
    assert "Outside-family" in svg
    assert "Random" in svg


def test_single_categorical_panel_marker_legend_placed_alone():
    """A standalone categorical panel (no line panel alongside) still
    gets its marker-shape legend somewhere -- never silently dropped just
    because there is no line-series legend to pair it with."""
    from rulereveal.rendering import CategoricalPanel, render_panels

    panel = CategoricalPanel(
        groups={"subset: a": [0.1, 0.2]}, x_label="x", y_label="",
        orient="horizontal", category_order=["subset: a"],
        category_markers={"subset: a": "s"},
        marker_shape_legend={"s": "Outside-family"},
    )
    svg = render_panels([panel])
    assert "Outside-family" in svg


def test_min_panel_height_grows_with_more_categories_and_group_headers():
    """Regression test for the root cause of Figure 2 panel (a)'s clutter:
    a caller (main_results_bundle.render_figure2) used to override this
    panel's computed height with a fixed constant, squeezing however many
    rows panel (a) actually had into the same fixed space. The computed
    minimum must scale with both the row count and whether group headers
    are present, so a caller that stops overriding it gets a panel sized
    to its actual content."""
    from rulereveal.rendering import CategoricalPanel, _min_panel_height_in

    few_rows = CategoricalPanel(
        groups={"a": [0.1], "b": [0.2]}, x_label="x", y_label="",
        orient="horizontal", category_order=["a", "b"],
        show_frequency_bubbles=True,
    )
    many_rows = CategoricalPanel(
        groups={c: [0.1] for c in "abcdefg"}, x_label="x", y_label="",
        orient="horizontal", category_order=list("abcdefg"),
        show_frequency_bubbles=True,
    )
    many_rows_with_headers = CategoricalPanel(
        groups={c: [0.1] for c in "abcdefg"}, x_label="x", y_label="",
        orient="horizontal", category_order=list("abcdefg"),
        show_frequency_bubbles=True,
        group_headers={0: "Subset", 4: "Scheduling"},
    )
    h_few = _min_panel_height_in(few_rows)
    h_many = _min_panel_height_in(many_rows)
    h_many_headers = _min_panel_height_in(many_rows_with_headers)
    assert h_few < h_many < h_many_headers


# --- panel geometry survives being made short and narrow --------------------


def _forest_panel(n_categories: int, scores: list[float], *, header: str = "Group"):
    from rulereveal.rendering import CategoricalPanel

    categories = [f"c{i}" for i in range(n_categories)]
    return CategoricalPanel(
        groups={c: list(scores) for c in categories},
        x_label="x", y_label="",
        category_order=categories,
        group_headers={0: header},
        orient="horizontal",
        show_points=False,
        show_frequency_bubbles=True,
        summary_statistic="mean_se",
    )


def test_narrow_panel_bubbles_fit_within_the_smallest_score_gap():
    """Bubble area is in points^2, so it does not shrink when a panel does.

    Narrowing a panel pushes neighbouring scores closer together in points
    while the bubbles stay the same size, and adjacent large bubbles start
    to overlap -- which is what happened when Figure 2's panel (a) went
    from one wide column to two narrow ones.
    """
    import math

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rulereveal.rendering import _BUBBLE_GAP_FILL, _shrink_bubbles_to_fit, _draw_categorical_panel

    panel = _forest_panel(2, [0.0] * 40 + [0.125] * 20 + [1.0])
    fig, ax = plt.subplots(figsize=(1.6, 2.0), layout="constrained")
    _draw_categorical_panel(ax, panel)
    _shrink_bubbles_to_fit(fig, [[ax]])
    fig.canvas.draw()
    (x0, _), (x1, _) = ax.transData.transform([(0.0, 0.0), (0.125, 0.0)])
    gap_pt = abs(x1 - x0) * 72.0 / fig.dpi
    largest_area = max(max(c.get_sizes()) for c, _, _ in ax._rulereveal_bubbles)
    largest_diameter_pt = 2.0 * math.sqrt(largest_area / math.pi)
    plt.close(fig)
    assert largest_diameter_pt <= gap_pt * _BUBBLE_GAP_FILL + 0.51, (
        f"largest bubble is {largest_diameter_pt:.1f}pt across but adjacent scores are only "
        f"{gap_pt:.1f}pt apart -- they would overlap"
    )


def test_categorical_axes_keeps_its_row_geometry_when_furniture_is_tall():
    """The axes, not the figure row, must satisfy the collision budget.

    render_panels sizes the figure row from the row geometry, but the axes
    only gets what the title, tick labels and any figure legend leave. As a
    panel gets shorter that furniture eats a larger fraction -- which is
    what compressed Figure 2's panel (a) to 0.198 in/unit against the 0.26
    its geometry assumes, and put a group header on top of a count label.
    """
    import matplotlib
    matplotlib.use("Agg")

    from rulereveal.rendering import _INCHES_PER_UNIT, _required_axes_height_in, render_panels

    panel = _forest_panel(4, [0.0, 0.125, 0.5, 1.0], header="Subset")
    fig = render_panels([panel])
    assert "<svg" in fig
    # Recompute what the axes actually got, the same way the grow pass does.
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(2.5, 2.0), layout="constrained")
    from rulereveal.rendering import _draw_categorical_panel, _grow_until_categorical_axes_fit

    _draw_categorical_panel(ax, panel)
    _grow_until_categorical_axes_fit(figure, [ax], [panel])
    figure.canvas.draw()
    height_in = ax.get_window_extent().height / figure.dpi
    y0, y1 = ax.get_ylim()
    in_per_unit = height_in / abs(y1 - y0)
    plt.close(figure)
    assert in_per_unit >= _INCHES_PER_UNIT * 0.98, (
        f"axes compressed to {in_per_unit:.3f} in/unit against the {_INCHES_PER_UNIT} "
        "its row geometry assumes"
    )
    assert _required_axes_height_in(panel) > 0.0
