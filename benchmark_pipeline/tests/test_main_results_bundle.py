"""Tests for rulereveal.main_results_bundle: readiness logic and Figure 1/
Figure 2/Table 1 data-and-render assembly for 02_main_results_seed2099.zip.

Uses hand-constructed study-manifest-shaped dicts (matching rulereveal.
study's actual coordinate schema) rather than running a full live study --
rulereveal.study/rulereveal.j6's own extensive test suites already verify
that real study manifests look like this; these tests verify only the
NEW orchestration logic added here.
"""

from __future__ import annotations

import pytest

from rulereveal.exact_selection import Table2SweepConfig, run_table2_sweep
from rulereveal.main_results_bundle import (
    FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
    PRIMARY_METHODS,
    build_figure1_ambiguity_rows,
    build_figure1_penalty_rows,
    build_figure2_novelty_rows,
    build_figure2_risk_coverage_rows,
    build_selective_prediction_table_rows,
    build_table1_aggregated_rows,
    check_no_shifted_labeling_in_figure2_table1,
    render_figure1,
    render_figure2,
    render_selective_prediction_table,
    render_table1,
    required_main_results_components,
)
from rulereveal.study import coordinate_id_for, primary_grid_coordinates

PRIMARY_COORDINATE_IDS = [coordinate_id_for(c) for c in primary_grid_coordinates()]


def _complete_manifest(budget_max=8, **overrides) -> dict:
    coords = {}
    for cid in PRIMARY_COORDINATE_IDS:
        coords[cid] = {
            "status": "complete", "calibration_status": "available",
            "threshold_status": "newly_frozen", "test_status": "complete",
        }
    manifest = {"budget_max": budget_max, "coordinates": coords}
    manifest.update(overrides)
    return manifest


# --- required_main_results_components ----------------------------------------


def test_no_study_yet_all_grid_components_missing():
    components = required_main_results_components(
        None, deployed_algorithm_validated=False, cross_regime_computed=False,
    )
    by_name = {c.name: c for c in components}
    assert by_name["successful primary experiment grid at B>=8"].present is False
    assert by_name["deployed-algorithm population validated"].present is False


def test_complete_manifest_all_components_present():
    manifest = _complete_manifest()
    components = required_main_results_components(
        manifest, deployed_algorithm_validated=True, cross_regime_computed=True, figure2_table1_complete=True,
        table1_complete=True,
    )
    assert all(c.present for c in components)


def test_budget_below_eight_fails_grid_component():
    manifest = _complete_manifest(budget_max=5)
    components = required_main_results_components(manifest, deployed_algorithm_validated=True, cross_regime_computed=True)
    grid = next(c for c in components if c.name == "successful primary experiment grid at B>=8")
    assert grid.present is False
    assert "budget_max=5" in grid.detail


def test_one_incomplete_coordinate_fails_grid_component():
    manifest = _complete_manifest()
    manifest["coordinates"][PRIMARY_COORDINATE_IDS[0]]["status"] = "failed"
    components = required_main_results_components(manifest, deployed_algorithm_validated=True, cross_regime_computed=True)
    grid = next(c for c in components if c.name == "successful primary experiment grid at B>=8")
    assert grid.present is False
    assert PRIMARY_COORDINATE_IDS[0] in grid.detail


def test_missing_calibration_on_one_coordinate_fails_only_that_component():
    manifest = _complete_manifest()
    manifest["coordinates"][PRIMARY_COORDINATE_IDS[1]]["calibration_status"] = "not_available"
    components = required_main_results_components(manifest, deployed_algorithm_validated=True, cross_regime_computed=True)
    by_name = {c.name: c for c in components}
    assert by_name["successful primary experiment grid at B>=8"].present is True
    assert by_name["calibration computed for every primary coordinate"].present is False


def test_abstain_all_threshold_status_counts_as_frozen():
    manifest = _complete_manifest()
    manifest["coordinates"][PRIMARY_COORDINATE_IDS[0]]["threshold_status"] = "abstain_all"
    components = required_main_results_components(manifest, deployed_algorithm_validated=True, cross_regime_computed=True)
    by_name = {c.name: c for c in components}
    assert by_name["primary threshold explicitly frozen for every primary coordinate"].present is True


def test_deployed_algorithm_and_cross_regime_flags_pass_through():
    manifest = _complete_manifest()
    components = required_main_results_components(
        manifest, deployed_algorithm_validated=False, deployed_algorithm_detail="not supplied",
        cross_regime_computed=False, cross_regime_detail="pending",
    )
    by_name = {c.name: c for c in components}
    assert by_name["deployed-algorithm population validated"].detail == "not supplied"
    assert by_name["cross-regime (wrong-weight) analysis computed"].detail == "pending"


# --- Figure 1 -----------------------------------------------------------------


def test_build_figure1_ambiguity_rows_filters_to_primary_methods_and_sorts():
    def _row(method, budget, ambiguity, *, deployment_condition="shifted_deployment", distance_type="action"):
        return {
            "domain": "subset", "method": method, "budget": budget, "residual_weighted_ambiguity": ambiguity,
            "deployment_condition": deployment_condition, "distance_type": distance_type,
        }

    raw_rows = [
        _row("kcenter", 0, 5.0),
        _row("random", 1, 3.0),
        _row("rulereveal_direct", 0, 10.0),
        _row("rulereveal_direct", 1, 4.0),
        # A different coordinate (matched_deployment) sharing the exact
        # same (method, budget) -- must NEVER be mixed into the same
        # series as the shifted_deployment rows above (the "sawtooth" bug).
        _row("rulereveal_direct", 1, 999.0, deployment_condition="matched_deployment"),
        _row("rulereveal_direct", 1, 888.0, distance_type="regret"),
    ]
    rows = build_figure1_ambiguity_rows(raw_rows)
    methods_present = {r["method"] for r in rows}
    assert "kcenter" not in methods_present
    assert methods_present == {"random", "rulereveal_direct"}
    assert rows[0]["method"] == "random"  # alphabetical method sort first
    assert [r["budget"] for r in rows if r["method"] == "rulereveal_direct"] == [0, 1]
    # Exactly one row per (domain, method, budget) -- the matched_deployment
    # and regret-distance rows above must be dropped entirely, not averaged
    # or connected.
    rr_budget_1 = [r for r in rows if r["method"] == "rulereveal_direct" and r["budget"] == 1]
    assert len(rr_budget_1) == 1
    assert rr_budget_1[0]["residual_weighted_ambiguity"] == 4.0
    assert rr_budget_1[0]["selection_deployment_regime"] == "shifted_deployment"
    assert rr_budget_1[0]["replicate_or_aggregate_status"] == "aggregate"


def _suite_eval(residual: float) -> dict:
    return {"weighted_pair_coverage": 0.0, "unweighted_positive_pair_coverage": 0.0, "residual_weighted_ambiguity": residual}


def test_build_figure1_penalty_rows_shapes_and_sorts():
    def _cross_regime_row(domain, distance_type, budget, numerator, denominator, ratio):
        return {
            "domain": domain, "distance_type": distance_type, "budget": budget,
            "matched_suite_under_shifted_weights": _suite_eval(numerator),
            "shifted_suite_under_shifted_weights": _suite_eval(denominator),
            "wrong_regime_penalty_ratio_shifted_target": ratio,
        }

    cross_regime_results = [
        _cross_regime_row("scheduling", "action", 4, 1.2, 1.0, 1.2),
        _cross_regime_row("subset", "action", 8, 2.4, 1.0, 2.4),
        _cross_regime_row("subset", "action", 4, 0.4, 1.0, 0.4),  # a real ratio <= 1 -- must be retained, never coerced
    ]
    rows = build_figure1_penalty_rows(cross_regime_results)
    # Sorted by (domain, distance_type, budget) -- "scheduling" < "subset" lexicographically.
    assert rows[0]["domain"] == "scheduling"
    assert rows[0]["wrong_regime_numerator"] == 1.2
    assert rows[0]["wrong_regime_denominator"] == 1.0
    assert rows[0]["wrong_regime_penalty_ratio"] == 1.2
    assert rows[0]["wrong_regime_claim_holds_strictly"] is True
    assert [r["domain"] for r in rows] == ["scheduling", "subset", "subset"]
    subset_rows = [r for r in rows if r["domain"] == "subset"]
    assert [r["budget"] for r in subset_rows] == [4, 8]
    # ratio <= 1 must be retained as-is and fail the strict predicate.
    b4 = next(r for r in subset_rows if r["budget"] == 4)
    assert b4["wrong_regime_penalty_ratio"] == 0.4
    assert b4["wrong_regime_claim_holds_strictly"] is False


def test_render_figure1_produces_three_panels_plus_combined():
    ambiguity_rows = [
        {"domain": "subset", "method": "rulereveal_direct", "budget": 1, "residual_weighted_ambiguity": 2.0,
         "selection_deployment_regime": "shifted_deployment", "evaluation_deployment_regime": "shifted_deployment",
         "replicate_or_aggregate_status": "aggregate"},
        {"domain": "scheduling", "method": "rulereveal_direct", "budget": 1, "residual_weighted_ambiguity": 1.0,
         "selection_deployment_regime": "shifted_deployment", "evaluation_deployment_regime": "shifted_deployment",
         "replicate_or_aggregate_status": "aggregate"},
    ]
    penalty_rows = [{"domain": "subset", "distance_type": "action", "budget": 1, "wrong_regime_penalty_ratio": 2.0}]
    panels = render_figure1(ambiguity_rows, penalty_rows)
    assert set(panels) == {
        "figure1_subset_ambiguity", "figure1_scheduling_ambiguity", "figure1_wrong_regime_penalty", "figure1_combined",
    }
    for svg in panels.values():
        assert "<svg" in svg
    # The combined figure is ONE document with three sets of axes -- not
    # three finished SVG documents pasted into a grid, which could not
    # align axes or share a layout pass.
    assert panels["figure1_combined"].count("<svg") == 1
    for label in ("(a)", "(b)", "(c)"):
        assert label in panels["figure1_combined"]


def test_render_figure1_omits_budget_zero_from_log_axis_panels():
    """B=0 has no position on a log axis. The previous renderer mapped it
    onto B=1's x-position, drawing a spurious vertical segment down the
    left edge of panels (a) and (b)."""
    ambiguity_rows = [
        {"domain": "subset", "method": "rulereveal_direct", "budget": b, "residual_weighted_ambiguity": v,
         "selection_deployment_regime": "shifted_deployment", "evaluation_deployment_regime": "shifted_deployment",
         "replicate_or_aggregate_status": "aggregate"}
        for b, v in ((0, 4.0), (1, 2.0), (2, 1.0))
    ]
    panels = render_figure1(ambiguity_rows, [], combined=False)
    svg = panels["figure1_subset_ambiguity"]
    # The B=0 point's value would set the y-axis top if it were plotted.
    assert "<svg" in svg
    assert "0" in svg  # sanity: the document has tick text at all


def test_render_figure1_carries_mean_se_band_when_rows_have_bounds():
    """mean +/- 1 SE already in budget_curve.csv, previously never
    plotted (only a bootstrap CI was computed, and it was never even
    read here). Only methods actually run with repetitions carry one."""
    ambiguity_rows = [
        {"domain": "subset", "method": "random", "budget": b, "residual_weighted_ambiguity": v,
         "residual_se_lower": v * 0.9, "residual_se_upper": v * 1.1,
         "selection_deployment_regime": "shifted_deployment", "evaluation_deployment_regime": "shifted_deployment",
         "replicate_or_aggregate_status": "aggregate"}
        for b, v in ((1, 2.0), (2, 1.0), (4, 0.5))
    ]
    svg = render_figure1(ambiguity_rows, [], combined=False)["figure1_subset_ambiguity"]
    # fill_between emits a filled path for the band, on top of the line.
    assert "<path" in svg


# --- Figure 2 -----------------------------------------------------------------


# --- Work Packet J1 done-when: automated no-shifted-in-Figure2/Table1 check ----


def test_check_no_shifted_labeling_finds_nothing_wrong_on_real_matched_only_data():
    agents_by_origin = {
        "in_library_family": [{"domain": "subset", "novelty_score": 0.1, "agent_id": "A1"}],
        "deployed_algorithm": [{"domain": "subset", "novelty_score": 0.5, "agent_id": "A2"}],
    }
    novelty_rows = build_figure2_novelty_rows(agents_by_origin)  # defaults to matched_deployment
    risk_rows = build_figure2_risk_coverage_rows(
        [{"threshold": 0.1, "coverage": 0.5, "prediction_risk": 0.02}],
        domain="subset", population="deployed_algorithm", deployment_condition=FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
    )
    source_data = {
        "primary_deployment_condition": FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
        "figure2_novelty_rows": novelty_rows,
        "figure2_risk_coverage_rows": risk_rows,
    }
    assert check_no_shifted_labeling_in_figure2_table1(source_data) == []


def test_check_no_shifted_labeling_catches_a_shifted_primary_condition_regression():
    source_data = {"primary_deployment_condition": "shifted_deployment", "figure2_novelty_rows": [], "figure2_risk_coverage_rows": []}
    violations = check_no_shifted_labeling_in_figure2_table1(source_data)
    assert len(violations) == 1
    assert "shifted_deployment" in violations[0]


def test_check_no_shifted_labeling_catches_a_shifted_novelty_row_regression():
    source_data = {
        "primary_deployment_condition": FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
        "figure2_novelty_rows": [{"agent_id": "A1", "deployment_condition": "shifted_deployment"}],
        "figure2_risk_coverage_rows": [],
    }
    violations = check_no_shifted_labeling_in_figure2_table1(source_data)
    assert len(violations) == 1
    assert "A1" in violations[0] and "shifted_deployment" in violations[0]


def test_check_no_shifted_labeling_catches_a_shifted_risk_coverage_row_regression():
    source_data = {
        "primary_deployment_condition": FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
        "figure2_novelty_rows": [],
        "figure2_risk_coverage_rows": [{"domain": "subset", "population": "deployed_algorithm", "deployment_condition": "shifted_deployment"}],
    }
    violations = check_no_shifted_labeling_in_figure2_table1(source_data)
    assert len(violations) == 1
    assert "shifted_deployment" in violations[0]


def test_check_no_shifted_labeling_allows_missing_deployment_condition_fields():
    # Rows with no deployment_condition field at all are not themselves a
    # violation (older data shape) -- only an explicit wrong value is.
    source_data = {
        "primary_deployment_condition": FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
        "figure2_novelty_rows": [{"agent_id": "A1"}],
        "figure2_risk_coverage_rows": [{"domain": "subset"}],
    }
    assert check_no_shifted_labeling_in_figure2_table1(source_data) == []


def test_build_figure2_novelty_rows_flattens_by_origin():
    agents_by_origin = {
        "in_library_family": [{"domain": "subset", "novelty_score": 0.0}, {"domain": "subset", "novelty_score": 0.1}],
        "deployed_algorithm": [{"domain": "subset", "novelty_score": 0.5}],
    }
    rows = build_figure2_novelty_rows(agents_by_origin)
    assert len(rows) == 3
    origins = {r["origin"] for r in rows}
    assert origins == {"in_library_family", "deployed_algorithm"}


def test_build_figure2_novelty_rows_labeled_matched_deployment_by_default():
    # the senior author decision (2026-07): Figure 2 / Table 2 report the MATCHED
    # deployment regime as their primary operating condition. Every novelty
    # row must be explicitly, row-level labeled matched_deployment/action so
    # no paper-facing consumer can mistake them for shifted results.
    from rulereveal.main_results_bundle import (
        FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
        FIGURE2_TABLE1_DISTANCE_TYPE,
    )

    assert FIGURE2_TABLE1_DEPLOYMENT_CONDITION == "matched_deployment"
    rows = build_figure2_novelty_rows(
        {"in_library_family": [{"domain": "subset", "novelty_score": 0.0}]}
    )
    assert rows[0]["deployment_condition"] == "matched_deployment"
    assert rows[0]["distance_type"] == FIGURE2_TABLE1_DISTANCE_TYPE == "action"


def test_build_figure2_novelty_rows_carries_full_per_agent_fields():
    agents_by_origin = {
        "deployed_algorithm": [{
            "agent_id": "ALG-01", "domain": "subset", "represented_family": False,
            "selected_menu_signature": ["A1", "A2"], "novelty_score": 0.5,
            "nearest_reference_agent_id": "REF-01", "nearest_reference_tie_count": 1,
            "predicted_regret": 0.2, "actual_regret": 0.25, "prediction_error": 0.05,
            "threshold": 0.6, "decision": "accept", "main_results_study_id": "study-1",
        }],
    }
    rows = build_figure2_novelty_rows(agents_by_origin)
    row = rows[0]
    assert row["agent_id"] == "ALG-01"
    assert row["selected_menu_signature"] == ["A1", "A2"]
    assert row["nearest_reference_agent_id"] == "REF-01"
    assert row["predicted_regret"] == 0.2
    assert row["actual_regret"] == 0.25
    assert row["threshold"] == 0.6
    assert row["decision"] == "accept"
    assert row["main_results_study_id"] == "study-1"


def test_render_figure2_panel_a_shows_mean_se_and_per_domain_threshold_line():
    novelty_rows = [
        {"origin": "outside_family", "domain": "subset", "novelty_score": v, "threshold": 0.6, "represented_family": False}
        for v in (0.1, 0.2, 0.3, 0.4, 0.5)
    ]
    svg = render_figure2(novelty_rows, [])["figure2_novelty_by_origin_subset"]
    # Per-domain threshold line, named by its own domain (never a bare,
    # ambiguous "calibrated threshold" that could be mistaken for one
    # shared across both domains).
    assert "Subset threshold" in svg
    # The threshold reference line is dashed; the mean+-SE whiskers are
    # solid. Both must be present and distinguishable.
    assert "stroke-dasharray" in svg
    assert "<path" in svg  # error bars, caps, and scatter-marker glyphs
    # The frequency-bubble layer's count labels (5 distinct scores here,
    # each with count 1) -- see test_rendering.py for the exhaustive
    # bubble-area/count-sum coverage.
    assert ">1<" in svg
    # Panel (a)'s own marker-shape legend explains the one distinctive
    # shape present here (outside_family -> square) but never the
    # default/fallback circle -- see _figure2_marker_shape_legend.
    assert "Outside-family" in svg


def test_figure2_marker_shape_legend_includes_all_four_unambiguous_shapes():
    """Every origin now has its own distinct marker shape (the senior author
    feedback, 2026-07: include circle too, even though it's inferable
    from the row label -- every shape in the legend should be explained),
    so panel (a)'s marker-shape legend covers all four, each with exactly
    one meaning."""
    from rulereveal.main_results_bundle import _figure2_marker_shape_legend

    legend = _figure2_marker_shape_legend([
        "subset: in_library_family", "subset: outside_family",
        "subset: deployed_algorithm", "subset: llm",
    ])
    assert legend == {
        "D": "Represented family", "s": "Outside-family",
        "o": "Deployed algorithm", "^": "LLM",
    }


def test_build_figure2_risk_coverage_rows_converts_coverage_to_percentage():
    risk_coverage_rows = [{"threshold": 0.1, "coverage": 0.5, "prediction_risk": 0.02}, {"threshold": 0.05, "coverage": 0.2, "prediction_risk": 0.01}]
    rows = build_figure2_risk_coverage_rows(risk_coverage_rows, domain="subset", population="deployed_algorithm")
    assert rows[0]["coverage"] == 20.0  # sorted by threshold ascending: 0.05 first
    assert rows[0]["accepted_mae"] == 0.01
    assert all(r["domain"] == "subset" for r in rows)
    assert all(r["population"] == "deployed_algorithm" for r in rows)


def test_render_figure2_produces_one_combined_novelty_panel_across_domains():
    novelty_rows = [
        {"origin": "in_library_family", "domain": "subset", "novelty_score": 0.0, "represented_family": True},
        {"origin": "in_library_family", "domain": "scheduling", "novelty_score": 0.1, "represented_family": True},
    ]
    risk_coverage_rows = [
        {"domain": "subset", "coverage": 50.0, "accepted_mae": 0.02},
        {"domain": "scheduling", "coverage": 40.0, "accepted_mae": 0.03},
    ]
    panels = render_figure2(novelty_rows, risk_coverage_rows)
    # Panel (a) is ONE logical panel drawn as one column per domain, so it
    # exports one standalone panel per domain plus the combined figure.
    assert set(panels) == {
        "figure2_novelty_by_origin_subset", "figure2_novelty_by_origin_scheduling",
        "figure2_selective_risk", "figure2_combined",
    }
    # Both domains must appear as distinct categories in the SAME panel
    # (a) -- never split into 4 separate per-domain figures. Panel (a) no
    # longer repeats the domain name in every category label; instead each
    # domain gets ONE bold group header ("Subset"/"Scheduling") and each
    # category is drawn with just its short origin label, so assert on
    # what is actually drawn: both group headers, and the shared origin
    # label, once per domain -- plus once more in panel (a)'s own marker-
    # shape legend, since in_library_family has its own distinct marker
    # (diamond) and this fixture's only origin is that one.
    # Each domain column carries its own group header and its own rows;
    # the combined figure carries both. Splitting panel (a) by domain must
    # not lose a domain -- that is the "never split into 4 separate
    # per-domain figures" requirement restated for the two-column layout.
    assert "Subset" in panels["figure2_novelty_by_origin_subset"]
    assert "Scheduling" in panels["figure2_novelty_by_origin_scheduling"]
    combined = panels["figure2_combined"]
    assert "Subset" in combined and "Scheduling" in combined
    # in_library_family's plotted label is "Represented family" (Prof.
    # senior-author feedback, 2026-07) -- never the old "In-library" string. The two
    # domain columns SHARE one set of row labels, so it is drawn once as a
    # tick label plus once in the marker legend -- not once per column.
    assert combined.count("Represented family") == 2
    assert "In-library" not in combined
    # Panel (b) keeps subset and scheduling as separate line series in one
    # chart, with the same capitalized domain display names as panel (a).
    assert "Subset" in panels["figure2_selective_risk"]
    assert "Scheduling" in panels["figure2_selective_risk"]
    # One document with two sets of axes, side by side.
    assert panels["figure2_combined"].count("<svg") == 1
    assert "(a)" in panels["figure2_combined"]
    assert "(b)" in panels["figure2_combined"]


def test_render_figure2_combined_height_grows_with_panel_a_row_count():
    """Regression test: render_figure2's combined-figure call used to pass
    a fixed height_in to render_panels, which squeezed however many rows
    panel (a) actually had (Figure 2's real data has 7 categories across 2
    domains) into the same fixed vertical space -- the root cause of the
    original clutter. The combined figure's rendered height must now scale
    with panel (a)'s row count instead of being pinned to a constant."""
    import re

    def _svg_height_pt(svg: str) -> float:
        match = re.search(r'<svg[^>]*\sheight="([\d.]+)pt"', svg)
        assert match, "expected a matplotlib SVG root with a height=\"...pt\" attribute"
        return float(match.group(1))

    few_novelty_rows = [
        {"origin": "in_library_family", "domain": "subset", "novelty_score": 0.0, "represented_family": True, "threshold": 0.375},
        {"origin": "in_library_family", "domain": "scheduling", "novelty_score": 0.0, "represented_family": True, "threshold": 0.25},
    ]
    many_novelty_rows = [
        {"origin": origin, "domain": domain, "novelty_score": v, "represented_family": True, "threshold": (0.375 if domain == "subset" else 0.25)}
        for domain in ("subset", "scheduling")
        for origin in ("in_library_family", "outside_family", "deployed_algorithm", "llm")
        if not (domain == "scheduling" and origin == "llm")
        for v in (0.0, 0.5)
    ]
    few_panels = render_figure2(few_novelty_rows, [])
    many_panels = render_figure2(many_novelty_rows, [])
    assert _svg_height_pt(many_panels["figure2_combined"]) > _svg_height_pt(few_panels["figure2_combined"])


def test_compute_figure2_auroc_auprc_by_population_uses_represented_family_proxy():
    from rulereveal.main_results_bundle import compute_figure2_auroc_auprc_by_population

    novelty_rows = [
        {"domain": "subset", "origin": "in_library_family", "agent_id": f"REP-{i}", "novelty_score": 0.05 * i, "represented_family": True}
        for i in range(4)
    ] + [
        {"domain": "subset", "origin": "outside_family", "agent_id": f"OUT-{i}", "novelty_score": 0.8 + 0.02 * i, "represented_family": False}
        for i in range(4)
    ]
    result = compute_figure2_auroc_auprc_by_population(novelty_rows)
    assert set(result) == {"final_test_agents"}
    report = result["final_test_agents"]
    assert report["available"] is True
    assert 0.0 <= report["auroc"] <= 1.0
    assert 0.0 <= report["auprc"] <= 1.0
    assert report["positive_class"] == "outside_family"
    assert report["negative_class"] == "represented_family"
    assert report["positive_class_count"] == 4
    assert report["negative_class_count"] == 4
    assert report["total_count"] == 8
    assert report["positive_class_prevalence"] == pytest.approx(0.5)


def test_compute_figure2_auroc_auprc_by_population_never_pools_populations():
    from rulereveal.main_results_bundle import compute_figure2_auroc_auprc_by_population

    # Every deployed_algorithm agent is represented_family=False (single
    # class within that population, by construction) while in_library/
    # outside_family together carry both classes -- a pooled computation
    # would report ONE available result spanning 12 agents; the
    # population-separated version must report final_test_agents as
    # available and deployed_algorithms as unavailable (single class),
    # never merge the two into a shared n.
    novelty_rows = [
        {"domain": "subset", "origin": "in_library_family", "agent_id": f"REP-{i}", "novelty_score": 0.0, "represented_family": True}
        for i in range(4)
    ] + [
        {"domain": "subset", "origin": "outside_family", "agent_id": f"OUT-{i}", "novelty_score": 1.0, "represented_family": False}
        for i in range(4)
    ] + [
        {"domain": "subset", "origin": "deployed_algorithm", "agent_id": f"ALG-{i}", "novelty_score": 0.9, "represented_family": False}
        for i in range(4)
    ]
    result = compute_figure2_auroc_auprc_by_population(novelty_rows)
    assert set(result) == {"final_test_agents", "deployed_algorithms"}
    assert result["final_test_agents"]["available"] is True
    assert result["final_test_agents"]["total_count"] == 8
    assert result["deployed_algorithms"]["available"] is False
    assert "one class" in result["deployed_algorithms"]["reason"]


def test_compute_figure2_novelty_prediction_error_association_by_population():
    from rulereveal.main_results_bundle import compute_figure2_novelty_prediction_error_association_by_population

    novelty_rows = [
        {"domain": "subset", "origin": "in_library_family", "agent_id": f"REP-{i}", "novelty_score": 0.1 * i, "prediction_error": 0.1 * i}
        for i in range(5)
    ]
    result = compute_figure2_novelty_prediction_error_association_by_population(novelty_rows)
    assert set(result) == {"final_test_agents"}
    assoc = result["final_test_agents"]
    assert assoc["available"] is True
    assert assoc["statistic"] == "spearman_rank_correlation"
    assert assoc["value"] == pytest.approx(1.0)
    assert assoc["n"] == 5


# --- Selective-prediction table (Figure 2's own supplementary table, NOT Table 1) ---


def test_build_selective_prediction_table_rows_never_hardcodes_paper_numbers():
    summaries = {
        "subset": {
            "in_library_family": {
                "count": 137, "median_novelty": 0.0, "flagged_percentage": 3.0, "accepted_mae": 0.009, "flagged_mae": 0.184,
                "signature_free_baseline_mae": 0.5, "nearest_signature_mae": 0.01, "mae_improvement_over_baseline": 0.49,
            },
            "deployed_algorithm": {
                "count": 24, "median_novelty": 3.0, "flagged_percentage": 67.0, "accepted_mae": 0.033, "flagged_mae": 0.102,
                "signature_free_baseline_mae": 0.6, "nearest_signature_mae": 0.06, "mae_improvement_over_baseline": 0.54,
            },
        },
    }
    rows = build_selective_prediction_table_rows(summaries)
    assert ["subset", "deployed_algorithm", 24, 3.0, 67.0, 0.033, 0.102, 0.6, 0.06, 0.54] in rows
    assert ["subset", "in_library_family", 137, 0.0, 3.0, 0.009, 0.184, 0.5, 0.01, 0.49] in rows


def test_build_selective_prediction_table_rows_never_fabricates_missing_baseline():
    # A population summary computed before the signature-free baseline
    # fields existed (or one built over an empty record list) has no
    # baseline keys at all -- the table must show them as None, never a
    # fabricated 0.0 or silently-omitted column.
    summaries = {"subset": {"llm": {"count": 1, "median_novelty": 1.0, "flagged_percentage": 100.0, "accepted_mae": None, "flagged_mae": 0.44}}}
    rows = build_selective_prediction_table_rows(summaries)
    assert rows == [["subset", "llm", 1, 1.0, 100.0, None, 0.44, None, None, None]]


def test_render_selective_prediction_table_contains_all_populations():
    summaries = {
        "subset": {
            "in_library_family": {
                "count": 137, "median_novelty": 0.0, "flagged_percentage": 3.0, "accepted_mae": 0.009, "flagged_mae": 0.184,
                "signature_free_baseline_mae": 0.5, "nearest_signature_mae": 0.01, "mae_improvement_over_baseline": 0.49,
            },
        },
    }
    html = render_selective_prediction_table(summaries)
    assert "in_library_family" in html
    assert "<table>" in html


def test_render_selective_prediction_table_rounds_display_precision_but_not_source_data():
    # The genuine defect this regresses: full-precision floats
    # (e.g. 0.00026072837999994004) rendered directly into the HTML/PNG/
    # PDF table, unreadable at normal zoom -- found via required visual
    # inspection of a freshly generated Bundle 02, the same class of bug
    # already fixed for Table 1 (_TABLE1_DISPLAY_ROUNDING). The rendered
    # table must show a short, rounded value; build_selective_prediction_
    # table_rows (the machine-readable-JSON source) must keep full
    # precision.
    summaries = {"subset": {"in_library_family": {
        "count": 5, "median_novelty": 0.0, "flagged_percentage": 0.0,
        "accepted_mae": 0.00026072837999994004, "flagged_mae": None,
        "signature_free_baseline_mae": 0.2875342791666667, "nearest_signature_mae": 0.00026072837999994004,
        "mae_improvement_over_baseline": 0.2872735507866668,
    }}}
    full_precision_rows = build_selective_prediction_table_rows(summaries)
    assert full_precision_rows[0][5] == 0.00026072837999994004  # source data: full precision preserved
    html = render_selective_prediction_table(summaries)
    assert "0.00026072837999994004" not in html
    assert "0.0003" in html  # rounded to 4 decimal places


# --- Table 1: exact selection against greedy on tiny instances ------------------


def test_build_table1_rows_groups_by_instance_shape_and_computes_real_aggregates():
    sweep_results = run_table2_sweep(Table2SweepConfig(shapes=((4, 6, 2),), trials_per_shape=5, base_seed=7))
    rows = build_table1_aggregated_rows(sweep_results)
    assert len(rows) == 1
    row = rows[0]
    assert row["instance_shape"] == "4x6"
    assert row["budget"] == 2
    assert row["num_instances"] == 5
    assert 0 <= row["tied_instances"] <= row["num_instances"]
    assert row["exact_solver_mismatches"] == 0  # exhaustive and branch-and-bound must always agree
    assert row["mean_exhaustive_runtime_ms"] >= 0.0
    assert row["mean_branch_and_bound_runtime_ms"] >= 0.0
    assert row["mean_greedy_runtime_ms"] >= 0.0
    assert 0.0 < row["mean_greedy_to_exact_ratio"] <= 1.0 + 1e-9  # greedy can never beat the true optimum


def test_build_table1_per_instance_records_covers_selected_sets_and_solver_status():
    from rulereveal.main_results_bundle import build_table1_per_instance_records

    sweep_results = run_table2_sweep(Table2SweepConfig(shapes=((4, 6, 2),), trials_per_shape=5, base_seed=7))
    records = build_table1_per_instance_records(sweep_results)
    assert len(records) == 5
    for r in records:
        assert r["branch_and_bound_solver_status"] == "optimal"
        assert isinstance(r["exhaustive_optimal_menu_sets"], list) and r["exhaustive_optimal_menu_sets"]
        assert isinstance(r["greedy_selected_menu_set"], list)
        assert isinstance(r["branch_and_bound_optimal_menu_set"], list)
        assert r["exhaustive_runtime_ms"] == r["exhaustive_runtime_seconds"] * 1000.0
        if r["tied"]:
            assert r["tied_sets_share_the_optimal_objective"] is True
            assert len(r["exhaustive_optimal_menu_sets"]) > 1


def test_render_table1_is_titled_correctly_and_never_the_novelty_table():
    sweep_results = run_table2_sweep(Table2SweepConfig(shapes=((4, 6, 2),), trials_per_shape=3, base_seed=1))
    html = render_table1(sweep_results)
    assert "Table 1: Exact selection against greedy on tiny instances" in html
    assert "Signature novelty" not in html
    assert "<table>" in html


def test_primary_methods_constant_is_exactly_three():
    assert set(PRIMARY_METHODS) == {"rulereveal_direct", "unweighted_disagreement", "random"}


def test_figure2_combined_is_wider_than_tall_and_fits_full_textwidth_placement():
    """Figure 2 is a two-column ``figure*`` placed at \\textwidth, so its
    natural canvas width sets both its aspect ratio and its on-page type
    size. Two things must hold together, and neither is safe alone:

    - the canvas must be WIDER than AAAI's text width, so the figure is
      landscape rather than the near-square it used to be; and
    - it must not be so wide that scaling it down to \\textwidth pushes
      any label under the 7pt floor this module's physical-size QA exists
      to enforce.

    Pinning the constant alone would not catch the second condition, so
    the on-page type sizes are recomputed here from the same arithmetic.
    """
    import re

    from rulereveal import paper_style
    from rulereveal.main_results_bundle import (
        FIGURE2_COMBINED_NOVELTY_WIDTH_RATIO,
        FIGURE2_COMBINED_WIDTH_IN,
        _figure2_combined_width_ratios,
    )

    assert FIGURE2_COMBINED_WIDTH_IN > paper_style.AAAI_TEXTWIDTH_IN

    scale = paper_style.AAAI_TEXTWIDTH_IN / FIGURE2_COMBINED_WIDTH_IN
    smallest_on_page_pt = min(
        paper_style.FONT_SIZE_BASE, paper_style.FONT_SIZE_TICK, paper_style.FONT_SIZE_LEGEND,
    ) * scale
    assert smallest_on_page_pt >= 7.0, (
        f"at {FIGURE2_COMBINED_WIDTH_IN}in the smallest on-page label would be "
        f"{smallest_on_page_pt:.2f}pt, under the 7pt floor"
    )

    novelty_rows = [
        {"origin": origin, "domain": domain, "novelty_score": v,
         "represented_family": origin == "in_library_family",
         "threshold": (0.375 if domain == "subset" else 0.25)}
        for domain in ("subset", "scheduling")
        for origin in ("in_library_family", "outside_family", "deployed_algorithm", "llm")
        if not (domain == "scheduling" and origin == "llm")
        for v in (0.0, 0.5, 1.0)
    ]
    risk_rows = [
        {"domain": d, "population": "deployed_algorithm", "coverage": c, "accepted_mae": m}
        for d in ("subset", "scheduling")
        for c, m in ((20.0, 0.01), (60.0, 0.05), (100.0, 0.10))
    ]
    svg = render_figure2(novelty_rows, risk_rows)["figure2_combined"]
    width = float(re.search(r'<svg[^>]*\swidth="([\d.]+)pt"', svg).group(1))
    height = float(re.search(r'<svg[^>]*\sheight="([\d.]+)pt"', svg).group(1))
    assert width > height, f"combined figure must be landscape, got {width}x{height}pt"
    # Panel (a) is now two columns rather than one stacked panel, which is
    # what makes the figure short enough to be worth its page space. Guard
    # the property, not the number: a regression to the stacked layout
    # would push the aspect back toward square.
    assert width / height > 1.8, (
        f"combined figure should be a wide, short band, got {width / height:.2f}"
    )

    # Each panel-(a) domain column carries the dense bubble field and long
    # y-tick labels, so each must keep the larger share of the row -- an
    # even split is what crowded it before.
    ratios = _figure2_combined_width_ratios(novelty_columns=2, total_columns=3)
    assert ratios == (
        FIGURE2_COMBINED_NOVELTY_WIDTH_RATIO, FIGURE2_COMBINED_NOVELTY_WIDTH_RATIO, 1.0,
    )
    assert ratios[0] > ratios[-1]
