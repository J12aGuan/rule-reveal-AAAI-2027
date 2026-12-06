"""Canonical exporter for 02_main_results_seed2099.zip.

Assembles ONLY already-computed, already-saved scientific outputs from a
study's primary grid (rulereveal.study), the deployed-algorithm out-of-
library case study (rulereveal.deployed_algorithm_analysis), and the
cross-regime/wrong-weight analysis (rulereveal.cross_regime_analysis) --
never recomputes anything. Readiness is evaluated by
rulereveal.bundle_readiness.evaluate_bundle_readiness; this module only
supplies Main-Results-specific required components and the figure/table
data/rendering assembly.

Primary methods for Figure 1, Figure 2, and Table 1: RuleReveal
(rulereveal_direct), unweighted disagreement, and random selection.
k-center, facility location, and maximum-average-regret may ride along in
the raw Stage-A files (they are not excluded), but they never block
Main Results readiness and never appear in the figure/table data these
functions build.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rulereveal import paper_style
from rulereveal.bundle_readiness import RequiredComponent
from rulereveal.exact_selection import (
    TABLE1_AGGREGATED_COLUMNS,
    build_table1_aggregated_rows,
    build_table1_per_instance_records,
)
from rulereveal.rendering import (
    CategoricalPanel,
    LinePanel,
    render_panels,
    render_table_html,
)
from rulereveal.study import (
    DOWNSTREAM_PRIMARY_METHOD,
    PRIMARY_BUDGET,
    PRIMARY_SELECTIVE_PREDICTION_DEPLOYMENT_CONDITION,
    coordinate_id_for,
    primary_grid_coordinates,
)

# Figure 1 panels (a)/(b) plot exactly ONE coordinate per domain -- the
# paper's intended SHIFTED target-deployment weights, at the primary
# action distance measure, graded pair-weighting. Any other coordinate
# (matched_deployment, or distance_type="regret") sharing the same
# (domain, method, budget) key must never be connected into the same
# series -- that was the exact "vertical sawtooth" defect a prior audit
# found (four coordinates' rows silently mixed into one line per domain).
FIGURE1_PANEL_AB_DEPLOYMENT_CONDITION = "shifted_deployment"
FIGURE1_PANEL_AB_DISTANCE_TYPE = "action"

# Figure 2, Table 2, and the threshold-sensitivity report (signature
# novelty, selective prediction, novelty calibration, and external-agent
# abstention) report the MATCHED deployment regime as their primary
# operating condition -- a deliberate design decision (the senior author,
# 2026-07), NOT the same regime as Figure 1. The two figures serve
# different purposes: Figure 1 uses shifted_deployment weights to show
# that deployment-aware reweighting changes which diagnostic menus are
# valuable, while Figure 2/Table 2 use matched_deployment as the primary
# operating condition for test-agent prediction, novelty calibration, and
# external-agent abstention. Any shifted-regime selective-prediction
# analysis is SUPPLEMENTARY only and is valid only when it uses shifted-
# specific calibration AND re-evaluates every external population (deployed
# algorithms + language-model agents) on the shifted selected suite -- the
# current external populations are evaluated on the matched suite only, so
# a shifted Figure 2/Table 2 must not be produced from this matched
# evidence. This constant is the single source of truth for that regime;
# server._domain_upstream_context resolves the selected menus / frozen
# threshold from exactly this coordinate.
FIGURE2_TABLE1_DEPLOYMENT_CONDITION = PRIMARY_SELECTIVE_PREDICTION_DEPLOYMENT_CONDITION
FIGURE2_TABLE1_DISTANCE_TYPE = "action"

PRIMARY_METHODS = (DOWNSTREAM_PRIMARY_METHOD, "unweighted_disagreement", "random")

_SUCCESS_STATUSES = ("complete", "cached")
_THRESHOLD_OK_STATUSES = ("newly_frozen", "already_frozen", "abstain_all")


# =============================================================================
# Readiness
# =============================================================================


def _primary_analysis_components(study_manifest: dict[str, Any] | None) -> list[RequiredComponent]:
    """The four components shared by BOTH the Official and Demo tracks:
    whether the primary RuleReveal grid/calibration/threshold-freeze/test-
    evaluation pipeline itself has completed -- data-source-agnostic (a
    demo-matrix study and an external-matrix study are evaluated by the
    exact same predicate here; only the caller's core-matrix gate differs
    between tracks). Never touches the filesystem -- study_manifest must
    already be loaded (rulereveal.study.load_study_manifest).
    """
    if study_manifest is None:
        reason = "no study has been created for this run/config yet"
        return [
            RequiredComponent("successful primary experiment grid at B>=8", present=False, detail=reason),
            RequiredComponent("calibration computed for every primary coordinate", present=False, detail=reason),
            RequiredComponent("primary threshold explicitly frozen for every primary coordinate", present=False, detail=reason),
            RequiredComponent("test evaluation explicitly run for every primary coordinate", present=False, detail=reason),
        ]

    coordinate_ids = [coordinate_id_for(c) for c in primary_grid_coordinates()]
    manifest_coords = study_manifest.get("coordinates", {})

    def _all(predicate) -> tuple[bool, str]:
        missing = [cid for cid in coordinate_ids if not predicate(manifest_coords.get(cid, {}))]
        if missing:
            return False, f"missing/incomplete for coordinate(s): {sorted(missing)}"
        return True, ""

    budget_ok = study_manifest.get("budget_max", 0) >= PRIMARY_BUDGET
    grid_ok, grid_detail = _all(lambda c: c.get("status") in _SUCCESS_STATUSES)
    if not budget_ok:
        grid_ok, grid_detail = False, f"study budget_max={study_manifest.get('budget_max')} is below the confirmed primary budget {PRIMARY_BUDGET}"
    calibration_ok, calibration_detail = _all(lambda c: c.get("calibration_status") == "available")
    threshold_ok, threshold_detail = _all(lambda c: c.get("threshold_status") in _THRESHOLD_OK_STATUSES)
    test_ok, test_detail = _all(lambda c: c.get("test_status") == "complete")

    return [
        RequiredComponent("successful primary experiment grid at B>=8", present=grid_ok, detail=grid_detail),
        RequiredComponent("calibration computed for every primary coordinate", present=calibration_ok, detail=calibration_detail),
        RequiredComponent("primary threshold explicitly frozen for every primary coordinate", present=threshold_ok, detail=threshold_detail),
        RequiredComponent("test evaluation explicitly run for every primary coordinate", present=test_ok, detail=test_detail),
    ]


def required_main_results_components(
    study_manifest: dict[str, Any] | None,
    *,
    deployed_algorithm_validated: bool,
    deployed_algorithm_detail: str = "",
    cross_regime_computed: bool,
    cross_regime_detail: str = "",
    figure2_table1_complete: bool = False,
    figure2_table1_detail: str = "",
    table1_complete: bool = False,
    table1_detail: str = "",
) -> list[RequiredComponent]:
    """Official-track required components: the shared primary-analysis
    components PLUS the deployed-algorithm out-of-library case study and
    cross-regime analysis -- both of which require genuinely external
    (paper-eligible) populations, so they are never required on the Demo
    track (see required_demo_main_results_components).
    deployed_algorithm_validated / cross_regime_computed are supplied by
    the caller, which owns those (separate) computations.

    figure2_table1_complete is a SEPARATE component from
    deployed_algorithm_validated (structural/schema validity only): it
    requires the deployed-algorithm population to have actually been
    EVALUATED (regret/novelty/abstention recomputed per agent) and Figure
    2 successfully rendered from real per-agent records -- never
    fabricated when the population or the upstream selected-menu/
    threshold freeze this evaluation needs is unavailable. (Named
    figure2_table1 for historical/backward-compatibility reasons -- the
    ACTUAL Table 1 gate is the separate table1_complete parameter below;
    this one covers Figure 2 and its supplementary selective-prediction
    table only.)

    table1_complete requires the actual Table 1 ("exact selection against
    greedy on tiny instances", rulereveal.exact_selection.run_table2_sweep
    + build_table1_aggregated_rows/render_table1) to have been freshly computed and
    rendered -- this is a small, self-contained computation with no
    upstream data dependency, so it is only ever False if the sweep itself
    raised an error.
    """
    return [
        *_primary_analysis_components(study_manifest),
        RequiredComponent("deployed-algorithm population validated", present=deployed_algorithm_validated, detail=deployed_algorithm_detail),
        RequiredComponent("cross-regime (wrong-weight) analysis computed", present=cross_regime_computed, detail=cross_regime_detail),
        RequiredComponent("Table 1 (exact selection vs. greedy) generated", present=table1_complete, detail=table1_detail),
        RequiredComponent("Figure 2 and Table 1 generated", present=figure2_table1_complete, detail=figure2_table1_detail),
    ]


def required_demo_main_results_components(
    study_manifest: dict[str, Any] | None,
    *,
    figures_generated: bool,
    figures_detail: str = "",
    cross_regime_computed: bool = False,
    cross_regime_detail: str = "",
) -> list[RequiredComponent]:
    """Demo-track required components: "required primary RuleReveal grid
    completed; demo thresholds calibrated and frozen; test-agent evaluation
    completed; required tables and figures generated", plus the cross-regime
    (wrong-weight) analysis that supplies Figure 1's wrong-regime panel and
    the correct-/wrong-regime source tables.

    cross_regime_computed is derived by the caller from the CANONICAL saved
    artifact (rulereveal.cross_regime_analysis.load_canonical_cross_regime)
    -- the same file 03_robustness reads, never a second computation and
    never a hard-coded flag. Deliberately still excludes the deployed-
    algorithm component, which is Official-only.
    """
    return [
        *_primary_analysis_components(study_manifest),
        RequiredComponent("cross-regime (wrong-weight) analysis", present=cross_regime_computed, detail=cross_regime_detail),
        RequiredComponent("required tables and figures generated", present=figures_generated, detail=figures_detail),
    ]


# =============================================================================
# Figure 1: diagnostic efficiency (panels a/b: residual ambiguity vs budget;
# panel c: wrong-regime penalty)
# =============================================================================


def build_figure1_ambiguity_rows(
    budget_curve_rows: list[dict[str, Any]], *, methods: tuple[str, ...] = PRIMARY_METHODS,
) -> list[dict[str, Any]]:
    """One unambiguous AGGREGATE row per (domain, method, budget), for
    panels (a)/(b) -- the paper's intended SHIFTED target-deployment
    weights (deployment_condition="shifted_deployment"), primary action
    distance measure (distance_type="action"), graded pair-weighting.

    Rows from any OTHER coordinate sharing the same (domain, method,
    budget) key (matched_deployment, or distance_type="regret") are
    dropped, never connected into the same plotted series -- this is the
    exact fix for the prior "vertical sawtooth" defect, where all 4
    coordinates per domain were silently mixed into one line. Each row is
    always the coordinate's own already-averaged budget_curve.csv row
    (never a raw per-repetition trace), so replicate_or_aggregate_status
    is always "aggregate" here.

    budget_curve_rows must carry "domain", "deployment_condition",
    "distance_type", "method", "budget", "residual_weighted_ambiguity" per
    row (see server._budget_curve_rows_for_study).

    Each row also carries "residual_se_lower"/"residual_se_upper" (mean +/-
    1 standard error on the residual-ambiguity scale) whenever the source
    row has one, which in practice is the "random" baseline only -- it is
    the one method run with repetitions, so it is the only one with a
    spread to report. This is NOT a new computation: budget_curve.csv
    stores mean_minus_1se/mean_plus_1se on weighted pair COVERAGE
    (computed directly from the across-repetition sample, never inferred
    from an undocumented confidence interval by dividing by 1.96), and
    residual ambiguity is exactly the coverage complement (total -
    coverage). The bound order flips because the relation is decreasing:
    the upper coverage bound is the LOWER residual bound. Rows with no SE
    get None, never a zero-width band, which would draw as a confident
    line where there is in fact no spread at all.
    """
    filtered = [
        r for r in budget_curve_rows
        if r.get("method") in methods
        and r.get("deployment_condition") == FIGURE1_PANEL_AB_DEPLOYMENT_CONDITION
        and r.get("distance_type") == FIGURE1_PANEL_AB_DISTANCE_TYPE
    ]
    # Total weighted ambiguity per domain = the residual at budget 0, where
    # nothing has been covered yet. Shared by every method in a domain.
    totals: dict[str, float] = {}
    for r in filtered:
        if r.get("budget") == 0 and r["domain"] not in totals:
            totals[r["domain"]] = r["residual_weighted_ambiguity"]

    def _residual_bounds(row: dict[str, Any]) -> tuple[float | None, float | None]:
        # mean_minus_1se/mean_plus_1se on the coverage scale -- computed
        # directly from repetition-level observations (see
        # rulereveal.j5.random_selection), never derived from the
        # bootstrap CI. Do not infer an SE by dividing ci_lower/ci_upper by
        # 1.96 here even though both are present on the same row.
        lo, hi = row.get("mean_minus_1se"), row.get("mean_plus_1se")
        total = totals.get(row["domain"])
        if lo is None or hi is None or lo == "" or hi == "" or total is None:
            return None, None
        return total - float(hi), total - float(lo)

    by_key: dict[tuple[str, str, float], dict[str, Any]] = {}
    for r in filtered:
        key = (r["domain"], r["method"], r["budget"])
        if key in by_key:
            continue  # a genuine duplicate for this exact identity -- keep only the first, never plot two points at one x
        residual_lo, residual_hi = _residual_bounds(r)
        by_key[key] = {
            "domain": r["domain"], "method": r["method"], "distance_type": r["distance_type"],
            "weighting_mode": r.get("pair_weighting", r.get("mode", "graded")),
            "selection_deployment_regime": r["deployment_condition"],
            "evaluation_deployment_regime": r["deployment_condition"],
            "budget": r["budget"], "replicate_or_aggregate_status": "aggregate",
            "residual_weighted_ambiguity": r["residual_weighted_ambiguity"],
            "residual_se_lower": residual_lo, "residual_se_upper": residual_hi,
            "execution_id": r.get("execution_id"), "study_id": r.get("study_id"), "result_id": r.get("result_id"),
        }
    return sorted(by_key.values(), key=lambda r: (r["domain"], r["method"], r["budget"]))


def build_figure1_penalty_rows(cross_regime_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (domain, budget) from a list of rulereveal.
    cross_regime_analysis.evaluate_cross_regime outputs -- Figure 1 panel
    (c): the wrong-regime numerator (residual ambiguity under SHIFTED
    evaluation after MATCHED-weight selection), denominator (residual
    ambiguity under SHIFTED evaluation after SHIFTED-weight selection),
    the ratio numerator/denominator, and an explicit strict claim
    predicate (ratio > 1) -- never interpolated, scaled, or hardcoded. A
    real ratio <= 1 is retained as-is (never coerced to pass).
    """
    rows = []
    for r in cross_regime_results:
        numerator = r["matched_suite_under_shifted_weights"]["residual_weighted_ambiguity"]
        denominator = r["shifted_suite_under_shifted_weights"]["residual_weighted_ambiguity"]
        ratio = r["wrong_regime_penalty_ratio_shifted_target"]
        rows.append({
            "domain": r["domain"], "distance_type": r["distance_type"], "budget": r["budget"],
            "wrong_regime_numerator": numerator, "wrong_regime_denominator": denominator,
            "wrong_regime_penalty_ratio": ratio,
            "wrong_regime_claim_holds_strictly": (ratio > 1) if ratio not in (None, float("inf")) else (ratio == float("inf")),
            "execution_id": r.get("execution_id"), "study_id": r.get("study_id"), "result_id": r.get("result_id"),
        })
    return sorted(rows, key=lambda r: (r["domain"], r["distance_type"], r["budget"]))


def render_figure_captions_markdown() -> str:
    """Draft LaTeX captions for the bundle's figures, packaged alongside
    them as figures/captions.md.

    The figures themselves carry only a panel label and a short facet
    title, per the convention the paper's reference figures follow --
    descriptive text belongs in the caption, not burned into the image,
    where it cannot be edited, re-wrapped, or translated into the paper's
    own terminology. That text has to live somewhere, so it lives here,
    stating the regime each figure was actually rendered under rather
    than leaving an author to infer it.
    """
    fig1_regime = FIGURE1_PANEL_AB_DEPLOYMENT_CONDITION.replace("_", "-")
    fig1_distance = FIGURE1_PANEL_AB_DISTANCE_TYPE
    fig2_regime = FIGURE2_TABLE1_DEPLOYMENT_CONDITION.replace("_", "-")
    return f"""# Draft figure captions

Text for the paper's `\\caption{{...}}`. The figures carry only panel
labels and short facet titles; everything descriptive is here.

Every statement below is fixed by how the figures are rendered, not by
editorial choice -- if the rendering regime changes, these change with it.

## Figure 1 -- diagnostic efficiency

> **Figure 1.** Diagnostic efficiency of RuleReveal against baselines.
> Panels (a) and (b) show residual weighted ambiguity against menu budget
> $B$ under the {fig1_regime} regime, {fig1_distance} disagreement measure,
> and graded pair weighting, on the subset and scheduling domains
> respectively. Both axes are logarithmic. The shaded band on the random
> baseline is its mean $\\pm$ 1 standard error across repetitions,
> computed from the same repetition-level outcome records exported
> alongside it; it is the only method run with repetitions, so it is the
> only one carrying a band. Panel (c) shows
> the wrong-regime penalty ratio for both domains, with the dashed line
> marking parity (ratio $=1$), above which selecting under the wrong
> deployment weights costs diagnostic power.

Notes for the author, not for the caption:

- $B=0$ is omitted from panels (a) and (b): it has no position on a log
  axis. Its value (residual ambiguity = the domain's total) is in
  `budget_curve.csv`.
- Budget ticks are whole numbers. $B$ counts menus, so fractional ticks
  would name budgets that cannot exist.

## Figure 2 -- novelty and selective prediction

> **Figure 2.** Signature novelty separates in-library from out-of-library
> agents, and supports selective prediction. Panel (a) shows, for each
> (domain, population), the mean novelty score with one standard error
> (the large marker and whisker), under the {fig2_regime} regime at the
> primary budget $B={PRIMARY_BUDGET}$; the small bubbles beneath the
> summary marker show every distinct observed novelty score, with bubble
> AREA proportional to the number of agents at that exact score (the
> number beside each bubble is that count). The two domains are drawn as
> side-by-side columns sharing one set of population labels; the counts in
> each label are subset / scheduling in that order, and an en dash marks a
> population a domain does not have (there are no scheduling language-model
> agents). Each domain's own vertical dashed line marks its own calibrated
> abstention threshold (subset and scheduling are calibrated separately and
> generally differ). A vertical rule separates panel (a) from panel (b).
> Panel (b) shows accepted mean absolute
> error against coverage, with one standard error across accepted agents
> at each threshold, with each (domain, population) as a separate curve;
> populations are never pooled.

Notes for the author, not for the caption:

- Panel (a)'s two domain columns share one category axis, so a population
  one domain lacks keeps its ROW (empty) rather than shifting that
  column's other rows out of alignment with the shared labels. The label's
  en dash says the population is absent; nothing is drawn on the row, so
  it is never mistakable for a measured zero.
- Panel (a)'s categories run along the vertical axis and novelty score
  along the horizontal axis (a forest-plot layout); each domain's
  calibrated threshold is therefore its own vertical line spanning only
  that domain's rows, and the domain divider is horizontal. This is a
  presentation choice only -- the underlying values are unchanged from
  any earlier vertical rendering of this panel.
- Panel (a)'s frequency bubbles are a display-only aggregation (group by
  category and exact score, then count) of the same novelty observations
  the mean/SE summary marker is computed from -- no observation, score,
  category assignment, or threshold is altered by adding them.
- Figure 1 uses the shifted regime and Figure 2 the matched regime. This
  is deliberate; say so in the text if the two figures are discussed
  together.
"""


def render_figure1(ambiguity_rows: list[dict], penalty_rows: list[dict], *, combined: bool = True) -> dict[str, str]:
    """Render Figure 1's three panels (a: subset ambiguity-vs-budget,
    b: scheduling ambiguity-vs-budget, c: wrong-regime penalty across both
    domains) -- both as individual standalone figures (panel keys, for
    per-panel access) AND, when combined=True, as ONE three-panel figure
    under the "figure1_combined" key. Budget is plotted on a positive
    log-scale x-axis (the paper's intended sweep, B=4/8/16 for panel c,
    whatever budgets panels a/b's rows carry -- always >=4, 8, 16 when
    available), ticked at whole budgets only: B is a count of menus, so a
    tick at 5.66 menus would describe a budget that cannot exist.

    Each panel spec is built ONCE and rendered twice -- alone, and as part
    of the combined figure -- so a standalone panel and its counterpart in
    the combined figure can never drift apart.
    """
    panels: dict[str, str] = {}
    specs: list[LinePanel] = []
    ordered_panel_keys: list[str] = []

    for index, domain in enumerate(("subset", "scheduling")):
        series: dict[str, list[tuple[float, float]]] = {}
        bands: dict[str, list[tuple[float, float, float]]] = {}
        for row in ambiguity_rows:
            if row.get("domain") != domain:
                continue
            # B=0 ("nothing selected yet", residual = the domain's total
            # ambiguity) has no position on a log budget axis. The previous
            # renderer mapped it to the same x as B=1, which drew a
            # spurious vertical segment down the left edge of both panels
            # -- visible in every shipped copy of Figure 1. It is dropped
            # from the plotted line here and remains in the packaged
            # source data, where it is exactly recoverable.
            if row["budget"] <= 0:
                continue
            series.setdefault(row["method"], []).append((row["budget"], row["residual_weighted_ambiguity"]))
            # Mean +/- 1 standard error (Work Packet J7), never a bootstrap
            # confidence interval or a 1.96*SE-derived approximation.
            lo, hi = row.get("residual_se_lower"), row.get("residual_se_upper")
            if lo is not None and hi is not None:
                bands.setdefault(row["method"], []).append((row["budget"], lo, hi))
        for name in series:
            series[name] = sorted(series[name])
        for name in bands:
            bands[name] = sorted(bands[name])
        specs.append(LinePanel(
            series=series, bands=bands,
            x_label="Menu budget $B$", y_label="Residual ambiguity",
            facet_title=domain, panel_label=f"({chr(ord('a') + index)})",
            log_x=True, log_y=True, integer_x=True,
            display_labels={m: paper_style.display_label(m) for m in series},
            # Panels (a) and (b) plot the exact same three methods, so one
            # shared legend for the whole figure replaces what used to be
            # the identical legend drawn twice -- once under each panel.
            # legend_mode="shared" also means a STANDALONE render of just
            # this one panel still gets exactly one legend (see
            # render_panels), so the standalone and combined figures never
            # drift apart on this point either.
            legend_mode="shared",
        ))
        ordered_panel_keys.append(f"figure1_{domain}_ambiguity")

    penalty_series: dict[str, list[tuple[float, float]]] = {}
    for row in penalty_rows:
        ratio = row["wrong_regime_penalty_ratio"]
        if ratio == float("inf"):
            continue  # not plottable on a finite axis; still packaged in the source data
        penalty_series.setdefault(row["domain"], []).append((row["budget"], ratio))
    for domain in penalty_series:
        penalty_series[domain] = sorted(penalty_series[domain])
    specs.append(LinePanel(
        series=penalty_series,
        x_label="Menu budget $B$", y_label="Penalty ratio",
        facet_title="wrong-regime penalty", panel_label="(c)",
        log_x=True, integer_x=True,
        display_labels={d: paper_style.display_label(d) for d in penalty_series},
        reference_line_y=1.0, reference_line_label="parity",
    ))
    ordered_panel_keys.append("figure1_wrong_regime_penalty")

    for key, spec in zip(ordered_panel_keys, specs):
        panels[key] = render_panels([spec])

    if combined:
        panels["figure1_combined"] = render_panels(specs, columns=3)
    return panels


# =============================================================================
# Figure 2: selective prediction beyond the reference library
# =============================================================================


def build_figure2_novelty_rows(
    agents_by_origin: dict[str, list[dict[str, Any]]],
    *,
    deployment_condition: str = FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
    distance_type: str = FIGURE2_TABLE1_DISTANCE_TYPE,
) -> list[dict[str, Any]]:
    """agents_by_origin: {"in_library_family": [...], "outside_family": [...],
    "deployed_algorithm": [...], "llm": [...]} -- the last two keys match
    rulereveal.external_population.POPULATION_TYPE_DEPLOYED_ALGORITHM/
    POPULATION_TYPE_LLM exactly, supplied explicitly by the caller (never
    inferred from an agent ID, filename, or family). Each value is a list
    of already-computed per-agent records. Returns one flat row per agent,
    carrying every field required as Figure 2 source data: origin, agent
    ID, domain, family status, selected-menu signature, novelty, nearest-
    reference ID(s), predicted/actual deployment regret, absolute
    prediction error, threshold, accepted/abstained decision, and the
    upstream Main Results study ID -- whichever of these the caller's
    record actually carries (never fabricated when a field is absent from
    the underlying population, e.g. held-out test-split rows have no
    upstream_study_id-independent identity beyond their own agent_id).
    """
    rows = []
    for origin, records in agents_by_origin.items():
        for record in records:
            rows.append({
                "origin": origin,
                "agent_id": record.get("agent_id"),
                "domain": record["domain"],
                # Explicit primary operating regime for Figure 2 / Table 2
                # (matched_deployment, action distance) -- row-level so no
                # downstream consumer can mistake these for shifted rows.
                "deployment_condition": deployment_condition,
                "distance_type": distance_type,
                "represented_family": record.get("represented_family"),
                "selected_menu_signature": record.get("selected_menu_signature"),
                "novelty_score": record["novelty_score"],
                "nearest_reference_agent_id": record.get("nearest_reference_agent_id"),
                "nearest_reference_tie_count": record.get("nearest_reference_tie_count"),
                "nearest_reference_tie_ids": record.get("nearest_reference_tie_ids", []),
                "predicted_regret": record.get("predicted_regret"),
                "actual_regret": record.get("actual_regret"),
                "prediction_error": record.get("prediction_error"),
                "signature_free_baseline_prediction": record.get("signature_free_baseline_prediction"),
                "signature_free_baseline_error": record.get("signature_free_baseline_error"),
                "threshold": record.get("threshold"),
                "decision": record.get("decision"),
                "main_results_study_id": record.get("main_results_study_id"),
            })
    return rows


def build_figure2_risk_coverage_rows(
    risk_coverage_rows: list[dict[str, Any]], domain: str, population: str,
    *, distance_type: str | None = None, deployment_condition: str | None = None,
) -> list[dict[str, Any]]:
    """Pass-through shaping of an already-computed risk-coverage sweep
    (rulereveal.novelty.risk_coverage_curve output) into Figure 2 panel
    (b)'s (coverage, prediction_risk) rows for ONE (domain, population)
    pair. population identifies which population this specific curve was
    computed over (rulereveal.external_population.POPULATION_TYPE_
    DEPLOYED_ALGORITHM / POPULATION_TYPE_LLM) -- the caller must compute
    and pass one risk-coverage sweep PER population (never a sweep run
    over a novelty_by_agent dict merging deployed-algorithm and LLM
    agents together), since these are different populations whose
    selective-risk curves must remain separate, never pooled into one
    series. distance_type/threshold_regime are carried through when the
    caller has them, for downstream provenance -- never fabricated when
    absent.
    """
    return [
        {
            "domain": domain, "population": population, "distance_type": distance_type,
            "deployment_condition": deployment_condition,
            "coverage": row["coverage"] * 100.0, "accepted_mae": row["prediction_risk"],
            # One standard error across ACCEPTED agents at this threshold
            # (Work Packet J8), computed by risk_coverage_curve from the
            # same observation-level accepted-agent prediction errors the
            # mean accepted_mae itself is computed from. None whenever
            # accepted_mae is undefined or fewer than 2 agents are accepted.
            "accepted_mae_se": row.get("prediction_risk_se"),
            "threshold": row.get("threshold"), "accepted_count": row.get("accepted_count"),
        }
        for row in sorted(risk_coverage_rows, key=lambda r: r["threshold"])
    ]


# Figure 2 is a two-column `figure*`, so it is placed at \textwidth (7.0in)
# and the natural canvas width below is what sets both its aspect ratio and
# its on-page type size. The arithmetic, with panel (a)'s collision-safe
# height of 5.05in held fixed (see render_figure2):
#
#   natural W | aspect | on-page at \textwidth | type scale | base/tick/axis
#      7.0in  |  1.39  |   7.00in x 5.05in     |   1.000    | 8.0/7.5/9.0pt
#      7.5in  |  1.49  |   7.00in x 4.71in     |   0.933    | 7.5/7.0/8.4pt
#      8.0in  |  1.59  |   7.00in x 4.42in     |   0.875    | 7.0/6.6/7.9pt
#      9.0in  |  1.78  |   7.00in x 3.93in     |   0.778    | 6.2/5.8/7.0pt
#
# 7.5in is the widest canvas whose on-page type still lands inside this
# module's declared target (base/tick/legend 7-8pt, axis labels 8-9pt, see
# paper_style): it buys a wider aspect and 0.34in less page height than
# 7.0in while keeping every label legible. 8.0in and beyond push tick
# labels under 7pt, which is the one thing the physical-size QA here
# exists to prevent, so the extra width is not taken.
FIGURE2_COMBINED_WIDTH_IN = 7.5

# Panel (a) carries seven category rows, long y-tick labels and a dense
# bubble field across the full novelty range; panel (b) is a three-series
# line chart whose legend sits below the figure. Splitting the row evenly
# therefore crowds (a) while leaving (b) with slack, so (a) takes the
# larger share of the same total width.
FIGURE2_COMBINED_NOVELTY_WIDTH_RATIO = 1.18


def _figure2_combined_width_ratios(novelty_columns: int, total_columns: int) -> tuple[float, ...]:
    """Width ratios for the combined row: each panel-(a) domain column at
    the novelty ratio, every remaining column at 1.0.

    Derived from the actual column counts rather than a fixed tuple, so the
    figure still lays out if a domain has no rows in some run. Each (a)
    column carries long y-tick labels ("Represented family (n=56)") that
    cannot be shared between domains, because the n differs -- so an even
    split crowds both of them while leaving panel (b) slack.
    """
    return tuple(
        FIGURE2_COMBINED_NOVELTY_WIDTH_RATIO if index < novelty_columns else 1.0
        for index in range(total_columns)
    )

_FIGURE2_ORIGIN_ORDER = ["in_library_family", "outside_family", "deployed_algorithm", "llm"]
_FIGURE2_DOMAIN_ORDER = ("subset", "scheduling")


# Short axis text per Figure 2 panel (a) category. The category KEY stays
# the full "<domain>: <origin>" identity; only the drawn label is
# shortened, to just the origin -- the domain name is no longer repeated
# in every category label at all (see _figure2_group_headers), since the
# panel now groups categories under one "Subset"/"Scheduling" header per
# domain instead.
_FIGURE2_ORIGIN_SHORT = {
    "in_library_family": "Represented family",
    "outside_family": "Outside-family",
    "deployed_algorithm": "Deployed",
    "llm": "LLM",
}


def _figure2_shared_row_labels(groups: dict[str, list[float]]) -> dict[str, str]:
    """Panel (a)'s row labels, shared by BOTH domain columns.

    Panel (a) is one logical panel drawn as one column per domain. Only the
    left column draws these labels; the right column inherits them by row
    alignment. That is why the per-domain n cannot live in the label as
    "(n=56)" -- there are two n per row -- so each label carries both, in
    _FIGURE2_DOMAIN_ORDER order, and the caption says which is which. A
    domain with no such population (scheduling has no LLM agents) shows an
    en dash rather than a fabricated zero.

    Keyed by the CATEGORY key of both domains, so whichever column draws
    the labels gets the same text.
    """
    labels: dict[str, str] = {}
    for origin, short in _FIGURE2_ORIGIN_SHORT.items():
        counts = []
        for domain in _FIGURE2_DOMAIN_ORDER:
            values = groups.get(f"{domain}: {origin}")
            counts.append(str(len(values)) if values else "\u2013")
        # Two lines: the name, then the counts. These labels sit on the
        # category axis of a narrow column, and every point of width they
        # take is width the plot loses -- "Represented family (56 / 55)" on
        # one line is nearly as wide as the plot beside it.
        label = f"{short}\n({' / '.join(counts)})"
        for domain in _FIGURE2_DOMAIN_ORDER:
            labels[f"{domain}: {origin}"] = label
    return labels


def _figure2_group_boundaries(categories: list[str]) -> list[int]:
    """Index of the first category belonging to a new domain, so the
    panel can draw a faint divider where subset ends and scheduling
    begins."""
    boundaries = []
    previous = None
    for index, category in enumerate(categories):
        domain = category.split(":")[0]
        if previous is not None and domain != previous:
            boundaries.append(index)
        previous = domain
    return boundaries


def _figure2_group_headers(categories: list[str]) -> dict[int, str]:
    """{starting category index: domain display name}, e.g.
    {0: "Subset", 4: "Scheduling"} -- computed from the ACTUAL present
    category list (never a fixed assumption of exactly 4+3), so a domain
    missing a normally-present origin still gets the right header index."""
    headers: dict[int, str] = {}
    previous = None
    for index, category in enumerate(categories):
        domain = category.split(":")[0]
        if domain != previous:
            headers[index] = paper_style.DOMAIN_DISPLAY_LABELS.get(domain, domain.capitalize())
        previous = domain
    return headers


def _figure2_category_styles(categories: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Per-category (color, marker) for Figure 2 panel (a): the domain's
    own color (shared with Figure 1 panel (c) and Figure 2 panel (b)), and
    a marker keyed by origin so the same origin always draws with the same
    marker shape in both domains -- redundant color+marker encoding rather
    than seven unrelated hues."""
    colors: dict[str, str] = {}
    markers: dict[str, str] = {}
    for category in categories:
        domain, origin = (part.strip() for part in category.split(":", 1))
        colors[category] = paper_style.DOMAIN_COLORS.get(domain, "#333333")
        markers[category] = paper_style.POPULATION_MARKERS.get(origin, "o")
    return colors, markers


def _figure2_marker_shape_legend(categories: list[str]) -> dict[str, str]:
    """{marker character: population display label} for panel (a)'s own
    in-axes legend -- e.g. {"D": "Represented family", "s": "Outside-
    family", "o": "Deployed algorithm", "^": "LLM"}. Every origin now has
    its OWN marker shape (paper_style.POPULATION_MARKERS), so every entry
    here has exactly one unambiguous meaning -- no shape needs omitting.
    Order follows first encounter in `categories` (==
    _figure2_category_order's domain-major, then origin, order), so this
    is deterministic across renders."""
    labels_by_marker: dict[str, str] = {}
    seen_origins: set[str] = set()
    for category in categories:
        _, origin = (part.strip() for part in category.split(":", 1))
        if origin in seen_origins:
            continue
        seen_origins.add(origin)
        marker = paper_style.POPULATION_MARKERS.get(origin, "o")
        labels_by_marker.setdefault(marker, paper_style.POPULATION_DISPLAY_LABELS.get(origin, origin))
    return labels_by_marker


def _figure2_category_order() -> list[str]:
    # subset gets all 4 origins (LLM is subset-only, per the paper's own
    # declared case-study scope); scheduling never gets an "llm" category
    # (no invented scheduling LLM population).
    order = []
    for domain in _FIGURE2_DOMAIN_ORDER:
        for origin in _FIGURE2_ORIGIN_ORDER:
            if domain == "scheduling" and origin == "llm":
                continue
            order.append(f"{domain}: {origin}")
    return order


def render_figure2(novelty_rows: list[dict], risk_coverage_rows: list[dict], *, combined: bool = True) -> dict[str, str]:
    """Render Figure 2 as ONE combined novelty-by-origin panel (a) spanning
    BOTH domains in a single categorical plot (never split into 4 separate
    per-domain figures) and ONE combined selective-risk panel (b) with
    subset and scheduling as two SEPARATE line series on the same chart
    (never pooled into one curve) -- plus, when combined=True, both
    wrapped into a single "figure2_combined" two-panel SVG.
    """
    panels: dict[str, str] = {}
    specs: list[LinePanel | CategoricalPanel] = []
    ordered_panel_keys: list[str] = []

    # Panel (a): novelty by (domain, origin) -- mean +/- 1 SE per category
    # (Work Packet J8: "mean novelty... one standard error across
    # agents"), plus a frequency-bubble layer showing how many agents share
    # each exact (discrete) novelty score, ONE combined horizontal
    # (forest-plot) layout, both domains together, grouped under one
    # "Subset"/"Scheduling" header each rather than repeating the domain
    # name in every category label. Each domain's OWN calibrated threshold
    # is drawn as its own line spanning only that domain's rows -- subset
    # and scheduling have different confirmed primary tolerances, so a
    # single shared reference line would misrepresent one of them.
    groups: dict[str, list[float]] = {}
    threshold_by_domain: dict[str, float] = {}
    for row in novelty_rows:
        category = f"{row['domain']}: {row['origin']}"
        groups.setdefault(category, []).append(row["novelty_score"])
        if row["domain"] not in threshold_by_domain and row.get("threshold") is not None:
            threshold_by_domain[row["domain"]] = row["threshold"]
    present_categories = [c for c in _figure2_category_order() if groups.get(c)]
    category_colors, category_markers = _figure2_category_styles(present_categories)
    marker_shape_legend = _figure2_marker_shape_legend(present_categories)
    reference_line_y_by_group = {
        paper_style.DOMAIN_DISPLAY_LABELS.get(domain, domain.capitalize()): threshold
        for domain, threshold in threshold_by_domain.items()
    }
    # ONE panel (a) column per domain, drawn SIDE BY SIDE rather than one
    # panel stacking both domains' rows. This is a height decision: panel
    # (a) is a horizontal forest layout whose height is set by its row count
    # (rendering._min_panel_height_in), and that height sets the whole
    # figure's. Stacked, panel (a) is 4 + 3 category rows plus two group
    # headers; side by side it is max(4, 3) rows plus one header, so the
    # figure loses roughly half its height at the same width. No DATA
    # changes: each domain keeps its own rows, its own calibrated threshold
    # line, and its own per-category n -- which is exactly why the two
    # columns cannot share one set of y-tick labels.
    # ONE shared row axis across both columns. Every column carries the
    # SAME category rows in the same order (keep_empty_categories), so the
    # rows line up and only the leftmost column draws the labels -- a
    # second column of long names beside the first is what made this look
    # like two unrelated charts. Scheduling has no LLM population, so its
    # LLM row is simply empty; the shared label shows an en dash for it
    # rather than a fabricated zero.
    shared_row_labels = _figure2_shared_row_labels(groups)
    # Origins present in AT LEAST ONE domain. An origin absent from both
    # gets no row at all -- keep_empty_categories exists to align columns
    # with each other, not to draw rows nothing anywhere has.
    shared_origin_suffixes = [
        origin for origin in _FIGURE2_ORIGIN_ORDER
        if any(groups.get(f"{d}: {origin}") for d in _FIGURE2_DOMAIN_ORDER)
    ]
    for domain in _FIGURE2_DOMAIN_ORDER:
        is_first = domain == _FIGURE2_DOMAIN_ORDER[0]
        domain_label = paper_style.DOMAIN_DISPLAY_LABELS.get(domain, domain.capitalize())
        domain_categories = [f"{domain}: {origin}" for origin in shared_origin_suffixes]
        if not any(groups.get(c) for c in domain_categories):
            continue
        specs.append(CategoricalPanel(
            groups={c: groups.get(c, []) for c in domain_categories},
            x_label="Novelty score", y_label="",
            # Only the first column carries "(a)" and the facet title: the
            # columns are ONE logical panel (a), and labelling both would
            # present them as (a) plus an unnamed sibling.
            facet_title="novelty by origin" if is_first else "",
            panel_label="(a)" if is_first else "",
            category_order=domain_categories,
            display_labels=shared_row_labels,
            keep_empty_categories=True,
            hide_category_tick_labels=not is_first,
            # The n is in the shared label (both domains at once), so the
            # per-panel "(n=...)" suffix would contradict it.
            show_counts=False,
            group_boundaries=[],
            group_headers={0: domain_label},
            orient="horizontal",
            show_points=False,
            show_frequency_bubbles=True,
            summary_statistic="mean_se",
            category_colors=category_colors,
            category_markers=category_markers,
            # Only this domain's own threshold. The full map would draw a
            # line for a group this column does not contain, or label the
            # other domain's tolerance on these rows.
            reference_line_y_by_group={
                k: v for k, v in reference_line_y_by_group.items() if k == domain_label
            },
            # Attached once: the shape legend is figure-level and identical
            # for both columns, so passing it twice duplicates every entry.
            marker_shape_legend=marker_shape_legend if is_first else None,
        ))
        ordered_panel_keys.append(f"figure2_novelty_by_origin_{domain}")

    # Panel (b): selective risk -- one SEPARATE line series per (domain,
    # population) on ONE chart, never pooled: subset's deployed-algorithm
    # and LLM populations are different populations and must never be
    # merged into a single curve, any more than subset and scheduling
    # themselves are. Domain colors match panel (c) of Figure 1 and panel
    # (a) above; deployed-algorithm vs. LLM is distinguished by marker and
    # linestyle only, never an unrelated new hue.
    risk_series: dict[str, list[tuple[float, float]]] = {}
    risk_series_colors: dict[str, str] = {}
    risk_series_markers: dict[str, str] = {}
    risk_series_linestyles: dict[str, Any] = {}
    risk_series_bands: dict[str, list[tuple[float, float, float]]] = {}
    for domain in _FIGURE2_DOMAIN_ORDER:
        for population in ("deployed_algorithm", "llm"):
            # accepted_mae is None (undefined risk) whenever coverage=0 --
            # omit those points rather than plotting a misleading line
            # through (0% coverage, 0 error).
            rows = [
                r for r in risk_coverage_rows
                if r["domain"] == domain
                and r.get("population", "deployed_algorithm") == population
                and r["accepted_mae"] is not None
            ]
            pts = sorted((r["coverage"], r["accepted_mae"]) for r in rows)
            if pts:
                key = f"{domain}: {population}"
                risk_series[key] = pts
                risk_series_colors[key] = paper_style.DOMAIN_COLORS[domain]
                risk_series_markers[key] = paper_style.POPULATION_MARKERS[population]
                risk_series_linestyles[key] = paper_style.POPULATION_LINESTYLES[population]
                # One standard error across accepted agents at each
                # threshold (Work Packet J8) -- omitted (never a fabricated
                # zero-width band) wherever fewer than 2 agents are
                # accepted, so accepted_mae_se is None for that point.
                band_rows = sorted(rows, key=lambda r: r["coverage"])
                if any(r.get("accepted_mae_se") is not None for r in band_rows):
                    risk_series_bands[key] = [
                        (r["coverage"], r["accepted_mae"] - (r.get("accepted_mae_se") or 0.0),
                         r["accepted_mae"] + (r.get("accepted_mae_se") or 0.0))
                        for r in band_rows
                    ]
    specs.append(LinePanel(
        series=risk_series,
        x_label="Coverage (%)", y_label="Accepted MAE",
        facet_title="selective risk", panel_label="(b)",
        # A dynamic y-axis (matplotlib's own autoscale over the plotted
        # line points AND the fill_between band drawn from bands= below)
        # already includes every upper SE bar -- no fixed ylim is set here,
        # so the axis limits expand to whatever the highest band edge is.
        bands=risk_series_bands,
        # "<domain>: <population>" names are too long to sit inside a
        # column-width panel without covering the curves, so this legend
        # goes under the axes instead of in-panel. legend_mode="shared"
        # (not legend_loc="below") because it is the ONLY mechanism here
        # that is constrained_layout-aware -- a bbox_to_anchor "below"
        # legend is invisible to the layout engine and could collapse the
        # axes to zero size at some panel widths (caught via a real
        # render: fig.savefig raised "axes sizes collapsed to zero").
        legend_mode="shared",
        display_labels={
            k: f"{paper_style.display_label(d)} / {paper_style.display_label(p)}"
            for k in risk_series
            for d, p in [tuple(part.strip() for part in k.split(":", 1))]
        },
        series_colors=risk_series_colors,
        series_markers=risk_series_markers,
        series_linestyles=risk_series_linestyles,
    ))
    ordered_panel_keys.append("figure2_selective_risk")

    for key, spec in zip(ordered_panel_keys, specs):
        panels[key] = render_panels([spec])

    if combined:
        # Side by side. Panel (a) is a horizontal (forest-plot) layout --
        # adding categories costs height, not width -- so a two-panel row
        # no longer forces panel (a)'s labels to collide the way the old
        # vertical layout did.
        #
        # height_in is left unset (rather than a fixed constant) so
        # render_panels sizes the row from panel (a)'s own
        # _min_panel_height_in -- a hardcoded height here previously
        # squeezed panel (a)'s bubble/count and mean/SE lanes together
        # regardless of how many rows it actually needed. That height is
        # a COLLISION budget, not a preference: panel (a)'s bubble radii
        # and count-label gaps are sized in points, so compressing the
        # row lanes is exactly what makes them touch.
        #
        # Width is therefore the only safe way to widen this figure's
        # aspect, and widening only ever gives labels more room. See
        # FIGURE2_COMBINED_WIDTH_IN for why 7.5in rather than 7.0in, and
        # for the on-page arithmetic that choice rests on.
        # The separator is placed after panel (a)'s LAST column, counted
        # from the spec list rather than hardcoded, so a domain dropping out
        # of the data moves the rule instead of leaving it mid-panel.
        novelty_columns = sum(
            1 for key in ordered_panel_keys if key.startswith("figure2_novelty_by_origin")
        )
        panels["figure2_combined"] = render_panels(
            specs, columns=len(specs),
            width_in=FIGURE2_COMBINED_WIDTH_IN / len(specs),
            width_ratios=list(_figure2_combined_width_ratios(novelty_columns, len(specs))),
            separator_after_column=novelty_columns - 1,
        )
    return panels


# Figure 2's "origin" keys (rulereveal.server._figure2_table1_data's
# agents_by_origin) map many-to-one onto the three POPULATIONS the Source
# of Truth requires separated reporting for: "in_library_family" and
# "outside_family" are both the held-out final-test-split population
# (they differ only in represented-family status WITHIN that population,
# which is exactly the label AUROC/AUPRC classifies), while
# "deployed_algorithm" and "llm" are each already their own population.
_FIGURE2_ORIGIN_TO_POPULATION = {
    "in_library_family": "final_test_agents",
    "outside_family": "final_test_agents",
    "deployed_algorithm": "deployed_algorithms",
    "llm": "llm_agents",
}


def compute_figure2_auroc_auprc_by_population(novelty_rows: list[dict]) -> dict[str, dict[str, Any]]:
    """AUROC/AUPRC using represented-family vs. outside-family as the
    documented behavioral-novelty proxy label (novelty_score as the
    ranking score, label = NOT represented_family), computed SEPARATELY
    for final test agents, deployed algorithms, and LLM agents (Source of
    Truth Section 7's required population-separated reporting) -- never
    pooled into one headline metric the way an earlier version of this
    function did. Reuses rulereveal.classification_metrics.
    compute_family_novelty_classification_report unchanged, one population
    at a time. A population with fewer than MIN_CLASSIFICATION_N agents or
    only one represented-family value present (e.g. deployed algorithms,
    which by construction are always outside_family in the current
    maintained fixture) is honestly reported as unavailable with its exact
    reason -- never fabricated, never silently dropped from the result.
    """
    from rulereveal.classification_metrics import compute_family_novelty_classification_report

    scores_by_population: dict[str, dict[str, float]] = {}
    labels_by_population: dict[str, dict[str, bool]] = {}
    for i, row in enumerate(novelty_rows):
        if row.get("represented_family") is None or row.get("novelty_score") is None:
            continue
        population = _FIGURE2_ORIGIN_TO_POPULATION.get(row.get("origin"), row.get("origin"))
        # Keyed by (domain, origin, agent_id, i) -- agent_ids may repeat
        # across domains/origins, and this function only needs a unique
        # key per observation, never a real agent identity lookup.
        key = f"{row.get('domain')}|{row.get('origin')}|{row.get('agent_id')}|{i}"
        scores_by_population.setdefault(population, {})[key] = row["novelty_score"]
        labels_by_population.setdefault(population, {})[key] = row["represented_family"]

    return {
        population: compute_family_novelty_classification_report(scores_by_population[population], labels_by_population[population], population)
        for population in scores_by_population
    }


def compute_figure2_novelty_prediction_error_association_by_population(novelty_rows: list[dict]) -> dict[str, dict[str, Any]]:
    """Association between signature novelty and absolute prediction error
    (Source of Truth Section 7), computed separately per population (see
    _FIGURE2_ORIGIN_TO_POPULATION) -- never pooled.
    """
    from rulereveal.classification_metrics import compute_novelty_prediction_error_association

    novelty_by_population: dict[str, dict[str, float]] = {}
    error_by_population: dict[str, dict[str, float]] = {}
    for i, row in enumerate(novelty_rows):
        if row.get("novelty_score") is None or row.get("prediction_error") is None:
            continue
        population = _FIGURE2_ORIGIN_TO_POPULATION.get(row.get("origin"), row.get("origin"))
        key = f"{row.get('domain')}|{row.get('origin')}|{row.get('agent_id')}|{i}"
        novelty_by_population.setdefault(population, {})[key] = row["novelty_score"]
        error_by_population.setdefault(population, {})[key] = row["prediction_error"]

    return {
        population: compute_novelty_prediction_error_association(novelty_by_population[population], error_by_population[population], population)
        for population in novelty_by_population
    }


# =============================================================================
# Supplementary table: signature novelty and selective prediction at a
# budget of eight (Figure 2's own source table -- NOT the paper's Table 1;
# see build_table1_aggregated_rows/render_table1 below for the actual Table 1, "exact
# selection against greedy on tiny instances")
# =============================================================================


def build_selective_prediction_table_rows(population_summaries: dict[str, dict[str, dict[str, Any]]]) -> list[list[Any]]:
    """population_summaries: {domain: {population_label: summary_dict}},
    where each summary_dict has at least "count"/"median_novelty"/
    "flagged_percentage"/"accepted_mae"/"flagged_mae" (the same shape
    rulereveal.deployed_algorithm_analysis.summarize_deployed_algorithm_
    population and the equivalent held-out/test-split summary produce).
    Returns rendered-table rows (list-of-lists) at FULL precision, never
    hardcoding any paper-claimed number -- every value here was recomputed
    from saved artifacts by the caller. Display-only rounding for the
    rendered HTML/PNG/PDF forms is applied separately by
    _selective_prediction_positional_rows, never here (this function's
    output also backs data/figure2_source_data.json, which must retain
    full precision).
    """
    rows = []
    for domain in sorted(population_summaries):
        for population in sorted(population_summaries[domain]):
            s = population_summaries[domain][population]
            rows.append([
                domain, population, s.get("count", 0),
                s.get("median_novelty"), s.get("flagged_percentage"),
                s.get("accepted_mae"), s.get("flagged_mae"),
                s.get("signature_free_baseline_mae"), s.get("nearest_signature_mae"), s.get("mae_improvement_over_baseline"),
            ])
    return rows


SELECTIVE_PREDICTION_TABLE_HEADERS: tuple[str, ...] = (
    "Domain", "Population", "n", "Median novelty", "Flagged %", "Accepted MAE", "Flagged MAE",
    "Signature-free baseline MAE", "Nearest-signature MAE", "MAE improvement over baseline",
)
SELECTIVE_PREDICTION_TABLE_TITLE = "Signature novelty and selective prediction (Figure 2 source table; matched deployment, B=8)"

# Display-only rounding for the rendered HTML/PNG/PDF forms of the
# selective-prediction table -- mirrors _TABLE1_DISPLAY_ROUNDING exactly
# (same rationale: a rendered artifact must be readable at normal zoom;
# the underlying machine-readable data/figure2_source_data.json and this
# module's own build_selective_prediction_table_rows both keep full
# precision, since only the three render_selective_prediction_table_*
# functions below apply this). Column indices match
# SELECTIVE_PREDICTION_TABLE_HEADERS positionally: 3=Median novelty,
# 4=Flagged %, 5=Accepted MAE, 6=Flagged MAE, 7=baseline MAE, 8=nearest
# MAE, 9=improvement.
_SELECTIVE_PREDICTION_DISPLAY_ROUNDING = {3: 4, 4: 2, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4}


def _selective_prediction_positional_rows(population_summaries: dict[str, dict[str, dict[str, Any]]]) -> list[list[Any]]:
    rows = build_selective_prediction_table_rows(population_summaries)
    return [
        [round(v, _SELECTIVE_PREDICTION_DISPLAY_ROUNDING[i]) if i in _SELECTIVE_PREDICTION_DISPLAY_ROUNDING and isinstance(v, float) else v for i, v in enumerate(row)]
        for row in rows
    ]


def render_selective_prediction_table(population_summaries: dict[str, dict[str, dict[str, Any]]]) -> str:
    rows = _selective_prediction_positional_rows(population_summaries)
    return render_table_html(list(SELECTIVE_PREDICTION_TABLE_HEADERS), rows, title=SELECTIVE_PREDICTION_TABLE_TITLE)


def render_selective_prediction_table_png_bytes(population_summaries: dict[str, dict[str, dict[str, Any]]]) -> bytes:
    from rulereveal.rendering_raster import render_table_to_png_bytes

    rows = _selective_prediction_positional_rows(population_summaries)
    return render_table_to_png_bytes(list(SELECTIVE_PREDICTION_TABLE_HEADERS), rows, title=SELECTIVE_PREDICTION_TABLE_TITLE)


def render_selective_prediction_table_pdf_svg_bytes(population_summaries: dict[str, dict[str, dict[str, Any]]]) -> tuple[bytes, bytes]:
    """(pdf, svg) companions to render_selective_prediction_table_png_bytes
    -- Work Packet J9's vector-format requirement for this final table."""
    from rulereveal.rendering_raster import render_table_companions

    rows = _selective_prediction_positional_rows(population_summaries)
    _png, pdf, svg = render_table_companions(list(SELECTIVE_PREDICTION_TABLE_HEADERS), rows, title=SELECTIVE_PREDICTION_TABLE_TITLE)
    return pdf, svg


# =============================================================================
# Table 1: exact selection against greedy on tiny instances
# =============================================================================


TABLE1_HEADERS: tuple[str, ...] = (
    "Instance (L agents x M menus)", "Budget B", "Num instances", "Tied-optimum instances",
    "Exact-solver mismatches (exhaustive vs. branch-and-bound)",
    "Mean brute-force runtime (ms)", "Mean branch-and-bound runtime (ms)", "Mean greedy runtime (ms)",
    "Mean greedy/exact objective ratio",
)
TABLE1_TITLE = "Table 1: Exact selection against greedy on tiny instances"


_TABLE1_DISPLAY_ROUNDING = {
    "mean_exhaustive_runtime_ms": 3, "mean_branch_and_bound_runtime_ms": 3, "mean_greedy_runtime_ms": 3,
    "mean_greedy_to_exact_ratio": 4,
}


def _table1_positional_rows(sweep_results: list) -> list[list[Any]]:
    """Rendered-table rows only -- rounds the float columns to a readable
    display precision (never the full unrounded float repr, e.g.
    0.9933333333333333). This is display-only: build_table1_aggregated_
    rows (the machine-readable data/table1_source_data.json source)
    retains full precision unchanged, since only the RENDERED table is
    ever allowed to round."""
    rows = build_table1_aggregated_rows(sweep_results)
    return [
        [
            round(r[c], _TABLE1_DISPLAY_ROUNDING[c]) if c in _TABLE1_DISPLAY_ROUNDING else r[c]
            for c in TABLE1_AGGREGATED_COLUMNS
        ]
        for r in rows
    ]


def render_table1(sweep_results: list) -> str:
    return render_table_html(list(TABLE1_HEADERS), _table1_positional_rows(sweep_results), title=TABLE1_TITLE)


def render_table1_png_bytes(sweep_results: list) -> bytes:
    from rulereveal.rendering_raster import render_table_to_png_bytes

    return render_table_to_png_bytes(list(TABLE1_HEADERS), _table1_positional_rows(sweep_results), title=TABLE1_TITLE)


def render_table1_pdf_svg_bytes(sweep_results: list) -> tuple[bytes, bytes]:
    """(pdf, svg) companions to render_table1_png_bytes -- Work Packet
    J9's vector-format requirement for this final table."""
    from rulereveal.rendering_raster import render_table_companions

    _png, pdf, svg = render_table_companions(list(TABLE1_HEADERS), _table1_positional_rows(sweep_results), title=TABLE1_TITLE)
    return pdf, svg


# =============================================================================
# Demo-track figures: ambiguity-vs-budget (Figure 1 panels a/b), built
# purely from each coordinate's already-saved budget_curve.csv rows --
# reading and re-formatting already-computed numbers, never recomputing a
# selection or a RuleReveal result. The wrong-regime-penalty panel (c),
# Figure 2, and Table 1 are NOT built here: they need the canonical
# cross-regime artifact and/or a track's out-of-library populations, which
# only the server layer (rulereveal.server) has the paths to assemble --
# see download_main_results_demo_bundle. Both Demo and Official tracks get
# their own Figure 2/Table 1, each evaluated against that track's OWN
# published deployed-algorithm (and, for Demo, LLM) population -- never an
# Official-only concept; see required_main_results_components vs
# required_demo_main_results_components.
# =============================================================================


def build_demo_main_results_figures(budget_curve_rows: list[dict[str, Any]]) -> dict[str, str]:
    """budget_curve_rows: every primary coordinate's already-saved
    budget_curve.csv rows, concatenated with a "domain" field added by the
    caller (each row already has "method"/"budget"/
    "residual_weighted_ambiguity" from the saved CSV). Returns
    {"figure1_subset_ambiguity": svg, "figure1_scheduling_ambiguity": svg}
    -- a strict subset of render_figure1's panels, demo-labeled by the
    caller's manifest/README, never the official Figure 1.
    """
    ambiguity_rows = build_figure1_ambiguity_rows(budget_curve_rows)
    panels = render_figure1(ambiguity_rows, [], combined=False)
    return {k: v for k, v in panels.items() if k != "figure1_wrong_regime_penalty"}


# =============================================================================
# Work Packet J1 "done when": a repository-wide, automated check that no
# Figure 2/Table 1 (Table 2 in the paper's own numbering) output is ever
# labeled shifted_deployment -- both must resolve to matched_deployment
# only (FIGURE2_TABLE1_DEPLOYMENT_CONDITION), Figure 1's own shifted
# regime being a DIFFERENT, deliberate design decision that never applies
# here. This was previously verified by hand only, with nothing to catch
# a future regression; see test_main_results_bundle.py's exercise of this
# function for the standing, automated version of that check.
# =============================================================================


def check_no_shifted_labeling_in_figure2_table1(source_data: dict[str, Any]) -> list[str]:
    """Scan a built Bundle 02's figure2_source_data.json-shaped payload
    (primary_deployment_condition + figure2_novelty_rows +
    figure2_risk_coverage_rows -- the exact shape server.py assembles for
    that file) for any row or top-level field naming a deployment
    condition other than FIGURE2_TABLE1_DEPLOYMENT_CONDITION. Returns a
    list of human-readable violation descriptions, empty if clean. A
    missing/None deployment_condition on an individual row is not itself
    a violation (older rows may omit it); an explicit WRONG value always
    is.
    """
    violations: list[str] = []
    primary = source_data.get("primary_deployment_condition")
    if primary is not None and primary != FIGURE2_TABLE1_DEPLOYMENT_CONDITION:
        violations.append(
            f"primary_deployment_condition is {primary!r}, expected {FIGURE2_TABLE1_DEPLOYMENT_CONDITION!r}"
        )
    for row in source_data.get("figure2_novelty_rows", []):
        condition = row.get("deployment_condition")
        if condition is not None and condition != FIGURE2_TABLE1_DEPLOYMENT_CONDITION:
            violations.append(
                f"figure2_novelty_rows: agent_id={row.get('agent_id')!r} has deployment_condition={condition!r}, "
                f"expected {FIGURE2_TABLE1_DEPLOYMENT_CONDITION!r}"
            )
    for row in source_data.get("figure2_risk_coverage_rows", []):
        condition = row.get("deployment_condition")
        if condition is not None and condition != FIGURE2_TABLE1_DEPLOYMENT_CONDITION:
            violations.append(
                f"figure2_risk_coverage_rows: domain={row.get('domain')!r} population={row.get('population')!r} "
                f"has deployment_condition={condition!r}, expected {FIGURE2_TABLE1_DEPLOYMENT_CONDITION!r}"
            )
    return violations
