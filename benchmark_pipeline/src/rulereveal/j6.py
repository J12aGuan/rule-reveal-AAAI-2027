"""J6: the unified experiment runner.

run_experiment(config) resolves and validates everything a benchmark run
needs -- the frozen menu run and its config hash, the the matrix producer matrix run
(exact menu/agent alignment), the requested J2 configuration (deployment
condition, distance type, pair-weight mode/epsilon, priors, deployment
weights), and the requested J3/J5 selection methods -- then runs each
method up to one shared budget_max, saving the full output set atomically
under a result directory keyed by every result-defining input's content
hash (mirroring scripts/run_j2.py's result-identity pattern; see that
module's docstring for the exact current/stale/missing classification
this enables for a future dashboard).

This module never trains, re-evaluates, or re-predicts anything the matrix producer
already computed (his action/regret/held-out-prediction outputs are always
imported as-is) and never implements a second copy of J2/J3/J5's math --
it only orchestrates already-tested library calls
(rulereveal.j2/.j3/.j5/.metrics/.novelty) and writes their results to disk.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rulereveal import classification_metrics, deployment_weights as deployment_weights_module
from rulereveal import j2, j5, novelty
from rulereveal.generators.common import sha256_of_file
from rulereveal.j2_data import (
    evaluation_deployment_regret_array,
    load_reference_agents_csv,
    load_rule_reveal_data,
    validate_rule_reveal_data,
)
from rulereveal.j3 import rulereveal_greedy, rulereveal_lazy
from rulereveal.menu_embeddings import (  # noqa: F401 (re-exported for callers building embeddings)
    compute_scheduling_menu_embeddings,
    compute_subset_menu_embeddings,
)
from rulereveal.metrics import BudgetCurveRow, DEFAULT_BUDGET_MAX, bootstrap_confidence_interval, build_budget_curve
from rulereveal.schemas import (
    CALIBRATION_SENSITIVITY_TOLERANCES,
    CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    DEFAULT_MAXIMUM_CALIBRATION_MAE,
    MIN_ACCEPTED_CALIBRATION_COUNT,
    NOVELTY_SCORES_COLUMNS,
    PREDICTION_RECORD_COLUMNS,
    RISK_COVERAGE_COLUMNS,
    SELECTION_RULE_LARGEST_COVERAGE_SUBJECT_TO_MAE,
    TEST_ABSTENTION_DECISIONS_COLUMNS,
)
from rulereveal.validation import ValidationError

METHOD_NAMES = (
    "rulereveal_direct", "rulereveal_lazy", "random", "max_average_regret",
    "unweighted_disagreement", "kcenter", "facility_location",
)
_EMBEDDING_ID_COLUMNS = {"menu_index", "menu_id"}

# Budget-curve reporting extension (Source of Truth Section 6: "Budget
# curves and wrong-regime comparisons report B = 4, 8, 16"). Applied only
# to the three required main-paper comparisons -- rulereveal_direct/
# rulereveal_lazy count as one "RuleReveal" method for reporting but both
# are extended so their direct-vs-lazy agreement can be checked through
# B=16 too -- never to the robustness/appendix-only baselines (max_average_
# regret/kcenter/facility_location), which stay at the study's configured
# budget_max. Extending these methods' run budget never changes the
# PRIMARY selected menu set S: S is always exactly the first
# rulereveal.study.PRIMARY_BUDGET steps of rulereveal_direct's trace
# (mirrored here, never imported, because study.py imports this module),
# sliced explicitly via _selected_menu_ids_for_method's max_step -- never
# implicitly inferred from len(selected_menu_ids). This is safe because
# greedy selection's first k steps are a pure function of the coverage/
# weights/candidate order alone and never depend on the requested budget
# beyond k, so a budget=16 run's first 8 steps are bit-identical to a
# standalone budget=8 run (verified by test_j6.py's direct/lazy-through-16
# and cross-call-site agreement tests).
BUDGET_CURVE_MAX = 16
PRIMARY_BUDGET = 8  # == rulereveal.study.PRIMARY_BUDGET
_BUDGET_CURVE_EXTENDED_METHODS = frozenset(
    {"rulereveal_direct", "rulereveal_lazy", "unweighted_disagreement", "random"}
)

# Bumped whenever a change to this module (or rulereveal.j5/.novelty/
# .metrics) alters SCIENTIFIC output -- not merely additive metadata/
# labeling -- so a stale result computed by an older version is never
# silently served as current. Included directly in the content-addressed
# hash payload of every layer (Stage A's input_hash, calibration_
# analysis_id, frozen_threshold_id, test_evaluation_id): a version bump
# changes every one of those hashes, so a differently-computed result
# always lands in a brand-new directory -- an old directory is NEVER
# recomputed in place or overwritten, and remains fully readable, labeled
# with whatever version its own config.json/*.json actually records
# (missing entirely on a result computed before this field existed, which
# readers should treat as version "1"). See docstring note in
# run_experiment for the full guarantee this is meant to provide.
#
# v2: corrected the random baseline's primary curve to be the
# across-repetition mean (with its bootstrap CI computed around that same
# mean) instead of an arbitrary single repetition's raw curve; added
# normalized_weighted_coverage; fixed cross-platform peak-memory units;
# populated previously-blank calibration/test metadata columns; renamed
# the threshold-selection algorithm's "frozen" status to "threshold_found"
# (reserving "frozen" for the explicit freeze artifact); snapshotted
# matrix-source provenance at compute time instead of re-reading it live;
# stopped writing the legacy flat heldout_predictions.csv/novelty_scores.csv/
# risk_coverage.csv Stage-A output files.
#
# v3: confirmed the abstention threshold rule (the senior author) -- added the
# minimum-accepted-calibration-count requirement (MIN_ACCEPTED_CALIBRATION_
# COUNT = 10) to select_abstention_threshold_by_max_mae's feasibility filter;
# fixed the confirmed primary MAE tolerance at 0.05 (CONFIRMED_CALIBRATION_
# MAE_TOLERANCE, replacing the old provisional 0.10 default); added
# threshold-sensitivity reporting at tolerances 0.025/0.05/0.10
# (compute_threshold_sensitivity); restricted freeze_threshold's HTTP
# endpoint to only the confirmed primary tolerance, labeling that freeze
# "confirmed" rather than "provisional_pending_approval"; extended the
# risk-coverage curve with accepted/abstained percentages and per-tolerance
# eligibility flags; removed the unconsumed legacy_held_out_agent_ids field
# from Stage-A's config.json export.
#
# Provenance-only correction (no ANALYSIS_IMPLEMENTATION_VERSION bump --
# nothing about Stage-A/calibration/test COMPUTATION changed; only
# freeze_threshold's own recorded payload shape did, and the frozen_
# threshold_id content hash already changes on its own once that payload
# changes, which is the correct, narrowly-scoped signal): the senior author
# confirmed that all three calibration-MAE tolerances (0.025/0.05/0.10) are
# legitimate, reportable outcomes of the confirmed abstention rule, not
# merely 0.05 -- freeze_threshold's rule_status now distinguishes
# "confirmed_primary" (0.05) from "confirmed_sensitivity" (0.025/0.10)
# rather than lumping every non-0.05 tolerance into "provisional_pending_
# approval" (reserved for a tolerance outside this confirmed set entirely).
# Also recorded minimum_accepted_count (the confirmed rule's other explicit
# parameter, MIN_ACCEPTED_CALIBRATION_COUNT = 10) directly on newly-written
# abstention_threshold.json artifacts. Existing frozen artifacts are never
# rewritten; readers must treat minimum_accepted_count as optional and fall
# back to schemas.MIN_ACCEPTED_CALIBRATION_COUNT when absent.
# v4: extended the three required budget-curve comparisons (rulereveal_
# direct, rulereveal_lazy, unweighted_disagreement, random) through
# BUDGET_CURVE_MAX -- budget_curve.csv/selected_menus.csv/selection_trace.csv
# now carry every plotted point through B=16, never silently stopping at 8;
# the PRIMARY selected menu set S is unaffected (still exactly the first
# PRIMARY_BUDGET steps, now explicitly sliced via _selected_menu_ids_for_
# method's max_step, rather than implicitly equal to len(order)); fixed
# reference_agents.csv's current_prior parsing to use round_trip float
# precision (the prior default C-engine parser could recover a value 1 ULP
# away from the written double, occasionally flipping an exact greedy-
# selection tie); risk_coverage_curve's prediction_risk is now None (not
# 0.0) whenever accepted_count is 0, an undefined-risk fix that changes
# calibration/test/deployed-algorithm/LLM risk-coverage sweep output.
#
# v5: a CORRECTION, not a new change. random_repetitions.csv was expanded
# from one row per random repetition (repetition, seed, selected_menu_ids)
# to one row per (repetition, budget), carrying that repetition's own
# weighted_pair_coverage / normalized_weighted_coverage /
# residual_weighted_ambiguity at every budget -- the repetition-level
# outcomes the packet requires, rather than only the across-repetition
# mean. That landed in "Complete remaining Work Packet J1-J10 repository
# requirements", AFTER v4 was set, and never took a version of its own.
#
# The consequence is exactly what this constant exists to prevent: results
# computed before it and results computed after it share an identity hash
# while having different Stage-A content, so a forced recompute of an older
# result fails study.py's recompute-and-verify check ("recompute produced
# different Stage-A output for the identical content-addressed identity")
# and the whole coordinate is reported failed. Every pre-existing result
# stays readable and is never rewritten -- it simply keeps recording the
# version it was actually computed at, which is the guarantee the version
# field is for. New computations land at v5, where the recorded version
# and the content finally agree.
ANALYSIS_IMPLEMENTATION_VERSION = "5"


def analysis_implementation_version_of(payload: dict) -> str:
    """The scientific implementation version a saved config/analysis/
    threshold/test payload was computed under -- "1" for any payload
    saved before this field existed (never a crash, never silently
    treated as current)."""
    return str(payload.get("analysis_implementation_version") or "1")


# Same tolerance rulereveal.j2_data.validate_reference_agents uses for
# reference_agents.csv's own current_prior column, applied identically to
# a dashboard-supplied override so the two paths can never silently
# disagree about what "sums to 1" means.
PRIOR_SUM_TOLERANCE = 1e-6


class ExperimentCancelled(Exception):
    """Raised when cancel_check() reports a cancellation between methods
    (a "safe stage" boundary -- run_experiment never cancels mid-method,
    only between one method finishing and the next starting). Nothing is
    written to disk before this can be raised (all method results are
    computed in memory first; the atomic-publish tmp_dir is only created
    afterward), so a cancellation never leaves a partial result.
    """


def _sha256_of_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source_snapshot() -> str | None:
    """Anonymous checksum of the producing source tree. Deliberately not a
    git commit id (publicly resolvable); see rulereveal.source_snapshot."""
    from .source_snapshot import source_snapshot

    return source_snapshot()


def _peak_memory_bytes() -> int | None:
    try:
        import platform
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss's unit is platform-defined, never magnitude-dependent:
        # Darwin (macOS) reports bytes directly; every other POSIX platform
        # (Linux, etc.) reports KiB. A magnitude heuristic ("large values
        # must already be bytes") is wrong by construction -- a real macOS
        # byte count and a real Linux KiB count occupy the exact same
        # numeric range for any ordinary process (a few hundred MB to a few
        # GB), so only checking the actual platform is correct.
        if platform.system() == "Darwin":
            return int(peak)
        return int(peak) * 1024
    except ImportError:
        return None  # resource is POSIX-only; Windows callers get None, not a crash


def validate_experiment_config(config: dict) -> None:
    required = ["menu_run_dir", "matrix_run_dir", "output_dir", "domain", "deployment_condition", "distance_type", "mode", "methods", "seed"]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValidationError(f"J6 config missing required keys: {missing}")
    if config["domain"] not in ("subset", "scheduling"):
        raise ValidationError(f"J6 config domain must be 'subset' or 'scheduling', got {config['domain']!r}")
    if config["deployment_condition"] not in ("matched_deployment", "shifted_deployment"):
        raise ValidationError(f"J6 config deployment_condition invalid: {config['deployment_condition']!r}")
    if config["distance_type"] not in ("action", "regret"):
        raise ValidationError(f"J6 config distance_type invalid: {config['distance_type']!r}")
    if config["mode"] not in ("graded", "threshold"):
        raise ValidationError(f"J6 config mode invalid: {config['mode']!r}")
    if config["mode"] == "threshold" and config.get("epsilon") is None:
        raise ValidationError("J6 config: epsilon is required when mode is 'threshold'")
    if config["mode"] == "graded" and config.get("epsilon") is not None:
        raise ValidationError("J6 config: epsilon must not be given when mode is 'graded'")
    if not config["methods"]:
        raise ValidationError("J6 config: methods must be a nonempty list")
    for m in config["methods"]:
        if m["name"] not in METHOD_NAMES:
            raise ValidationError(f"J6 config: unknown method {m['name']!r}, expected one of {METHOD_NAMES}")

    reference_priors = config.get("reference_priors")
    if reference_priors is not None:
        if not isinstance(reference_priors, dict) or not reference_priors:
            raise ValidationError("J6 config: reference_priors must be a nonempty mapping of agent_id -> prior")
        values = []
        for agent_id, value in reference_priors.items():
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValidationError(f"J6 config: reference_priors[{agent_id!r}] must be numeric, got {value!r}") from None
            if not np.isfinite(value):
                raise ValidationError(f"J6 config: reference_priors[{agent_id!r}] must be finite, got {value!r}")
            if value < 0:
                raise ValidationError(f"J6 config: reference_priors[{agent_id!r}] must be nonnegative, got {value!r}")
            values.append(value)
        total = sum(values)
        if abs(total - 1.0) > PRIOR_SUM_TOLERANCE:
            raise ValidationError(f"J6 config: reference_priors values sum to {total}, expected 1.0 within tolerance {PRIOR_SUM_TOLERANCE}")


def resolve_agent_priors(reference_agents_df: pd.DataFrame, reference_priors_override: dict[str, float] | None) -> np.ndarray:
    """Return the agent-index-ordered prior vector actually used for this run.

    Without an override, this is simply reference_agents.csv's own
    current_prior column (unchanged behavior). With an override (e.g. from
    the dashboard's reference-agent prior editor), it must specify exactly
    the same set of agent_ids as reference_agents.csv -- no more, no fewer
    -- so an override can never silently apply to the wrong agent or drop
    one; validate_experiment_config already checked it is nonnegative,
    finite, and sums to 1.
    """
    if reference_priors_override is None:
        return reference_agents_df["current_prior"].to_numpy(dtype=float)
    agent_ids = reference_agents_df["agent_id"].tolist()
    override_ids = set(reference_priors_override.keys())
    if override_ids != set(agent_ids):
        missing = sorted(set(agent_ids) - override_ids)
        extra = sorted(override_ids - set(agent_ids))
        raise ValidationError(
            f"reference_priors must specify exactly the agents in reference_agents.csv (missing: {missing}, extra: {extra})"
        )
    return np.array([float(reference_priors_override[a]) for a in agent_ids], dtype=float)


def _agent_prior_checksum(reference_agents_df: pd.DataFrame, agent_priors: np.ndarray) -> str:
    """Checksum of the priors actually in effect (default or overridden),
    keyed by agent_id so it changes whenever the effective priors change --
    this is what makes an edited prior produce a new (or correctly reused)
    cached result, never an incompatible cache hit against a different
    prior's result.
    """
    payload = json.dumps(dict(zip(reference_agents_df["agent_id"].tolist(), agent_priors.tolist())), sort_keys=True)
    return _sha256_of_text(payload)


def _candidate_embeddings_matrix(embeddings_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Strip ID columns and return (feature_matrix, menu_ids) in menu_index order."""
    ordered = embeddings_df.sort_values("menu_index", kind="mergesort").reset_index(drop=True)
    menu_ids = ordered["menu_id"].tolist()
    feature_cols = [c for c in ordered.columns if c not in _EMBEDDING_ID_COLUMNS]
    return ordered[feature_cols].to_numpy(dtype=float), menu_ids


def _run_one_method(
    method_config: dict, coverage: list[int], pair_weight_vector: list[float], candidate_menu_ids: list[str],
    candidate_actions: np.ndarray, candidate_regret: np.ndarray, agent_priors: np.ndarray,
    embeddings_matrix: np.ndarray, budget_max: int, root_seed: int,
) -> dict[str, Any]:
    """Run one requested J3/J5 method to budget_max, returning a dict with
    its selection order, per-step scores (method-specific), a full budget
    curve, and any extra per-method artifacts (e.g. random's repetitions).

    "curve" and "summary_curve" differ ONLY for the random method:
    "curve" is built from one concrete, explicitly-labeled-as-representative
    repetition's own selection order (used for that method's row in
    selected_menus.csv/selection_trace.csv, so there is something concrete
    to show a step-by-step trace for). "summary_curve" is the scientifically
    primary output -- for random, the across-repetition MEAN curve (with its
    bootstrap CI computed around that same mean, see rulereveal.j5.
    random_selection) -- used for budget_curve.csv's per-method row and
    method_summary.csv's final coverage. For every other (deterministic)
    method, summary_curve IS curve (the same single, real selection), so
    this distinction is a no-op for them.
    """
    name = method_config["name"]
    started = time.monotonic()
    extra: dict[str, Any] = {}
    pairs = j2.build_pair_index(candidate_actions.shape[0])

    if name in ("rulereveal_direct", "rulereveal_lazy"):
        fn = rulereveal_greedy if name == "rulereveal_direct" else rulereveal_lazy
        result = fn(coverage, pair_weight_vector, budget=budget_max, pairs=pairs, menu_ids=candidate_menu_ids)
        order = result.selected_menu_indices
        extra["stopping_reason"] = result.stopping_reason
        extra["trace"] = [asdict(step) for step in result.trace]
    elif name == "random":
        result = j5.random_selection(
            len(candidate_menu_ids), candidate_menu_ids, budget=budget_max, root_seed=root_seed,
            coverage=coverage, weights=pair_weight_vector,
            num_repetitions=method_config.get("num_repetitions", 100),
            bootstrap_seed=method_config.get("bootstrap_seed", 0),
            bootstrap_resamples=method_config.get("bootstrap_resamples", 1000),
            confidence=method_config.get("confidence", 0.95),
            # Without this, random_selection's own budget_curve_mean_ci
            # would plateau only to min(budget_max, num_candidate_menus)
            # (the per-repetition DRAW size, correctly clamped since you
            # cannot sample more items than exist without replacement),
            # never to the full requested budget_max -- unlike every other
            # method's curve, which already plateaus via build_budget_
            # curve regardless of candidate count. Passing budget_max
            # explicitly here decouples the draw-size clamp from the
            # reporting range, so random's packaged curve rows are never
            # silently shorter than the other two required methods' rows.
            budget_max=budget_max,
        )
        rep_index = result.representative_repetition_index
        order = result.repetitions[rep_index].selected_menu_indices if result.repetitions else []
        extra["representative_repetition_index"] = rep_index
        extra["repetitions"] = [
            {"repetition": i, "seed": seed, "selected_menu_ids": rep.selected_menu_ids}
            for i, (rep, seed) in enumerate(zip(result.repetitions, result.repetition_seeds))
        ]
        extra["budget_curve_mean_ci"] = result.budget_curve_mean_ci
        extra["per_repetition_curves"] = result.per_repetition_curves
    elif name == "max_average_regret":
        selection = j5.max_average_regret(
            candidate_regret, agent_priors, candidate_menu_ids, budget=budget_max, weighted=method_config.get("weighted", True),
        )
        order = selection.selected_menu_indices
        extra["scores"] = selection.scores
    elif name == "unweighted_disagreement":
        selection = j5.unweighted_disagreement(candidate_actions, candidate_menu_ids, budget=budget_max)
        order = selection.selected_menu_indices
        extra["scores"] = selection.scores
        extra["stopping_reason"] = selection.config.get("stopping_reason")
    elif name == "kcenter":
        selection = j5.kcenter_menu_diversity(embeddings_matrix, candidate_menu_ids, budget=budget_max)
        order = selection.selected_menu_indices
        extra["scores"] = selection.scores
    elif name == "facility_location":
        selection = j5.facility_location_coreset(
            embeddings_matrix, candidate_menu_ids, budget=budget_max, sigma=method_config.get("sigma"),
        )
        order = selection.selected_menu_indices
        extra["scores"] = selection.scores
        extra["sigma"] = selection.config.get("sigma")
    else:  # pragma: no cover -- guarded by validate_experiment_config
        raise ValidationError(f"unknown method {name!r}")

    curve = build_budget_curve(order, coverage, pair_weight_vector, budget_max=budget_max, menu_ids=candidate_menu_ids)
    summary_curve = curve
    if name == "random" and extra.get("budget_curve_mean_ci"):
        summary_curve = _mean_budget_curve_rows(extra["budget_curve_mean_ci"])
    runtime_seconds = time.monotonic() - started
    return {
        "name": name, "order": order, "selected_menu_ids": [candidate_menu_ids[i] for i in order],
        "curve": curve, "summary_curve": summary_curve, "runtime_seconds": runtime_seconds, "extra": extra,
        # This method's OWN actual run budget (may exceed the study's
        # configured budget_max for the extended comparison methods -- see
        # _BUDGET_CURVE_EXTENDED_METHODS) -- callers must use this, never
        # the outer config budget_max, when classifying stopping_reason or
        # recording "requested budget" for THIS method's rows.
        "requested_budget_max": budget_max,
    }


def _mean_budget_curve_rows(budget_curve_mean_ci: list[dict]) -> list[BudgetCurveRow]:
    """Convert random_selection's per-budget across-repetition aggregate
    (see rulereveal.j5.random_selection) into the same BudgetCurveRow shape
    every other method's curve uses, so budget_curve.csv/method_summary.csv
    can treat every method uniformly downstream.

    menu_index/menu_id are always None here -- a mean over many repetitions
    has no single "menu selected at this step" the way one concrete
    selection order does (see the representative repetition, exposed
    separately via _run_one_method's "curve", for that).
    """
    return [
        BudgetCurveRow(
            budget=row["budget"], menu_index=None, menu_id=None,
            weighted_pair_coverage=row["mean"],
            normalized_weighted_coverage=row["mean_normalized_weighted_coverage"],
            unweighted_positive_pair_coverage=row["mean_unweighted_positive_pair_coverage"],
            residual_weighted_ambiguity=row["mean_residual_weighted_ambiguity"],
            provisional_weighted_redundancy=row["mean_provisional_weighted_redundancy"],
            average_pairwise_jaccard=row["mean_average_pairwise_jaccard"],
        )
        for row in budget_curve_mean_ci
    ]


_NATIVE_STOPPING_REASON_METHODS = ("rulereveal_direct", "rulereveal_lazy", "unweighted_disagreement")


def _classify_stopping_reason(
    method_name: str, native_reason: str | None, num_selected: int, requested_budget_max: int, num_candidate_menus: int,
) -> str:
    """Every method's reason for stopping where it did, for dashboard/CSV display.

    rulereveal_direct/rulereveal_lazy/unweighted_disagreement compute their own
    stopping_reason natively (j3.rulereveal_greedy's "budget_exhausted" or
    "zero_marginal_gain" -- see that module's docstring); this only relabels
    "budget_exhausted" to the more descriptive "budget_reached" used
    everywhere else in this file, never overriding an early "zero_marginal_gain".

    The remaining baselines (random, max_average_regret, kcenter,
    facility_location) have no early-stopping concept in their own math --
    they always fill min(budget, num_candidate_menus) -- so their reason is
    derived purely from already-known counts (never a new computation):
    "budget_reached" if they selected exactly the requested budget, or
    "no_more_candidates" if they ran out of candidate menus first.
    """
    if method_name in _NATIVE_STOPPING_REASON_METHODS:
        if native_reason == "budget_exhausted":
            return "budget_reached"
        return native_reason or "unknown"
    if num_selected >= requested_budget_max:
        return "budget_reached"
    if num_selected >= num_candidate_menus:
        return "no_more_candidates"
    return "unknown"


# --- Result-format currency: cache hits must never silently serve a result
# computed by an older version of this module that predates a
# now-required field (e.g. method_summary.csv's stopping_reason/
# requested_budget_max/final_step, or selection_trace.csv itself). Because
# compute_expected_result_dir's input_hash is derived only from
# *scientific* inputs (menus, matrices, priors, weights, methods, budget,
# seed) -- deliberately never from this module's own code/schema version
# -- an old result and a fresh one at the identical config hash to the
# identical directory path. Every reader of an existing result directory
# must therefore call ensure_current_format_result first. ---------------

REQUIRED_METHOD_SUMMARY_COLUMNS = frozenset({
    "method", "num_selected", "runtime_seconds", "final_weighted_pair_coverage",
    "requested_budget_max", "final_step", "stopping_reason",
})


def is_current_format_result(result_dir: Path) -> bool:
    """True only if result_dir already has every current-format artifact
    and field, with real (non-missing) values -- never just "the file
    exists". A result that is current-format needs no migration and no
    recomputation; anything else must be migrated or recomputed, never
    served as-is.
    """
    summary_path = result_dir / "method_summary.csv"
    trace_path = result_dir / "selection_trace.csv"
    if not summary_path.is_file() or not trace_path.is_file():
        return False
    try:
        summary_df = pd.read_csv(summary_path)
    except (pd.errors.EmptyDataError, OSError):
        return False
    if summary_df.empty or not REQUIRED_METHOD_SUMMARY_COLUMNS.issubset(summary_df.columns):
        return False
    if summary_df["stopping_reason"].isna().any() or (summary_df["stopping_reason"].astype(str).str.strip() == "").any():
        return False
    if summary_df["requested_budget_max"].isna().any() or summary_df["final_step"].isna().any():
        return False
    return True


def _infer_stopping_reason_from_counts(
    method_name: str, num_selected: int, requested_budget_max: int, num_candidate_menus: int,
) -> str:
    """Reconstruct a method's stopping_reason for a result saved before
    method_summary.csv recorded it directly -- purely from already-saved
    counts, never a guess.

    For rulereveal_direct/rulereveal_lazy/unweighted_disagreement
    (rulereveal.j3.rulereveal_greedy and its thin j5 wrapper): that loop's
    structure guarantees every accepted menu has strictly positive
    marginal gain (see rulereveal.j3's "if gain > best_gain" comparison),
    so it can only ever stop before completing every requested step
    because the best remaining gain was <= 0 -- there is no third code
    path. That makes num_selected < requested_budget_max logically
    equivalent to "zero_marginal_gain", and num_selected ==
    requested_budget_max logically equivalent to the loop completing
    ("budget_reached"), with certainty -- not an inference from
    incomplete information, a restatement of the algorithm's own control
    flow using values that were always saved.

    The remaining baselines never had an early-stopping concept at all,
    so the same purely count-based rule _classify_stopping_reason already
    uses for them applies unchanged.
    """
    if method_name in _NATIVE_STOPPING_REASON_METHODS:
        return "budget_reached" if num_selected >= requested_budget_max else "zero_marginal_gain"
    if num_selected >= requested_budget_max:
        return "budget_reached"
    if num_selected >= num_candidate_menus:
        return "no_more_candidates"
    return "unknown"


def migrate_result_to_current_format(result_dir: Path) -> bool:
    """Attempt to upgrade an older result directory to the current schema
    in place, using only its own already-saved authoritative files
    (config.json, budget_curve.csv, the existing method_summary.csv) --
    never re-running J2/J3/J5's math and never inventing a value.

    Returns True only if every required value could be recovered exactly
    and the upgrade was published atomically (per file: written to a
    temp name in the same directory, then renamed over the final name, so
    a crash mid-write can never leave a corrupt or half-replaced file).
    Returns False -- without modifying anything -- the moment any required
    source value is missing or insufficient; the caller must then treat
    the result as stale and recompute it rather than serve it.
    """
    summary_path = result_dir / "method_summary.csv"
    trace_path = result_dir / "selection_trace.csv"
    curve_path = result_dir / "budget_curve.csv"
    config_path = result_dir / "config.json"
    if not (summary_path.is_file() and curve_path.is_file() and config_path.is_file()):
        return False

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        requested_budget_max = config.get("budget_max")
        num_candidate_menus = config.get("num_candidate_menus")
        if requested_budget_max is None or num_candidate_menus is None:
            return False
        requested_budget_max = int(requested_budget_max)
        num_candidate_menus = int(num_candidate_menus)

        summary_df = pd.read_csv(summary_path)
        required_old_columns = {"method", "num_selected", "runtime_seconds", "final_weighted_pair_coverage"}
        if summary_df.empty or not required_old_columns.issubset(summary_df.columns):
            return False

        curve_df = pd.read_csv(curve_path)
        if curve_df.empty or "method" not in curve_df.columns:
            return False

        stopping_reason_by_method: dict[str, str] = {}
        final_normalized_by_method: dict[str, float] = {}
        trace_rows: list[dict] = []
        for _, row in summary_df.iterrows():
            method = row["method"]
            num_selected = int(row["num_selected"])
            reason = _infer_stopping_reason_from_counts(method, num_selected, requested_budget_max, num_candidate_menus)
            stopping_reason_by_method[method] = reason
            # random is the only method whose curve rows here are one
            # concrete, explicitly-labeled-as-representative repetition
            # (never the mean) -- see rulereveal.j6._run_one_method's
            # "curve" vs. "summary_curve" distinction; every other method
            # is simply "actual" (its one real, deterministic selection).
            selection_kind = "representative_repetition" if method == "random" else "actual"

            method_curve = curve_df[curve_df["method"] == method].set_index("budget")
            if 0 not in method_curve.index:
                return False  # curve doesn't cover budget 0 -- never guess a total-weight ceiling
            # total_positive_weight derived purely from already-existing old
            # columns (never a new one this old file might lack): at
            # budget 0, weighted_pair_coverage is always exactly 0, so
            # residual_weighted_ambiguity there is exactly the ceiling.
            total_positive_weight_value = (
                float(method_curve.loc[0, "residual_weighted_ambiguity"]) + float(method_curve.loc[0, "weighted_pair_coverage"])
            )
            final_normalized_by_method[method] = (
                float(row["final_weighted_pair_coverage"]) / total_positive_weight_value if total_positive_weight_value else 0.0
            )

            for step in range(1, num_selected + 1):
                if step not in method_curve.index or (step - 1) not in method_curve.index:
                    return False  # curve doesn't cover a step we need -- never guess it
                curve_row = method_curve.loc[step]
                prev_row = method_curve.loc[step - 1]
                is_final_step = step == num_selected
                trace_rows.append({
                    "method": method, "step": step,
                    # int(...): budget_curve.csv mixes real steps with
                    # plateau rows (menu_index=None) across every method,
                    # which forces pandas to read the whole shared column
                    # as float64 -- cast back to a plain int here (this
                    # specific row is always a real, non-plateau step) so
                    # the migrated trace matches a freshly-computed one's
                    # dtype exactly, not just its value.
                    "menu_id": curve_row["menu_id"], "menu_index": int(curve_row["menu_index"]),
                    "marginal_gain": float(curve_row["weighted_pair_coverage"]) - float(prev_row["weighted_pair_coverage"]),
                    "cumulative_weighted_coverage": curve_row["weighted_pair_coverage"],
                    "cumulative_normalized_weighted_coverage": (
                        float(curve_row["weighted_pair_coverage"]) / total_positive_weight_value if total_positive_weight_value else 0.0
                    ),
                    "cumulative_unweighted_coverage": int(curve_row["unweighted_positive_pair_coverage"]),
                    "remaining_uncovered_weight": curve_row["residual_weighted_ambiguity"],
                    "is_final_step": is_final_step,
                    "stopping_reason": reason if is_final_step else "",
                    "selection_kind": selection_kind,
                })

        summary_df = summary_df.copy()
        summary_df["requested_budget_max"] = requested_budget_max
        summary_df["final_step"] = summary_df["num_selected"]
        summary_df["stopping_reason"] = summary_df["method"].map(stopping_reason_by_method)
        summary_df["final_normalized_weighted_coverage"] = summary_df["method"].map(final_normalized_by_method)

        trace_columns = [
            "method", "step", "menu_id", "menu_index", "marginal_gain", "cumulative_weighted_coverage",
            "cumulative_normalized_weighted_coverage", "cumulative_unweighted_coverage", "remaining_uncovered_weight",
            "is_final_step", "stopping_reason", "selection_kind",
        ]
        trace_df = pd.DataFrame(trace_rows, columns=trace_columns)
    except (KeyError, ValueError, TypeError, pd.errors.EmptyDataError, OSError, json.JSONDecodeError):
        return False

    tmp_summary = result_dir / ".tmp-method_summary.csv"
    tmp_trace = result_dir / ".tmp-selection_trace.csv"
    try:
        summary_df.to_csv(tmp_summary, index=False)
        trace_df.to_csv(tmp_trace, index=False)
        tmp_summary.replace(summary_path)
        tmp_trace.replace(trace_path)
    except OSError:
        return False
    finally:
        for tmp in (tmp_summary, tmp_trace):
            if tmp.exists():
                tmp.unlink()
    return True


def ensure_current_format_result(result_dir: Path) -> bool:
    """Idempotent: migrates result_dir to the current schema in place if it
    isn't already current-format and migration is possible.

    Returns True if result_dir is (now) current-format and safe to serve
    as a cache hit / read; False if it is stale and could not be safely
    migrated -- callers must treat False as "not reusable" (recompute),
    never as "cached".
    """
    if is_current_format_result(result_dir):
        return True
    if not result_dir.is_dir():
        return False
    return migrate_result_to_current_format(result_dir) and is_current_format_result(result_dir)


def _input_content_hash(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return _sha256_of_text(canonical)[:12]


def _result_dir(output_dir: Path, run_id: str, config: dict, input_hash: str) -> Path:
    parts = [output_dir, run_id, config["domain"], config["deployment_condition"], config["distance_type"], config["mode"]]
    result_dir = Path(*[str(p) for p in parts])
    if config["mode"] == "threshold":
        result_dir = result_dir / f"eps_{config['epsilon']:.4f}"
    return result_dir / f"inputs_{input_hash}"


def compute_expected_result_dir(config: dict) -> Path:
    """Compute the exact result directory run_experiment(config) would
    resolve to, without running J2's distance/pair-weight math or any
    J3/J5 method -- only reads the small set of files needed for result
    identity (the menu run's manifest, reference_agents.csv, resolved
    deployment weights, and the four matrix-file checksums).

    Used by the local server to answer "does this result already exist?"
    (a cache hit) cheaply, before deciding whether to launch a background
    job at all -- see docs/J2_DATA_CONTRACT.md-style result-identity
    reasoning in scripts/run_j2.py's module docstring for why the result
    path itself (not just a config field) is the cache key.
    """
    validate_experiment_config(config)
    menu_run_dir = Path(config["menu_run_dir"])
    matrix_run_dir = Path(config["matrix_run_dir"])
    output_dir = Path(config["output_dir"])
    domain = config["domain"]
    deployment_condition = config["deployment_condition"]
    budget_max = int(config.get("budget_max", DEFAULT_BUDGET_MAX))
    root_seed = int(config["seed"])
    epsilon = config.get("epsilon") if config["mode"] == "threshold" else None

    manifest = json.loads((menu_run_dir / "manifest.json").read_text(encoding="utf-8"))
    run_id = manifest["run_id"]

    reference_agents_df = (
        load_reference_agents_csv(matrix_run_dir / "reference_agents.csv")
        .sort_values("agent_index", kind="mergesort")
        .reset_index(drop=True)
    )
    agent_priors = resolve_agent_priors(reference_agents_df, config.get("reference_priors"))
    menus_df = pd.read_csv(menu_run_dir / deployment_condition / domain / "menus.csv")
    deployment_menu_ids = menus_df.sort_values("bank_menu_index", kind="mergesort")["menu_id"].tolist()
    custom_weights_path = Path(config["deployment_weights"]) if config.get("deployment_weights") else None
    weights_df = deployment_weights_module.resolve_deployment_weights(
        deployment_menu_ids, custom_weights_path, f"{domain}/{deployment_condition}"
    )

    candidate_matrix_dir = matrix_run_dir / domain / "candidate"
    deployment_matrix_dir = matrix_run_dir / domain / deployment_condition
    matrix_checksums = {
        "candidate_actions_csv": sha256_of_file(candidate_matrix_dir / "actions.csv"),
        "candidate_regret_csv": sha256_of_file(candidate_matrix_dir / "regret.csv"),
        "deployment_actions_csv": sha256_of_file(deployment_matrix_dir / "actions.csv"),
        "deployment_regret_csv": sha256_of_file(deployment_matrix_dir / "regret.csv"),
    }
    agent_prior_checksum = _agent_prior_checksum(reference_agents_df, agent_priors)
    deployment_weight_checksum = _sha256_of_text(weights_df.to_csv(index=False))
    methods_checksum = _sha256_of_text(json.dumps(config["methods"], sort_keys=True))

    input_hash = _input_content_hash(
        {
            "run_id": run_id, "domain": domain, "deployment_condition": deployment_condition,
            "distance_type": config["distance_type"], "mode": config["mode"], "epsilon": epsilon,
            "budget_max": budget_max, "seed": root_seed, "methods_checksum": methods_checksum,
            "agent_prior_checksum": agent_prior_checksum, "deployment_weight_checksum": deployment_weight_checksum,
            "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
            **matrix_checksums,
        }
    )
    return _result_dir(output_dir, run_id, config, input_hash)


def run_experiment(config: dict, cancel_check: Any | None = None) -> Path:
    """Resolve, validate, run, and atomically publish one J6 experiment.

    cancel_check: optional zero-argument callable, polled between methods
    (never mid-method). If it returns True, ExperimentCancelled is raised
    immediately -- before any output file has been written, so a
    cancellation never leaves a partial or corrupt result on disk.

    Returns the published result directory. Raises ValidationError on any
    configuration or data-contract problem (never a partial result).
    """
    validate_experiment_config(config)
    started_at = datetime.now(timezone.utc)
    start_time = time.monotonic()

    menu_run_dir = Path(config["menu_run_dir"])
    matrix_run_dir = Path(config["matrix_run_dir"])
    output_dir = Path(config["output_dir"])
    domain = config["domain"]
    deployment_condition = config["deployment_condition"]
    budget_max = int(config.get("budget_max", DEFAULT_BUDGET_MAX))
    root_seed = int(config["seed"])

    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    validation_summary = validate_rule_reveal_data(data)
    run_id = data["manifest"]["run_id"]
    run_status = data["manifest"].get("run_status", "unknown")

    domain_data = data["domains"][domain]
    candidate_bank = domain_data["banks"]["candidate"]
    deployment_bank = domain_data["banks"][deployment_condition]
    candidate_menu_ids = domain_data["menu_bank_menu_ids"]["candidate"]
    deployment_menu_ids = domain_data["menu_bank_menu_ids"][deployment_condition]

    reference_agents_df = data["reference_agents"].sort_values("agent_index", kind="mergesort").reset_index(drop=True)
    agent_priors = resolve_agent_priors(reference_agents_df, config.get("reference_priors"))
    num_agents = len(reference_agents_df)

    weights_context = f"{domain}/{deployment_condition}"
    custom_weights_path = Path(config["deployment_weights"]) if config.get("deployment_weights") else None
    weights_df = deployment_weights_module.resolve_deployment_weights(deployment_menu_ids, custom_weights_path, weights_context)
    weights_vec = deployment_weights_module.weight_vector(weights_df)

    action_distance = j2.compute_action_distance(deployment_bank["actions"], weights_vec)
    regret_distance = j2.compute_regret_distance(deployment_bank["regret"], weights_vec)
    selected_distance = action_distance if config["distance_type"] == "action" else regret_distance
    epsilon = config.get("epsilon") if config["mode"] == "threshold" else None
    pair_weight_matrix = j2.build_pair_weights(selected_distance, agent_priors, config["mode"], epsilon=epsilon)

    pairs = j2.build_pair_index(num_agents)
    pair_weight_vector = [float(pair_weight_matrix[i, j]) for i, j in pairs]
    coverage = j2.build_menu_coverage(candidate_bank["actions"])

    embeddings_df = domain_data["candidate_menu_embeddings"]
    embeddings_matrix, embeddings_menu_ids = _candidate_embeddings_matrix(embeddings_df)
    if embeddings_menu_ids != candidate_menu_ids:
        raise ValidationError(f"{domain}: candidate menu_embeddings.csv order does not match candidate menus.csv order")

    method_results = []
    for m in config["methods"]:
        if cancel_check is not None and cancel_check():
            raise ExperimentCancelled(f"cancelled before running method {m['name']!r}")
        method_run_budget = max(budget_max, BUDGET_CURVE_MAX) if m["name"] in _BUDGET_CURVE_EXTENDED_METHODS else budget_max
        method_results.append(
            _run_one_method(
                m, coverage, pair_weight_vector, candidate_menu_ids, candidate_bank["actions"], candidate_bank["regret"],
                agent_priors, embeddings_matrix, method_run_budget, root_seed,
            )
        )

    # --- Calibration/test (evaluation-agent) analysis is no longer computed
    # here at all -- Stage A (this function) is reference-agent-only by
    # construction (reference_agents.csv/actions.csv/regret.csv never
    # contain a calibration/test row, enforced by validate_matrix_labels),
    # and calibration/test computation now happens on demand, with its own
    # layered content-addressed identity, via
    # compute_or_get_calibration_analysis/freeze_threshold/
    # run_test_evaluation below -- never as a side effect of running an
    # experiment.
    legacy_registry_info = data.get("legacy_registry_info")
    requires_split_assignment = bool(legacy_registry_info["requires_explicit_assignment"]) if legacy_registry_info else False

    # --- Matrix-source provenance snapshot: read ONCE, here, at compute
    # time, and carried into config.json below -- never re-derived later by
    # re-reading matrix_run_dir/manifest.json live (that manifest can
    # legitimately change after this result is computed, e.g. a later
    # external upload replacing an earlier demo bundle for the same
    # run_id/domain; a historical result must keep showing what it was
    # ACTUALLY computed against, not whatever the matrix directory
    # currently contains). See rulereveal.server's get_result, which reads
    # this snapshot instead of the live manifest. ------------------------
    matrix_manifest_path = matrix_run_dir / "manifest.json"
    matrix_manifest = json.loads(matrix_manifest_path.read_text(encoding="utf-8")) if matrix_manifest_path.is_file() else {}
    matrix_provenance_snapshot = {
        "data_source": matrix_manifest.get("data_source"),
        "data_source_by_split": matrix_manifest.get("data_source_by_split"),
        "bundle_id": matrix_manifest.get("bundle_id"),
    }

    # --- Result identity: hash every result-defining input's actual content --

    candidate_matrix_dir = matrix_run_dir / domain / "candidate"
    deployment_matrix_dir = matrix_run_dir / domain / deployment_condition
    matrix_checksums = {
        "candidate_actions_csv": sha256_of_file(candidate_matrix_dir / "actions.csv"),
        "candidate_regret_csv": sha256_of_file(candidate_matrix_dir / "regret.csv"),
        "deployment_actions_csv": sha256_of_file(deployment_matrix_dir / "actions.csv"),
        "deployment_regret_csv": sha256_of_file(deployment_matrix_dir / "regret.csv"),
    }
    agent_prior_checksum = _agent_prior_checksum(reference_agents_df, agent_priors)
    deployment_weight_checksum = _sha256_of_text(weights_df.to_csv(index=False))
    methods_checksum = _sha256_of_text(json.dumps(config["methods"], sort_keys=True))

    input_hash = _input_content_hash(
        {
            "run_id": run_id, "domain": domain, "deployment_condition": deployment_condition,
            "distance_type": config["distance_type"], "mode": config["mode"], "epsilon": epsilon,
            "budget_max": budget_max, "seed": root_seed, "methods_checksum": methods_checksum,
            "agent_prior_checksum": agent_prior_checksum, "deployment_weight_checksum": deployment_weight_checksum,
            "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
            **matrix_checksums,
        }
    )

    result_dir = _result_dir(output_dir, run_id, config, input_hash)
    tmp_dir = result_dir.parent / f".tmp-{result_dir.name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    try:
        # selection_kind marks whether a method's row(s) reflect a real,
        # concrete selection ("actual") or -- for random only -- one
        # specific, arbitrarily-chosen repetition retained purely so there
        # is something concrete to show a step-by-step trace for
        # ("representative_repetition"). This must never be confused with
        # random's PRIMARY reported curve (budget_curve.csv's random rows,
        # method_summary.csv's final coverage), which is the across-
        # repetition mean -- see summary_curve in _run_one_method.
        selection_kind_by_method = {
            mr["name"]: ("representative_repetition" if mr["name"] == "random" else "actual") for mr in method_results
        }

        selected_rows = []
        for mr in method_results:
            for step, menu_idx in enumerate(mr["order"], start=1):
                selected_rows.append({
                    "method": mr["name"], "step": step, "menu_index": menu_idx, "menu_id": candidate_menu_ids[menu_idx],
                    "selection_kind": selection_kind_by_method[mr["name"]],
                })
        pd.DataFrame(selected_rows, columns=["method", "step", "menu_index", "menu_id", "selection_kind"]).to_csv(
            tmp_dir / "selected_menus.csv", index=False
        )

        curve_rows = []
        for mr in method_results:
            # random_selection's own bootstrap mean/CI across repetitions
            # (rulereveal.j5.random_selection's budget_curve_mean_ci), keyed
            # by budget -- populated only for the random method, never
            # required by any other reader of this file. mr["summary_curve"]
            # for random IS this same mean aggregate (see _run_one_method),
            # so weighted_pair_coverage below and ci_lower/ci_upper always
            # describe the identical across-repetition sample; there is no
            # code path left where they could disagree.
            ci_by_budget = {}
            if mr["extra"].get("budget_curve_mean_ci"):
                ci_by_budget = {row["budget"]: row for row in mr["extra"]["budget_curve_mean_ci"]}
            for row in mr["summary_curve"]:
                ci_row = ci_by_budget.get(row.budget)
                curve_rows.append({
                    "method": mr["name"], **row.__dict__,
                    "ci_lower": ci_row["ci_lower"] if ci_row else None,
                    "ci_upper": ci_row["ci_upper"] if ci_row else None,
                    # Mean +/- 1 standard error, computed directly from the
                    # same across-repetition sample as ci_lower/ci_upper
                    # (never derived from the CI itself) -- Figure 1's
                    # required plotted band (Work Packet J7).
                    "se": ci_row["se"] if ci_row else None,
                    "mean_minus_1se": ci_row["mean_minus_1se"] if ci_row else None,
                    "mean_plus_1se": ci_row["mean_plus_1se"] if ci_row else None,
                })
        pd.DataFrame(curve_rows).to_csv(tmp_dir / "budget_curve.csv", index=False)

        num_candidate_menus = len(candidate_menu_ids)
        stopping_reason_by_method = {
            mr["name"]: _classify_stopping_reason(
                mr["name"], mr["extra"].get("stopping_reason"), len(mr["order"]), mr["requested_budget_max"], num_candidate_menus,
            )
            for mr in method_results
        }

        summary_rows = [
            {
                "method": mr["name"], "num_selected": len(mr["order"]), "runtime_seconds": mr["runtime_seconds"],
                "final_weighted_pair_coverage": mr["summary_curve"][-1].weighted_pair_coverage if mr["summary_curve"] else 0.0,
                # Additive fields (never remove/rename the four columns above --
                # older results and readers depend on their exact names): the
                # requested ceiling, the actual last selection step (identical
                # to num_selected today, kept as its own explicit column since
                # "how far did selection get" is a distinct question from "how
                # many were selected" even though they currently coincide),
                # and why selection stopped there -- see
                # _classify_stopping_reason's docstring. requested_budget_max
                # is THIS method's own actual run budget (mr["requested_
                # budget_max"], set in _run_one_method), never the outer
                # config budget_max -- they differ for the three methods
                # extended through BUDGET_CURVE_MAX (see
                # _BUDGET_CURVE_EXTENDED_METHODS).
                "requested_budget_max": mr["requested_budget_max"],
                "final_step": len(mr["order"]),
                "stopping_reason": stopping_reason_by_method[mr["name"]],
                # Primary, unit-independent scientific metric (see
                # rulereveal.metrics' module docstring): always in [0, 1].
                # final_weighted_pair_coverage above is kept unchanged/
                # unrenamed for backward compatibility -- it is the raw
                # covered-weight mass, not itself a fraction.
                "final_normalized_weighted_coverage": (
                    mr["summary_curve"][-1].normalized_weighted_coverage if mr["summary_curve"] else 0.0
                ),
            }
            for mr in method_results
        ]
        pd.DataFrame(summary_rows).to_csv(tmp_dir / "method_summary.csv", index=False)

        # --- Selection trace: one row per real selection step (never a
        # plateau row -- see budget_curve.csv for those), built entirely from
        # already-computed curve values (no re-run of J3/J5's math). A
        # step's marginal_gain is the exact same weighted-coverage delta
        # J3's own greedy trace records internally (rulereveal.j3's
        # SelectionStep.marginal_gain uses the identical formula), so
        # deriving it here from two already-saved weighted_pair_coverage
        # values is not a second implementation, just arithmetic over one
        # method's own already-published curve. For random, this trace
        # follows the SAME representative repetition as selected_menus.csv
        # (mr["curve"], never mr["summary_curve"]) -- a concrete step-by-
        # step trace has no "mean" analog, so it is explicitly labeled
        # rather than silently mixed with the mean-based summary curve.
        trace_rows = []
        for mr in method_results:
            order_len = len(mr["order"])
            stop_reason = stopping_reason_by_method[mr["name"]]
            selection_kind = selection_kind_by_method[mr["name"]]
            curve = mr["curve"]  # curve[b] is exactly the budget==b row (0..budget_max, contiguous)
            for step in range(1, order_len + 1):
                row = curve[step]
                prev = curve[step - 1]
                is_final_step = step == order_len
                trace_rows.append({
                    "method": mr["name"], "step": step,
                    "menu_id": row.menu_id, "menu_index": row.menu_index,
                    "marginal_gain": row.weighted_pair_coverage - prev.weighted_pair_coverage,
                    "cumulative_weighted_coverage": row.weighted_pair_coverage,
                    "cumulative_normalized_weighted_coverage": row.normalized_weighted_coverage,
                    "cumulative_unweighted_coverage": row.unweighted_positive_pair_coverage,
                    "remaining_uncovered_weight": row.residual_weighted_ambiguity,
                    "is_final_step": is_final_step,
                    "stopping_reason": stop_reason if is_final_step else "",
                    "selection_kind": selection_kind,
                })
        trace_columns = [
            "method", "step", "menu_id", "menu_index", "marginal_gain", "cumulative_weighted_coverage",
            "cumulative_normalized_weighted_coverage", "cumulative_unweighted_coverage", "remaining_uncovered_weight",
            "is_final_step", "stopping_reason", "selection_kind",
        ]
        pd.DataFrame(trace_rows, columns=trace_columns).to_csv(tmp_dir / "selection_trace.csv", index=False)

        random_rows = []
        for mr in method_results:
            if mr["name"] == "random":
                per_rep_curves = mr["extra"].get("per_repetition_curves") or []
                reps = mr["extra"].get("repetitions", [])
                for rep in reps:
                    i = rep["repetition"]
                    curve = per_rep_curves[i] if i < len(per_rep_curves) else []
                    if curve:
                        # One row per (repetition, budget): the exact
                        # repetition-level outcome observations
                        # budget_curve.csv's random rows' mean/SE/CI are
                        # computed from -- Work Packet J7's "export
                        # repetition-level outcomes", never only the
                        # aggregate summary.
                        for point in curve:
                            random_rows.append({
                                "repetition": i, "seed": rep["seed"], "budget": point.budget,
                                "weighted_pair_coverage": point.weighted_pair_coverage,
                                "normalized_weighted_coverage": point.normalized_weighted_coverage,
                                "residual_weighted_ambiguity": point.residual_weighted_ambiguity,
                                "selected_menu_ids": "|".join(rep["selected_menu_ids"]),
                            })
                    else:
                        random_rows.append({
                            "repetition": i, "seed": rep["seed"], "budget": None,
                            "weighted_pair_coverage": None, "normalized_weighted_coverage": None,
                            "residual_weighted_ambiguity": None,
                            "selected_menu_ids": "|".join(rep["selected_menu_ids"]),
                        })
        pd.DataFrame(
            random_rows,
            columns=[
                "repetition", "seed", "budget", "weighted_pair_coverage",
                "normalized_weighted_coverage", "residual_weighted_ambiguity", "selected_menu_ids",
            ],
        ).to_csv(tmp_dir / "random_repetitions.csv", index=False)

        config_out = {
            **{k: v for k, v in config.items() if k not in ("menu_run_dir", "matrix_run_dir", "output_dir")},
            "menu_run_dir": str(menu_run_dir), "matrix_run_dir": str(matrix_run_dir),
            "run_id": run_id, "run_status": run_status, "input_hash": input_hash,
            "num_agents": num_agents, "num_candidate_menus": len(candidate_menu_ids),
            "num_deployment_menus": len(deployment_menu_ids),
            "generator_version": data["manifest"]["generator_version"],
            "full_config_hash": data["manifest"]["full_config_hash"],
            "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
            "matrix_provenance_snapshot": matrix_provenance_snapshot,
            "requires_split_assignment": requires_split_assignment,
            "priors_source": "custom" if config.get("reference_priors") else "reference_agents_csv",
            "priors_used": dict(zip(reference_agents_df["agent_id"].tolist(), agent_priors.tolist())),
        }
        (tmp_dir / "config.json").write_text(json.dumps(config_out, indent=2, sort_keys=True, default=str), encoding="utf-8")
        (tmp_dir / "validation.json").write_text(json.dumps(validation_summary, indent=2, sort_keys=True), encoding="utf-8")

        finished_at = datetime.now(timezone.utc)
        runtime_json = {
            "started_at": started_at.isoformat(), "finished_at": finished_at.isoformat(),
            "runtime_seconds": time.monotonic() - start_time,
            "per_method_runtime_seconds": {mr["name"]: mr["runtime_seconds"] for mr in method_results},
        }
        (tmp_dir / "runtime.json").write_text(json.dumps(runtime_json, indent=2, sort_keys=True), encoding="utf-8")
        (tmp_dir / "memory.json").write_text(json.dumps({"peak_rss_bytes": _peak_memory_bytes()}, indent=2), encoding="utf-8")
        (tmp_dir / "seed.txt").write_text(str(root_seed), encoding="utf-8")
        (tmp_dir / "source_snapshot.txt").write_text(_source_snapshot() or "", encoding="utf-8")

        provenance = {
            "matrix_checksums": matrix_checksums, "agent_prior_checksum": agent_prior_checksum,
            "deployment_weight_checksum": deployment_weight_checksum, "methods_checksum": methods_checksum,
            "input_hash": input_hash,
        }
        (tmp_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")

        if result_dir.exists():
            shutil.rmtree(result_dir)
        result_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir.rename(result_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        raise

    return result_dir


# =============================================================================
# Stage B (calibration) / Stage C (test) -- layered, content-addressed identity
# =============================================================================
#
# Stage A's own result identity (input_hash / result_dir above) is derived
# only from reference-agent data and is never touched by anything below --
# calibration and test agents have no effect on it, by construction (see
# validate_matrix_labels's row/column alignment enforcement).
#
# Calibration and test artifacts each get their OWN content-addressed
# identity, layered on top of Stage A's:
#
#   result_id                -- Stage A (above), reference-only.
#   calibration_analysis_id  -- result_id + selected-menu checksum +
#                                calibration registry/matrix checksums +
#                                the threshold-selection rule + its MAE
#                                tolerance.
#   frozen_threshold_id      -- calibration_analysis_id + the frozen
#                                threshold artifact's own content checksum.
#   test_evaluation_id       -- frozen_threshold_id + test registry/matrix
#                                checksums.
#
# Every id is a deterministic sha256 of a canonical JSON payload (the same
# convention as _agent_prior_checksum), so identical inputs always reuse
# the same directory and different inputs always get a new one -- nothing
# below is ever overwritten in place. Directory layout, all rooted at a
# Stage-A result_dir:
#
#   calibration/<calibration_analysis_id>/
#     calibration_analysis.json
#     calibration_novelty_scores.csv
#     calibration_predictions.csv
#     calibration_risk_coverage.csv
#     family_separation_summary.json
#     thresholds/<frozen_threshold_id>/
#       abstention_threshold.json
#       test/<test_evaluation_id>/
#         test_evaluation.json
#         test_predictions.csv
#         test_abstention_decisions.csv
#         family_separation_summary.json
#   active_pointers.json  -- UI convenience only, never authoritative.


def compute_calibration_analysis_id(
    result_id: str, selected_menu_checksum: str, calibration_registry_checksum: str,
    calibration_matrix_checksum: str, threshold_selection_rule: str, maximum_calibration_mae: float,
) -> str:
    payload = {
        "result_id": result_id, "selected_menu_checksum": selected_menu_checksum,
        "calibration_registry_checksum": calibration_registry_checksum,
        "calibration_matrix_checksum": calibration_matrix_checksum,
        "threshold_selection_rule": threshold_selection_rule,
        "maximum_calibration_mae": maximum_calibration_mae,
        # See ANALYSIS_IMPLEMENTATION_VERSION's docstring: included directly
        # (not only inherited transitively via result_id) so a scientific/
        # schema change to calibration computation itself -- e.g. newly
        # populated metadata columns, or a threshold-status vocabulary fix
        # -- always produces a fresh calibration_analysis_id, never a
        # silent reuse of a directory computed under older code.
        "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
    }
    return _sha256_of_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def compute_frozen_threshold_id(calibration_analysis_id: str, threshold_artifact_content_checksum: str) -> str:
    payload = {
        "calibration_analysis_id": calibration_analysis_id,
        "threshold_artifact_content_checksum": threshold_artifact_content_checksum,
        "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
    }
    return _sha256_of_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def compute_test_evaluation_id(frozen_threshold_id: str, test_registry_checksum: str, test_matrix_checksum: str) -> str:
    payload = {
        "frozen_threshold_id": frozen_threshold_id,
        "test_registry_checksum": test_registry_checksum,
        "test_matrix_checksum": test_matrix_checksum,
        "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
    }
    return _sha256_of_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _split_agent_ids(registry_df: pd.DataFrame, domain: str, split: str) -> list[str]:
    mask = (registry_df["domain"] == domain) & (registry_df["split"] == split)
    return sorted(registry_df.loc[mask, "agent_id"].unique().tolist())


def _registry_subset_checksum(registry_df: pd.DataFrame, domain: str, split: str) -> str:
    """Content checksum of exactly one split's rows for one domain -- so
    changing a calibration row never changes this checksum for test (and
    vice versa), and changing neither leaves it byte-identical.
    """
    subset = registry_df[(registry_df["domain"] == domain) & (registry_df["split"] == split)].sort_values("agent_id")
    payload = json.dumps(subset.to_dict("records"), sort_keys=True, default=str)
    return _sha256_of_text(payload)


def _evaluation_matrix_checksum(
    evaluation_actions_df: pd.DataFrame | None, evaluation_deployment_regret_by_bank: dict[str, pd.DataFrame | None],
    agent_ids: list[str],
) -> str:
    """Content checksum of exactly one split's rows across
    evaluation_actions.csv + evaluation_deployment_regret.csv -- restricted
    to agent_ids (that split's own agents), never the whole file, so a
    change to another split's rows in the same physical file never changes
    this checksum.
    """
    parts: dict[str, str] = {}
    if evaluation_actions_df is not None:
        rows = evaluation_actions_df[evaluation_actions_df["agent_id"].isin(agent_ids)].sort_values("agent_id")
        parts["evaluation_actions"] = rows.to_csv(index=False)
    for bank, df in sorted(evaluation_deployment_regret_by_bank.items()):
        if df is not None:
            rows = df[df["agent_id"].isin(agent_ids)].sort_values("agent_id")
            parts[f"evaluation_deployment_regret_{bank}"] = rows.to_csv(index=False)
    return _sha256_of_text(json.dumps(parts, sort_keys=True))


def _selected_menu_ids_for_method(result_dir: Path, method_name: str, max_step: int | None = None) -> list[str]:
    """selected_menus.csv may carry more steps than the PRIMARY selected
    set S for methods extended through BUDGET_CURVE_MAX (see
    _BUDGET_CURVE_EXTENDED_METHODS) -- max_step, when given, caps the
    returned menu set to steps 1..max_step, which callers computing the
    scientific selected menu set S (signature novelty, calibration, test
    evaluation) MUST always pass (as the study's actual configured
    budget_max/PRIMARY_BUDGET), so S never silently grows to include
    budget-curve-only extension steps. Callers that genuinely want the
    method's full recorded trace (e.g. budget-curve/provenance tooling)
    pass max_step=None.
    """
    df = pd.read_csv(result_dir / "selected_menus.csv")
    rows = df[df["method"] == method_name].sort_values("step")
    if max_step is not None:
        rows = rows[rows["step"] <= max_step]
    if rows.empty:
        raise ValidationError(f"no selected menus recorded for method {method_name!r} in {result_dir}")
    return rows["menu_id"].tolist()


def _selected_menu_checksum(selected_menu_ids: list[str]) -> str:
    # Order is semantically meaningful (selection order) -- never sorted.
    return _sha256_of_text(json.dumps(selected_menu_ids))


_CALIBRATION_ANALYSIS_FILES = (
    "calibration_analysis.json", "calibration_novelty_scores.csv", "calibration_predictions.csv",
    "calibration_risk_coverage.csv", "family_separation_summary.json",
)


def _calibration_analysis_is_complete(analysis_dir: Path) -> bool:
    return analysis_dir.is_dir() and all((analysis_dir / f).is_file() for f in _CALIBRATION_ANALYSIS_FILES)


def _read_active_pointers(result_dir: Path) -> dict:
    pointer_path = result_dir / "active_pointers.json"
    if not pointer_path.is_file():
        return {}
    try:
        return json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_active_pointers(result_dir: Path, payload: dict) -> None:
    """Best-effort UI-convenience pointer file -- never consulted for
    scientific correctness, only for "what to show as active by default".
    Written atomically, but a failure here must never break the caller's
    actual computation.
    """
    tmp = result_dir / ".tmp-active_pointers.json"
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(result_dir / "active_pointers.json")
    except OSError:
        if tmp.exists():
            tmp.unlink()


def _update_active_pointer(result_dir: Path, section: str, key: str, value: str) -> None:
    payload = _read_active_pointers(result_dir)
    payload.setdefault(section, {})[key] = value
    _write_active_pointers(result_dir, payload)


def _append_threshold_history(result_dir: Path, calibration_analysis_id: str, frozen_threshold_id: str, action: str) -> None:
    """Lightweight audit trail of freeze/unfreeze actions, appended to the
    same best-effort active_pointers.json convenience file -- never a
    correctness input, only a record of what happened and when."""
    payload = _read_active_pointers(result_dir)
    payload.setdefault("threshold_history", []).append({
        "calibration_analysis_id": calibration_analysis_id, "frozen_threshold_id": frozen_threshold_id,
        "action": action, "at": datetime.now(timezone.utc).isoformat(),
    })
    _write_active_pointers(result_dir, payload)


def unfreeze_threshold(result_dir: Path, calibration_analysis_id: str) -> dict:
    """Explicit action only: clear the ACTIVE pointer for this calibration
    analysis so no frozen threshold is currently active for it.

    Never deletes or modifies the immutable abstention_threshold.json
    artifact itself, nor any test evaluation computed under it -- both
    remain fully readable by their own IDs, they simply stop being "the
    current one" for new test-evaluation runs. Never silently selects a
    different historical threshold to become active instead -- after this
    call, this calibration analysis has NO active threshold until an
    explicit freeze (of the same or a different configuration) happens
    again.
    """
    payload = _read_active_pointers(result_dir)
    by_calibration = payload.get("frozen_threshold_id_by_calibration_analysis", {})
    previous_frozen_threshold_id = by_calibration.pop(calibration_analysis_id, None)
    _write_active_pointers(result_dir, payload)
    if previous_frozen_threshold_id is not None:
        _append_threshold_history(result_dir, calibration_analysis_id, previous_frozen_threshold_id, "unfrozen")
    return {"status": "unfrozen", "previous_frozen_threshold_id": previous_frozen_threshold_id}


def content_differs_between_result_dirs(
    fresh_dir: Path, existing_dir: Path, *, csv_files: tuple[str, ...] = (), json_files: tuple[str, ...] = (),
    ignore_keys: frozenset[str] = frozenset({"created_at"}),
) -> list[str]:
    """Compare the scientific-content files of a freshly (re)computed
    artifact directory against an already-persisted one of the identical
    content-addressed identity. Used to PROVE a forced recompute still
    produces the same result, rather than trusting the identity match
    alone -- see force_recompute below and rulereveal.study's Stage-A
    recompute-and-verify path. json_files are compared with ignore_keys
    stripped first (wall-clock metadata such as created_at legitimately
    differs between two genuine computations of identical scientific
    content). Returns a list of human-readable mismatch descriptions,
    empty if everything compared matches.
    """
    mismatches: list[str] = []
    for name in csv_files:
        fresh_bytes = (fresh_dir / name).read_bytes() if (fresh_dir / name).is_file() else None
        existing_bytes = (existing_dir / name).read_bytes() if (existing_dir / name).is_file() else None
        if fresh_bytes != existing_bytes:
            mismatches.append(f"{name} differs between the freshly recomputed result and the existing content-addressed result")
    for name in json_files:
        fresh_path, existing_path = fresh_dir / name, existing_dir / name
        fresh_payload = json.loads(fresh_path.read_text(encoding="utf-8")) if fresh_path.is_file() else None
        existing_payload = json.loads(existing_path.read_text(encoding="utf-8")) if existing_path.is_file() else None
        if isinstance(fresh_payload, dict):
            fresh_payload = {k: v for k, v in fresh_payload.items() if k not in ignore_keys}
        if isinstance(existing_payload, dict):
            existing_payload = {k: v for k, v in existing_payload.items() if k not in ignore_keys}
        if fresh_payload != existing_payload:
            mismatches.append(f"{name} differs between the freshly recomputed result and the existing content-addressed result")
    return mismatches


def _promote_live_json_fields(src_path: Path, dst_path: Path, keys: frozenset[str]) -> None:
    """After a force_recompute is verified byte-for-byte identical in
    scientific content to the existing content-addressed artifact (see
    content_differs_between_result_dirs), still refresh the fields that
    are legitimately execution-scoped (e.g. created_at, or a live-read
    provenance snapshot excluded from the identity hash) from the fresh
    scratch computation into the kept, possibly-nested-artifact-bearing
    directory -- so a genuinely fresh execution's timestamp/provenance is
    what gets packaged, not an hours-old one from whenever this exact
    content was first computed.
    """
    if not src_path.is_file() or not dst_path.is_file():
        return
    src = json.loads(src_path.read_text(encoding="utf-8"))
    dst = json.loads(dst_path.read_text(encoding="utf-8"))
    changed = False
    for key in keys:
        if key in src and dst.get(key) != src[key]:
            dst[key] = src[key]
            changed = True
    if changed:
        dst_path.write_text(json.dumps(dst, indent=2, sort_keys=True, default=str), encoding="utf-8")


def compute_or_get_calibration_analysis(
    result_dir: Path, method_name: str, data: dict, domain: str, deployment_condition: str,
    provenance: dict, maximum_calibration_mae: float = DEFAULT_MAXIMUM_CALIBRATION_MAE,
    compute_if_missing: bool = True, force_recompute: bool = False,
) -> dict:
    """Read-through cache: compute (or return the already-computed)
    calibration analysis for one Stage-A result's method selection and the
    CURRENT calibration-agent data.

    Content-addressed by calibration_analysis_id -- identical calibration
    data always reuses the same directory; changed calibration data always
    gets a new one, never overwriting the old. Never touches test-split
    agents. provenance: caller-supplied context to carry through into the
    saved artifact (must include at least "result_id"; may also include
    "budget", "distance_type", "distance_mode", "menu_run_id",
    "reference_registry_checksum", "matrix_bundle_checksum" for later use
    by freeze_threshold).

    Returns {"status": "not_available", "reason": ...} if calibration data
    isn't usable (no registry, legacy held_out rows present, no
    calibration agents, no evaluation_actions.csv/evaluation_deployment_
    regret.csv) -- never fabricates an id or empty-but-labeled artifact in
    that case.

    compute_if_missing=False: once the (cheap, hashing-only) identity
    checks below determine this analysis is NOT already computed on disk,
    return {"status": "not_computed", "reason": ...} immediately instead
    of running any novelty/prediction computation. Used by callers that
    must guarantee read-only navigation never has the side effect of
    computing new scientific output (see rulereveal.server's Result
    Explorer wiring) -- default True preserves every existing caller's
    behavior unchanged.
    """
    result_id = provenance["result_id"]
    # PRIMARY_BUDGET, never the (possibly BUDGET_CURVE_MAX-extended) full
    # recorded trace -- signature novelty must always be computed over
    # exactly the primary B=8 selected menu set S, regardless of how far
    # this method's own budget_curve.csv/selected_menus.csv rows extend.
    selected_menu_ids = _selected_menu_ids_for_method(result_dir, method_name, max_step=PRIMARY_BUDGET)
    selected_menu_checksum = _selected_menu_checksum(selected_menu_ids)

    registry_df = data.get("agent_registry")
    legacy_info = data.get("legacy_registry_info")
    if registry_df is None:
        return {"status": "not_available", "reason": "no agent_registry.csv provided"}
    if legacy_info and legacy_info["requires_explicit_assignment"]:
        return {
            "status": "not_available",
            "reason": "legacy held_out agents present -- explicit calibration/test reassignment required",
        }

    calibration_agent_ids = _split_agent_ids(registry_df, domain, "calibration")
    if not calibration_agent_ids:
        return {"status": "not_available", "reason": "no calibration agents available"}

    domain_data = data["domains"][domain]
    candidate_bank = domain_data["banks"]["candidate"]
    deployment_bank = domain_data["banks"][deployment_condition]
    evaluation_actions_df = candidate_bank.get("evaluation_actions_df")
    evaluation_deployment_regret_df = deployment_bank.get("evaluation_deployment_regret_df")
    if evaluation_actions_df is None:
        return {"status": "not_available", "reason": "no evaluation_actions.csv provided"}
    if evaluation_deployment_regret_df is None:
        return {
            "status": "not_available",
            "reason": "no evaluation_deployment_regret.csv provided for this deployment condition",
        }

    calibration_registry_checksum = _registry_subset_checksum(registry_df, domain, "calibration")
    calibration_matrix_checksum = _evaluation_matrix_checksum(
        evaluation_actions_df, {deployment_condition: evaluation_deployment_regret_df}, calibration_agent_ids,
    )
    calibration_analysis_id = compute_calibration_analysis_id(
        result_id, selected_menu_checksum, calibration_registry_checksum, calibration_matrix_checksum,
        SELECTION_RULE_LARGEST_COVERAGE_SUBJECT_TO_MAE, maximum_calibration_mae,
    )

    analysis_dir = result_dir / "calibration" / calibration_analysis_id
    already_complete = _calibration_analysis_is_complete(analysis_dir)
    if already_complete and not force_recompute:
        payload = json.loads((analysis_dir / "calibration_analysis.json").read_text(encoding="utf-8"))
        _update_active_pointer(result_dir, "calibration_analysis_id_by_method", method_name, calibration_analysis_id)
        return {"status": "computed", "analysis_dir": analysis_dir, "recomputed_this_call": False, **payload}

    if not compute_if_missing:
        return {
            "status": "not_computed",
            "reason": "not yet computed for this method -- navigation never computes new scientific output",
            "calibration_analysis_id": calibration_analysis_id,
        }

    reference_agents_df = data["reference_agents"].sort_values("agent_index", kind="mergesort").reset_index(drop=True)
    candidate_menu_ids = domain_data["menu_bank_menu_ids"]["candidate"]
    candidate_actions_df = pd.DataFrame(candidate_bank["actions"], columns=candidate_menu_ids)
    candidate_actions_df.insert(0, "agent_id", reference_agents_df["agent_id"].tolist())
    reference_signatures = {
        row["agent_id"]: [str(row[mid]) for mid in selected_menu_ids] for _, row in candidate_actions_df.iterrows()
    }
    calibration_signatures = {
        row["agent_id"]: [str(row[mid]) for mid in selected_menu_ids if mid in evaluation_actions_df.columns]
        for _, row in evaluation_actions_df.iterrows()
        if row["agent_id"] in set(calibration_agent_ids)
    }

    domain_registry = registry_df[registry_df["domain"] == domain]
    represented_by_agent = dict(
        zip(domain_registry["agent_id"], domain_registry["represented_family"].astype(str).str.lower() == "true")
    )

    reference_mean_regret = novelty.mean_deployment_regret_by_agent(deployment_bank["agent_ids"], deployment_bank["regret"])
    eval_agent_ids, eval_regret_array = evaluation_deployment_regret_array(evaluation_deployment_regret_df)
    calibration_actual_mean_regret = novelty.mean_deployment_regret_by_agent(eval_agent_ids, eval_regret_array)

    calibration_signatures_usable = {
        a: sig for a, sig in calibration_signatures.items() if a in calibration_actual_mean_regret
    }
    if not calibration_signatures_usable:
        return {"status": "not_available", "reason": "no calibration agents have deployment regret data"}

    split_by_agent = dict.fromkeys(calibration_signatures_usable, "calibration")
    predictions = novelty.compute_predictions(
        calibration_signatures_usable, reference_signatures, reference_mean_regret, calibration_actual_mean_regret,
        domain, split_by_agent, represented_by_agent,
    )
    novelty_records = novelty.compute_novelty_scores(
        calibration_signatures_usable, reference_signatures, domain, split_by_agent, represented_by_agent,
    )

    novelty_by_agent = {p.agent_id: p.novelty_score for p in predictions}
    predicted_by_agent = {p.agent_id: p.predicted_regret for p in predictions}
    actual_by_agent = {p.agent_id: p.actual_regret for p in predictions}
    suggested_threshold = novelty.select_abstention_threshold_by_max_mae(
        novelty_by_agent, actual_by_agent, predicted_by_agent, maximum_calibration_mae,
    )
    family_summary = novelty.family_separation_summary(novelty_records)
    thresholds_grid = sorted(set(novelty_by_agent.values()) | {0.0, 1.0})
    prediction_error_by_agent = {p.agent_id: p.prediction_error for p in predictions}
    risk_rows = [
        {"split": "calibration", **row}
        for row in novelty.risk_coverage_curve(novelty_by_agent, prediction_error_by_agent, thresholds_grid)
    ]

    analysis_payload = {
        **provenance,
        "calibration_analysis_id": calibration_analysis_id,
        "method": method_name,
        "domain": domain,
        "deployment_condition": deployment_condition,
        "selected_menu_checksum": selected_menu_checksum,
        "calibration_registry_checksum": calibration_registry_checksum,
        "calibration_matrix_checksum": calibration_matrix_checksum,
        "maximum_calibration_mae": maximum_calibration_mae,
        "threshold_selection_rule": SELECTION_RULE_LARGEST_COVERAGE_SUBJECT_TO_MAE,
        "suggested_threshold": suggested_threshold,
        "num_calibration_agents": len(calibration_signatures_usable),
        "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    tmp_dir = analysis_dir.parent / f".tmp-{calibration_analysis_id}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    try:
        pd.DataFrame(
            [{**r.__dict__, "nearest_reference_tie_ids": "|".join(r.nearest_reference_tie_ids)} for r in novelty_records],
            columns=NOVELTY_SCORES_COLUMNS,
        ).to_csv(tmp_dir / "calibration_novelty_scores.csv", index=False)
        # Every metadata column PREDICTION_RECORD_COLUMNS declares is
        # populated here, from values already known at this exact point
        # (this analysis's own domain/deployment_condition/result_id/
        # calibration_analysis_id) -- never left blank for a downstream
        # reader to guess from context. calibration rows have no
        # frozen_threshold_id/test_evaluation_id yet (those artifacts do
        # not exist until an explicit freeze/test-evaluation happens), so
        # those two columns are correctly absent from
        # PREDICTION_RECORD_COLUMNS entirely rather than populated with a
        # fabricated placeholder. nearest_reference_tie_ids is pipe-joined
        # (the full tied set, never just the lexicographic winner + a count).
        prediction_rows = [
            {
                **p.__dict__, "deployment_condition": deployment_condition,
                "selected_menu_checksum": selected_menu_checksum, "result_id": result_id,
                "calibration_analysis_id": calibration_analysis_id,
                "nearest_reference_tie_ids": "|".join(p.nearest_reference_tie_ids),
            }
            for p in predictions
        ]
        pd.DataFrame(prediction_rows, columns=PREDICTION_RECORD_COLUMNS).to_csv(
            tmp_dir / "calibration_predictions.csv", index=False
        )
        risk_df = pd.DataFrame(risk_rows, columns=RISK_COVERAGE_COLUMNS) if risk_rows else pd.DataFrame(columns=RISK_COVERAGE_COLUMNS)
        risk_df.to_csv(tmp_dir / "calibration_risk_coverage.csv", index=False)
        (tmp_dir / "family_separation_summary.json").write_text(
            json.dumps(family_summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        (tmp_dir / "calibration_analysis.json").write_text(
            json.dumps(analysis_payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(tmp_dir)
        raise

    if already_complete:
        # force_recompute with an existing artifact: analysis_dir may
        # already carry a nested thresholds/ subtree (frozen thresholds,
        # and their own nested test/ evaluations) that other studies may
        # reference by this exact calibration_analysis_id -- a blind
        # rmtree-and-replace would destroy it. Prove the recompute
        # produced the identical scientific content instead of trusting
        # the identity match alone, then discard the scratch copy and
        # leave the existing, possibly-nested-artifact-bearing directory
        # untouched. A genuine mismatch means this "content-addressed"
        # identity was not actually deterministic -- fail loudly rather
        # than silently overwrite something else may depend on.
        mismatches = content_differs_between_result_dirs(
            tmp_dir, analysis_dir,
            csv_files=("calibration_novelty_scores.csv", "calibration_predictions.csv", "calibration_risk_coverage.csv"),
            json_files=("family_separation_summary.json", "calibration_analysis.json"),
            # reference_registry_checksum/matrix_bundle_checksum (from
            # stage_a_provenance) are live-read snapshots, not inputs to
            # calibration_analysis_id's own hash (only calibration_
            # registry_checksum/calibration_matrix_checksum are) -- an
            # unrelated matrix-bundle republish can legitimately change
            # them across two genuine computations of the identical
            # calibration content.
            ignore_keys=frozenset({"created_at", "reference_registry_checksum", "matrix_bundle_checksum"}),
        )
        if not mismatches:
            _promote_live_json_fields(
                tmp_dir / "calibration_analysis.json", analysis_dir / "calibration_analysis.json",
                frozenset({"created_at", "reference_registry_checksum", "matrix_bundle_checksum"}),
            )
        shutil.rmtree(tmp_dir)
        if mismatches:
            raise ValidationError(
                "recompute produced different calibration analysis content for the identical "
                f"calibration_analysis_id {calibration_analysis_id!r} -- {mismatches[0]}"
            )
        _update_active_pointer(result_dir, "calibration_analysis_id_by_method", method_name, calibration_analysis_id)
        payload = json.loads((analysis_dir / "calibration_analysis.json").read_text(encoding="utf-8"))
        return {"status": "computed", "analysis_dir": analysis_dir, "recomputed_this_call": True, "verified_identical": True, **payload}

    analysis_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.rename(analysis_dir)
    _update_active_pointer(result_dir, "calibration_analysis_id_by_method", method_name, calibration_analysis_id)

    return {"status": "computed", "analysis_dir": analysis_dir, "recomputed_this_call": True, "verified_identical": None, **analysis_payload}


def _rule_status_for_tolerance(maximum_calibration_mae: float) -> str:
    """The three-way rule_status vocabulary (schemas.THRESHOLD_RULE_
    STATUSES): "confirmed_primary" for the confirmed primary tolerance,
    "confirmed_sensitivity" for the other confirmed sensitivity
    tolerances (both confirmed by the senior author), "provisional_pending_
    approval" only for a tolerance outside the confirmed set entirely.
    """
    if maximum_calibration_mae == CONFIRMED_CALIBRATION_MAE_TOLERANCE:
        return "confirmed_primary"
    if maximum_calibration_mae in CALIBRATION_SENSITIVITY_TOLERANCES:
        return "confirmed_sensitivity"
    return "provisional_pending_approval"


def freeze_threshold(
    analysis_dir: Path, calibration_analysis_id: str, maximum_calibration_mae: float | None = None,
) -> dict:
    """Explicit action only (never automatic): recompute the threshold-
    selection result from this calibration analysis's own saved
    predictions, and write it as an immutable, content-addressed
    frozen_threshold_id artifact.

    Idempotent: identical inputs always produce the identical
    frozen_threshold_id, so re-freezing an unchanged configuration returns
    the existing artifact (already_frozen=True) rather than creating a
    duplicate. rule_status is "confirmed_primary" when maximum_calibration_
    mae equals the confirmed primary tolerance (rulereveal.schemas.
    CONFIRMED_CALIBRATION_MAE_TOLERANCE = 0.05 -- the senior author's
    confirmed abstention rule, see the module docstring), "confirmed_
    sensitivity" for the other two confirmed sensitivity tolerances
    (rulereveal.schemas.CALIBRATION_SENSITIVITY_TOLERANCES = 0.025/0.10 --
    also confirmed by the senior author, reported as sensitivity analyses,
    never themselves frozen for final test evaluation), and "provisional_
    pending_approval" only for a tolerance outside this confirmed set
    entirely. The caller (the HTTP freeze endpoint) additionally REJECTS
    any tolerance other than the confirmed primary 0.05 outright for an
    OFFICIAL final-test-evaluation freeze, so in practice only "confirmed_
    primary" is ever reachable through that path; "confirmed_sensitivity"
    is reachable only via a direct, non-HTTP, sensitivity-only caller.
    Also records minimum_accepted_count (rulereveal.schemas.MIN_ACCEPTED_
    CALIBRATION_COUNT = 10, the confirmed rule's other explicit parameter)
    directly on the artifact.
    """
    analysis_payload = json.loads((analysis_dir / "calibration_analysis.json").read_text(encoding="utf-8"))
    if maximum_calibration_mae is None:
        maximum_calibration_mae = analysis_payload["maximum_calibration_mae"]

    predictions_df = pd.read_csv(analysis_dir / "calibration_predictions.csv")
    novelty_by_agent = dict(zip(predictions_df["agent_id"], predictions_df["novelty_score"]))
    actual_by_agent = dict(zip(predictions_df["agent_id"], predictions_df["actual_regret"]))
    predicted_by_agent = dict(zip(predictions_df["agent_id"], predictions_df["predicted_regret"]))

    threshold_result = novelty.select_abstention_threshold_by_max_mae(
        novelty_by_agent, actual_by_agent, predicted_by_agent, maximum_calibration_mae,
    )

    # threshold_result["status"] is the ALGORITHM's own vocabulary
    # ("threshold_found" | "abstain_all" -- see
    # novelty.select_abstention_threshold_by_max_mae), which never says
    # "frozen": that word is reserved exclusively for THIS artifact (an
    # explicit user freeze action actually happened to produce it). Map
    # "threshold_found" -> "frozen" here, at the one place a real freeze
    # artifact is created, so a pre-freeze "suggested_threshold" (see
    # compute_or_get_calibration_analysis) and this post-freeze artifact
    # can never be confused for one another by a shared "frozen" label.
    frozen_artifact_status = "frozen" if threshold_result["status"] == "threshold_found" else threshold_result["status"]
    threshold_payload = {
        "status": frozen_artifact_status,
        "threshold": threshold_result["threshold"],
        "selection_rule": threshold_result["selection_rule"],
        "maximum_calibration_mae": threshold_result["maximum_calibration_mae"],
        "calibration_coverage": threshold_result["calibration_coverage"],
        "calibration_accepted_mae": threshold_result["calibration_accepted_mae"],
        "minimum_accepted_count": threshold_result["minimum_accepted_count"],
        "budget": analysis_payload.get("budget"),
        "method": analysis_payload["method"],
        "domain": analysis_payload["domain"],
        "deployment_condition": analysis_payload["deployment_condition"],
        "distance_type": analysis_payload.get("distance_type"),
        "distance_mode": analysis_payload.get("distance_mode"),
        "menu_run_id": analysis_payload.get("menu_run_id"),
        "result_id": analysis_payload["result_id"],
        "calibration_analysis_id": calibration_analysis_id,
        "selected_menu_checksum": analysis_payload["selected_menu_checksum"],
        "reference_registry_checksum": analysis_payload.get("reference_registry_checksum"),
        "calibration_registry_checksum": analysis_payload["calibration_registry_checksum"],
        "matrix_bundle_checksum": analysis_payload.get("matrix_bundle_checksum"),
        "calibration_agent_ids": sorted(predictions_df["agent_id"].tolist()),
        "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rule_status": _rule_status_for_tolerance(maximum_calibration_mae),
    }
    stable_fields = {k: v for k, v in threshold_payload.items() if k != "created_at"}
    threshold_content_checksum = _sha256_of_text(json.dumps(stable_fields, sort_keys=True, default=str))
    frozen_threshold_id = compute_frozen_threshold_id(calibration_analysis_id, threshold_content_checksum)
    threshold_payload["frozen_threshold_id"] = frozen_threshold_id

    threshold_dir = analysis_dir / "thresholds" / frozen_threshold_id
    already_frozen = (threshold_dir / "abstention_threshold.json").is_file()
    # Always (re)write the artifact, even when already_frozen: threshold_
    # content_checksum (and therefore frozen_threshold_id) is computed
    # from stable_fields, which excludes created_at, so a re-freeze of an
    # already-frozen, identical threshold is guaranteed to reproduce every
    # field byte-for-byte except created_at -- no diff-and-verify step is
    # needed the way compute_or_get_calibration_analysis/run_test_
    # evaluation need one, since this recompute has no room to diverge.
    # Refreshing created_at here means a genuinely fresh execution that
    # re-freezes an already-frozen threshold packages this execution's own
    # timestamp instead of silently leaving an hours-old one in place.
    tmp_dir = threshold_dir.parent / f".tmp-{frozen_threshold_id}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    (tmp_dir / "abstention_threshold.json").write_text(
        json.dumps(threshold_payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    threshold_dir.parent.mkdir(parents=True, exist_ok=True)
    if threshold_dir.exists():
        shutil.rmtree(threshold_dir)
    tmp_dir.rename(threshold_dir)

    _update_active_pointer(
        analysis_dir.parent.parent, "frozen_threshold_id_by_calibration_analysis", calibration_analysis_id, frozen_threshold_id,
    )
    _append_threshold_history(
        analysis_dir.parent.parent, calibration_analysis_id, frozen_threshold_id,
        "reactivated" if already_frozen else "frozen",
    )

    return {"frozen_threshold_id": frozen_threshold_id, "already_frozen": already_frozen, "threshold_dir": threshold_dir, **threshold_payload}


_TEST_EVALUATION_FILES = (
    "test_evaluation.json", "test_predictions.csv", "test_abstention_decisions.csv", "family_separation_summary.json",
)


def _test_evaluation_is_complete(test_dir: Path) -> bool:
    return test_dir.is_dir() and all((test_dir / f).is_file() for f in _TEST_EVALUATION_FILES)


def run_test_evaluation(
    result_dir: Path, method_name: str, threshold_dir: Path, frozen_threshold_id: str,
    data: dict, domain: str, deployment_condition: str, force_recompute: bool = False,
) -> dict:
    """Explicit action only (never automatic after freeze, never a side
    effect of anything else): apply an already-frozen threshold to the
    CURRENT test-agent data.

    Content-addressed by test_evaluation_id, so changing test data never
    overwrites a previous test evaluation. The frozen threshold itself is
    only ever read here, never modified or recomputed. If the selected
    menu set has changed since the threshold was frozen (its
    selected_menu_checksum no longer matches), refuses with
    status="blocked" rather than silently applying a stale threshold.
    """
    threshold_payload = json.loads((threshold_dir / "abstention_threshold.json").read_text(encoding="utf-8"))

    # Same PRIMARY_BUDGET cap compute_or_get_calibration_analysis uses --
    # the frozen threshold's own selected_menu_checksum was computed over
    # exactly this same B=8 set, so capping identically here is what makes
    # the staleness check below meaningful rather than comparing a B=8
    # checksum to a silently-grown B=16 one.
    selected_menu_ids = _selected_menu_ids_for_method(result_dir, method_name, max_step=PRIMARY_BUDGET)
    selected_menu_checksum = _selected_menu_checksum(selected_menu_ids)
    if selected_menu_checksum != threshold_payload["selected_menu_checksum"]:
        return {
            "status": "blocked",
            "reason": "frozen threshold is stale: the selected menu set has changed since it was frozen",
        }

    registry_df = data.get("agent_registry")
    if registry_df is None:
        return {"status": "not_available", "reason": "no agent_registry.csv provided"}
    test_agent_ids = _split_agent_ids(registry_df, domain, "test")
    if not test_agent_ids:
        return {"status": "not_available", "reason": "no test agents available"}

    domain_data = data["domains"][domain]
    candidate_bank = domain_data["banks"]["candidate"]
    deployment_bank = domain_data["banks"][deployment_condition]
    evaluation_actions_df = candidate_bank.get("evaluation_actions_df")
    evaluation_deployment_regret_df = deployment_bank.get("evaluation_deployment_regret_df")
    if evaluation_actions_df is None or evaluation_deployment_regret_df is None:
        return {"status": "not_available", "reason": "no evaluation matrix data provided for test agents"}

    test_registry_checksum = _registry_subset_checksum(registry_df, domain, "test")
    test_matrix_checksum = _evaluation_matrix_checksum(
        evaluation_actions_df, {deployment_condition: evaluation_deployment_regret_df}, test_agent_ids,
    )
    test_evaluation_id = compute_test_evaluation_id(frozen_threshold_id, test_registry_checksum, test_matrix_checksum)

    test_dir = threshold_dir / "test" / test_evaluation_id
    already_complete = _test_evaluation_is_complete(test_dir)
    if already_complete and not force_recompute:
        payload = json.loads((test_dir / "test_evaluation.json").read_text(encoding="utf-8"))
        return {"status": "computed", "test_dir": test_dir, "recomputed_this_call": False, **payload}

    reference_agents_df = data["reference_agents"].sort_values("agent_index", kind="mergesort").reset_index(drop=True)
    candidate_menu_ids = domain_data["menu_bank_menu_ids"]["candidate"]
    candidate_actions_df = pd.DataFrame(candidate_bank["actions"], columns=candidate_menu_ids)
    candidate_actions_df.insert(0, "agent_id", reference_agents_df["agent_id"].tolist())
    reference_signatures = {
        row["agent_id"]: [str(row[mid]) for mid in selected_menu_ids] for _, row in candidate_actions_df.iterrows()
    }
    test_signatures = {
        row["agent_id"]: [str(row[mid]) for mid in selected_menu_ids if mid in evaluation_actions_df.columns]
        for _, row in evaluation_actions_df.iterrows()
        if row["agent_id"] in set(test_agent_ids)
    }

    domain_registry = registry_df[registry_df["domain"] == domain]
    represented_by_agent = dict(
        zip(domain_registry["agent_id"], domain_registry["represented_family"].astype(str).str.lower() == "true")
    )

    reference_mean_regret = novelty.mean_deployment_regret_by_agent(deployment_bank["agent_ids"], deployment_bank["regret"])
    eval_agent_ids, eval_regret_array = evaluation_deployment_regret_array(evaluation_deployment_regret_df)
    test_actual_mean_regret = novelty.mean_deployment_regret_by_agent(eval_agent_ids, eval_regret_array)

    test_signatures_usable = {a: sig for a, sig in test_signatures.items() if a in test_actual_mean_regret}
    if not test_signatures_usable:
        return {"status": "not_available", "reason": "no test agents have deployment regret data"}

    split_by_agent = dict.fromkeys(test_signatures_usable, "test")
    predictions = novelty.compute_predictions(
        test_signatures_usable, reference_signatures, reference_mean_regret, test_actual_mean_regret,
        domain, split_by_agent, represented_by_agent,
    )
    novelty_records = novelty.compute_novelty_scores(
        test_signatures_usable, reference_signatures, domain, split_by_agent, represented_by_agent,
    )

    is_abstain_all = threshold_payload["status"] == "abstain_all"
    frozen_threshold_value = threshold_payload["threshold"]
    decision_rows = []
    for p in predictions:
        if is_abstain_all:
            decision = "abstain"  # never compared against a null threshold
        else:
            decision = "accept" if p.novelty_score <= frozen_threshold_value else "abstain"
        decision_rows.append({
            "agent_id": p.agent_id, "domain": p.domain, "represented_family": p.represented_family,
            "novelty_score": p.novelty_score, "frozen_threshold": frozen_threshold_value,
            "decision": decision, "predicted_regret": p.predicted_regret, "actual_regret": p.actual_regret,
            "prediction_error": p.prediction_error,
            "signature_free_baseline_prediction": p.signature_free_baseline_prediction,
            "signature_free_baseline_error": p.signature_free_baseline_error,
            "nearest_reference_agent_id": p.nearest_reference_agent_id,
            "nearest_reference_tie_count": p.nearest_reference_tie_count,
            "nearest_reference_tie_ids": "|".join(p.nearest_reference_tie_ids),
        })

    accepted = [r for r in decision_rows if r["decision"] == "accept"]
    num_accepted = len(accepted)
    num_total = len(decision_rows)
    num_abstained = num_total - num_accepted
    accepted_mae = sum(r["prediction_error"] for r in accepted) / num_accepted if num_accepted else None
    overall_mae = sum(r["prediction_error"] for r in decision_rows) / num_total if num_total else None
    accepted_baseline_mae = (
        sum(r["signature_free_baseline_error"] for r in accepted) / num_accepted if num_accepted else None
    )
    overall_baseline_mae = (
        sum(r["signature_free_baseline_error"] for r in decision_rows) / num_total if num_total else None
    )
    family_summary = novelty.family_separation_summary(novelty_records)
    # Real, population-scoped (this coordinate's own final test agents only,
    # never pooled with deployed-algorithm/LLM agents) AUROC/AUPRC for the
    # documented represented-family-vs-outside-family novelty PROXY
    # classification -- replaces the old novelty.auroc_auprc_status stub,
    # which answered a different, still-undefined question ("was this
    # prediction accurate") and was never actually computing this one.
    represented_family_by_agent = {p.agent_id: p.represented_family for p in predictions}
    novelty_by_agent = {p.agent_id: p.novelty_score for p in predictions}
    auroc_status = classification_metrics.compute_family_novelty_classification_report(
        novelty_by_agent, represented_family_by_agent, population="final_test_agents",
    )
    novelty_prediction_error_association = classification_metrics.compute_novelty_prediction_error_association(
        novelty_by_agent, {p.agent_id: p.prediction_error for p in predictions}, population="final_test_agents",
    )

    test_payload = {
        "test_evaluation_id": test_evaluation_id,
        "frozen_threshold_id": frozen_threshold_id,
        "result_id": threshold_payload["result_id"],
        "calibration_analysis_id": threshold_payload["calibration_analysis_id"],
        "test_registry_checksum": test_registry_checksum,
        "test_matrix_checksum": test_matrix_checksum,
        "frozen_threshold": frozen_threshold_value,
        "num_test_agents": num_total,
        "num_accepted": num_accepted,
        "num_abstained": num_abstained,
        "fraction_accepted": num_accepted / num_total if num_total else 0.0,
        "fraction_abstained": num_abstained / num_total if num_total else 0.0,
        "accepted_agent_mae": accepted_mae,
        "overall_prediction_mae": overall_mae,
        # signature-free baseline (Source of Truth Section 7): the
        # reference-library mean deployment regret, predicted for every
        # test agent regardless of signature, and the resulting MAEs --
        # compare against accepted_agent_mae/overall_prediction_mae above
        # (the real, nearest-signature prediction) to see whether the
        # signature actually helps. reference_library_mean_deployment_
        # regret is identical for every prediction in this coordinate (one
        # frozen reference library), so it is read once from the first
        # prediction record rather than recomputed per agent.
        "reference_library_mean_deployment_regret": predictions[0].signature_free_baseline_prediction if predictions else None,
        "accepted_signature_free_baseline_mae": accepted_baseline_mae,
        "overall_signature_free_baseline_mae": overall_baseline_mae,
        "accepted_mae_improvement_over_baseline": (
            (accepted_baseline_mae - accepted_mae) if accepted_baseline_mae is not None and accepted_mae is not None else None
        ),
        "overall_mae_improvement_over_baseline": (
            (overall_baseline_mae - overall_mae) if overall_baseline_mae is not None and overall_mae is not None else None
        ),
        "family_separation_summary": family_summary,
        "auroc_auprc": auroc_status,
        "novelty_prediction_error_association": novelty_prediction_error_association,
        "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    tmp_dir = test_dir.parent / f".tmp-{test_evaluation_id}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    try:
        prediction_rows = [
            {
                **p.__dict__, "deployment_condition": deployment_condition,
                "selected_menu_checksum": selected_menu_checksum,
                "result_id": threshold_payload["result_id"], "calibration_analysis_id": threshold_payload["calibration_analysis_id"],
                "nearest_reference_tie_ids": "|".join(p.nearest_reference_tie_ids),
            }
            for p in predictions
        ]
        pd.DataFrame(prediction_rows, columns=PREDICTION_RECORD_COLUMNS).to_csv(tmp_dir / "test_predictions.csv", index=False)
        pd.DataFrame(decision_rows, columns=TEST_ABSTENTION_DECISIONS_COLUMNS).to_csv(
            tmp_dir / "test_abstention_decisions.csv", index=False
        )
        (tmp_dir / "family_separation_summary.json").write_text(
            json.dumps(family_summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        (tmp_dir / "test_evaluation.json").write_text(
            json.dumps(test_payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(tmp_dir)
        raise

    if already_complete:
        # force_recompute with an existing artifact: test_dir is a leaf
        # (no further stage nests under a test evaluation), but still
        # PROVE the recompute matches rather than trusting the identity
        # match alone -- a genuine mismatch would mean this "content-
        # addressed" identity was not actually deterministic.
        mismatches = content_differs_between_result_dirs(
            tmp_dir, test_dir,
            csv_files=("test_predictions.csv", "test_abstention_decisions.csv"),
            json_files=("family_separation_summary.json", "test_evaluation.json"),
        )
        if not mismatches:
            _promote_live_json_fields(
                tmp_dir / "test_evaluation.json", test_dir / "test_evaluation.json", frozenset({"created_at"}),
            )
        shutil.rmtree(tmp_dir)
        if mismatches:
            raise ValidationError(
                f"recompute produced different test evaluation content for the identical "
                f"test_evaluation_id {test_evaluation_id!r} -- {mismatches[0]}"
            )
        payload = json.loads((test_dir / "test_evaluation.json").read_text(encoding="utf-8"))
        return {"status": "computed", "test_dir": test_dir, "recomputed_this_call": True, "verified_identical": True, **payload}

    test_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.rename(test_dir)
    _update_active_pointer(result_dir, "test_evaluation_id_by_threshold", frozen_threshold_id, test_evaluation_id)

    return {"status": "computed", "test_dir": test_dir, "recomputed_this_call": True, "verified_identical": None, **test_payload}
