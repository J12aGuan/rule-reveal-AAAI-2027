"""Cross-regime ("wrong-weight") evaluation: how much residual deployment
ambiguity is left when a suite selected under one deployment regime's
pair weights is evaluated against the OTHER regime's target weights.

This is a genuinely new computation -- the existing pipeline (rulereveal.
j6/j3) only ever evaluates a selected suite under the SAME regime's
weights it was selected with. Reuses every underlying primitive
unchanged: rulereveal.metrics.weighted_coverage_of_bitset/
total_positive_weight/normalize_weighted_coverage for the coverage math,
and candidate-bank coverage bitsets (rulereveal.j2.build_menu_coverage)
that are already regime-independent (built from candidate actions only,
never from a deployment bank), so no new low-level math is introduced --
only the cross-evaluation orchestration.

Consumed by both 02_main_results (Figure 1 panel c / wrong-regime penalty
ratios, a primary result per the paper) and 03_robustness (the fuller
per-domain/per-distance-type wrong-regime tables) -- the SAME function,
never two separate implementations, so the two bundles can never disagree
about this analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rulereveal.metrics import normalize_weighted_coverage, total_positive_weight, weighted_coverage_of_bitset

# The ONE persisted cross-regime artifact. Both 02_main_results and
# 03_robustness read this exact file rather than each recomputing, so the
# two bundles can never publish disagreeing wrong-regime numbers. Written
# once by the explicit build action (rulereveal.demo_bundle_export.
# build_demo_robustness_files); every download only ever reads it.
#
# Track-aware naming (Official vs Demo): the Demo track keeps its
# historical "_demo" suffix (CANONICAL_CROSS_REGIME_FILENAME, unchanged --
# every existing Demo-path caller/test keeps working without modification).
# The Official track uses the clean, unsuffixed name
# (CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL) -- Official artifacts are real
# paper-eligible evidence and must never look like Demo/rehearsal output.
# cross_regime_filename() is the single place that resolves which name a
# given track uses; every reader/writer for the Official track must go
# through it rather than hard-coding either literal.
CANONICAL_CROSS_REGIME_FILENAME = "cross_regime_demo.json"
CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL = "cross_regime.json"


def cross_regime_filename(*, official: bool = False) -> str:
    """The canonical cross-regime artifact's filename for one track.

    official=False (default) preserves the historical Demo-track name, so
    every pre-existing caller that never passed `official` keeps reading/
    writing CANONICAL_CROSS_REGIME_FILENAME unchanged.
    """
    return CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL if official else CANONICAL_CROSS_REGIME_FILENAME

# The four correct/wrong-regime source evaluations every consumer needs to
# derive a penalty. A file missing any of them is unusable, not "present".
CROSS_REGIME_REQUIRED_FIELDS: tuple[str, ...] = (
    "matched_suite_under_matched_weights",
    "matched_suite_under_shifted_weights",
    "shifted_suite_under_shifted_weights",
    "shifted_suite_under_matched_weights",
)


def load_canonical_cross_regime(analysis_dir: Path, *, official: bool = False) -> tuple[dict | None, str]:
    """Read the canonical persisted cross-regime artifact from a built
    analysis directory.

    official=False (default, unchanged from every pre-existing caller)
    reads the Demo track's historical cross_regime_demo.json; official=True
    reads the Official track's clean cross_regime.json (see
    cross_regime_filename). Both tracks share this exact loader/validation
    logic -- only the filename varies by track.

    Returns (payload, reason). payload is None when the artifact is absent,
    unreadable, or missing any required correct/wrong-regime source value;
    reason then explains which. NEVER computes anything -- a caller that
    finds None must trigger the explicit build action, never silently
    recompute during a readiness check or a download.
    """
    filename = cross_regime_filename(official=official)
    path = Path(analysis_dir) / filename
    if not path.is_file():
        return None, f"{filename} has not been built yet"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"{filename} could not be read as JSON ({exc.__class__.__name__})"
    if not isinstance(payload, dict):
        return None, f"{filename} is not a cross-regime object"
    missing = [f for f in CROSS_REGIME_REQUIRED_FIELDS if payload.get(f) is None]
    if missing:
        return None, f"{filename} is missing required field(s): {', '.join(missing)}"
    return payload, ""


def cross_regime_identity_mismatches(
    payload: dict, *, run_id: str, full_config_hash: str | None, matrix_bundle_id: str | None,
) -> list[str]:
    """Identity binding check: the saved artifact must belong to exactly the
    run, configuration, and Core matrix bundle the consuming bundle is being
    built for. Readiness is derived from this, never assumed."""
    mismatches: list[str] = []
    if payload.get("run_id") != run_id:
        mismatches.append(f"cross-regime artifact belongs to run {payload.get('run_id')!r}, not {run_id!r}")
    if full_config_hash is not None and payload.get("full_config_hash") != full_config_hash:
        mismatches.append("cross-regime artifact was built against a different configuration hash")
    if matrix_bundle_id is not None and payload.get("matrix_bundle_id") != matrix_bundle_id:
        mismatches.append(
            f"cross-regime artifact was built against Core bundle {payload.get('matrix_bundle_id')!r}, "
            f"not the currently published {matrix_bundle_id!r}"
        )
    return mismatches


@dataclass(frozen=True)
class SuiteEvaluation:
    weighted_pair_coverage: float
    normalized_weighted_coverage: float
    residual_weighted_ambiguity: float
    total_positive_weight: float


def evaluate_suite_under_weights(coverage: list[int], weights: list[float], suite_menu_indices: list[int]) -> SuiteEvaluation:
    """Evaluate an ALREADY-SELECTED suite (a list of candidate-bank menu
    indices, chosen under some regime -- possibly a different one than
    `weights` belongs to) against `weights`. Pure function: never
    recomputes selection, only coverage/ambiguity under a given weight
    vector.
    """
    union = 0
    for idx in suite_menu_indices:
        union |= coverage[idx]
    wpc = weighted_coverage_of_bitset(union, weights)
    total_positive = total_positive_weight(weights)
    return SuiteEvaluation(
        weighted_pair_coverage=wpc,
        normalized_weighted_coverage=normalize_weighted_coverage(wpc, total_positive),
        residual_weighted_ambiguity=total_positive - wpc,
        total_positive_weight=total_positive,
    )


def wrong_regime_penalty_ratio(residual_wrong_regime_suite: float, residual_correct_regime_suite: float) -> float:
    """residual ambiguity of the WRONG-regime-selected suite (under the
    target regime's weights) divided by the residual ambiguity of the
    suite actually selected FOR that target regime (also under its own
    weights). By construction this ratio is always >= 1 (a suite chosen
    to minimize residual ambiguity under the target regime can never be
    beaten by a suite optimized for a different regime) except for
    floating-point noise at exact equality.

    Returns 1.0 if both residuals are ~0 (both suites achieve full
    coverage -- no penalty to report), or +inf if the correct-regime
    suite achieves ~0 residual but the wrong-regime suite does not
    (an unbounded relative penalty).
    """
    if abs(residual_correct_regime_suite) < 1e-12:
        return 1.0 if abs(residual_wrong_regime_suite) < 1e-12 else float("inf")
    return residual_wrong_regime_suite / residual_correct_regime_suite


def selected_menu_overlap_jaccard(suite_a_menu_ids: list[str], suite_b_menu_ids: list[str]) -> float:
    """Jaccard overlap between two selected-menu ID sets. 0.0 if both are empty."""
    a, b = set(suite_a_menu_ids), set(suite_b_menu_ids)
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def standard_stress_composition(suite_menu_ids: list[str], candidate_condition_by_menu_id: dict[str, str]) -> dict[str, int]:
    """Count of standard vs. stress candidate menus in a selected suite
    (menus.csv's own candidate_condition column) -- an "unknown" bucket
    absorbs any menu_id this map doesn't recognize rather than raising,
    since this is a descriptive breakdown, not a validity check.
    """
    counts = {"standard": 0, "stress": 0, "unknown": 0}
    for menu_id in suite_menu_ids:
        cond = candidate_condition_by_menu_id.get(menu_id, "unknown")
        counts[cond] = counts.get(cond, 0) + 1
    return counts


def evaluate_cross_regime(
    *,
    domain: str,
    distance_type: str,
    budget: int,
    coverage: list[int],
    matched_weights: list[float],
    shifted_weights: list[float],
    matched_suite_menu_indices: list[int],
    matched_suite_menu_ids: list[str],
    shifted_suite_menu_indices: list[int],
    shifted_suite_menu_ids: list[str],
    candidate_condition_by_menu_id: dict[str, str],
) -> dict:
    """Full cross-regime analysis for one (domain, distance_type, budget)
    primary-grid coordinate pair: cross-evaluates the matched-selected and
    shifted-selected suites under each other's target weights, and reports
    the wrong-regime penalty ratios, selected-menu overlap, and standard/
    stress composition the paper-deliverable spec requires.
    """
    matched_under_matched = evaluate_suite_under_weights(coverage, matched_weights, matched_suite_menu_indices)
    matched_under_shifted = evaluate_suite_under_weights(coverage, shifted_weights, matched_suite_menu_indices)
    shifted_under_shifted = evaluate_suite_under_weights(coverage, shifted_weights, shifted_suite_menu_indices)
    shifted_under_matched = evaluate_suite_under_weights(coverage, matched_weights, shifted_suite_menu_indices)

    return {
        "domain": domain,
        "distance_type": distance_type,
        "budget": budget,
        "matched_suite_menu_ids": matched_suite_menu_ids,
        "shifted_suite_menu_ids": shifted_suite_menu_ids,
        "matched_suite_under_matched_weights": matched_under_matched,
        "matched_suite_under_shifted_weights": matched_under_shifted,
        "shifted_suite_under_shifted_weights": shifted_under_shifted,
        "shifted_suite_under_matched_weights": shifted_under_matched,
        # "Wrong-regime penalty" (Figure 1c): residual ambiguity of
        # selecting under the WRONG regime, evaluated against a given
        # target, relative to the suite actually optimized for that target.
        "wrong_regime_penalty_ratio_shifted_target": wrong_regime_penalty_ratio(
            matched_under_shifted.residual_weighted_ambiguity, shifted_under_shifted.residual_weighted_ambiguity,
        ),
        "wrong_regime_penalty_ratio_matched_target": wrong_regime_penalty_ratio(
            shifted_under_matched.residual_weighted_ambiguity, matched_under_matched.residual_weighted_ambiguity,
        ),
        "selected_menu_overlap_jaccard": selected_menu_overlap_jaccard(matched_suite_menu_ids, shifted_suite_menu_ids),
        "matched_suite_standard_stress_composition": standard_stress_composition(matched_suite_menu_ids, candidate_condition_by_menu_id),
        "shifted_suite_standard_stress_composition": standard_stress_composition(shifted_suite_menu_ids, candidate_condition_by_menu_id),
    }
