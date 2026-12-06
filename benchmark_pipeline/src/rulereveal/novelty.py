"""Novelty/abstention analysis for calibration/test (evaluation) agents.

Historically the matrix producer owned held-out agent prediction (predicted_regret /
actual_regret / prediction_error in the legacy heldout_predictions.csv were
his outputs, imported and never recomputed here). As of the reference /
calibration / test workflow, rulereveal computes its own predictions from
raw matrices the matrix producer supplies (reference agents' own regret, calibration/
test agents' own action signatures and deployment regret) -- see
compute_predictions. heldout_predictions.csv is kept only for backward-
compatible display of old results; it is never required or consulted for a
new calibration/test computation.

This module owns everything the paper defines precisely enough for
rulereveal itself to compute:

1. The confirmed novelty score (see compute_novelty_score) -- a pure
   function of already-known reference/evaluation-agent *actions* on a
   selected menu set.
2. Mean deployment regret per agent, and the tied-nearest-reference
   prediction built from it (see mean_deployment_regret_by_agent,
   compute_predictions).
3. Risk-coverage aggregation (risk_coverage_curve) and the deterministic
   maximum-calibration-MAE threshold rule (select_abstention_threshold_by_
   max_mae) -- sweeping an accept/abstain threshold over already-computed
   novelty scores and prediction errors; this is bookkeeping/aggregation,
   never an unsupported statistical procedure.

For an evaluation (calibration or test) agent h evaluated on selected set S:

    novelty(h, S) = min over reference agents i of
                    Hamming(signature_h(S), signature_i(S)) / |S|

Interpretation: small novelty is an empirical confidence signal that h
resembles the reference library on S; large novelty means the benchmark
may be out of its depth and the abstention mechanism may reject h. This is
not a universal guarantee for an arbitrary outside agent -- the formal
guarantee is limited to the finite reference library (see
docs/J2_DATA_CONTRACT.md and the dashboard's novelty panel warning).

Calibration/test discipline: a threshold must be selected using only
calibration-partition records, then applied unchanged to test-partition
records (never re-derived from test data) -- select_abstention_threshold
and reject_calibration_test_leakage enforce this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rulereveal.schemas import (
    CALIBRATION_SENSITIVITY_TOLERANCES,
    CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    DEFAULT_MAXIMUM_CALIBRATION_MAE,
    MIN_ACCEPTED_CALIBRATION_COUNT,
    SELECTION_RULE_LARGEST_COVERAGE_SUBJECT_TO_MAE,
)
from rulereveal.validation import ValidationError


@dataclass(frozen=True)
class NoveltyRecord:
    """One held-out agent's novelty score for one selection (method/budget)."""

    agent_id: str
    domain: str
    split: str  # "calibration" | "test" -- current reference/calibration/test terminology (see AGENT_REGISTRY_SPLITS)
    represented_family: bool
    novelty_score: float
    nearest_reference_agent_id: str
    nearest_reference_tie_count: int
    selected_menu_count: int
    nearest_reference_tie_ids: tuple[str, ...] = ()  # the FULL tied set, not just the lexicographic winner + a count


def _nearest_reference_ties(
    heldout_signature: list[str], reference_signatures: dict[str, list[str]],
) -> tuple[float, list[str]]:
    """Shared core of the confirmed novelty formula: normalized Hamming
    distance from heldout_signature to every reference signature, and the
    FULL set of reference agent_ids achieving the minimum distance (not
    just one tie-broken winner) -- used both by compute_novelty_score
    (which additionally applies the lexicographic tie-break for display)
    and by compute_predictions (which needs every tied agent to average
    over, per the confirmed prediction rule).

    Raises ValueError if reference_signatures is empty, if any signature's
    length differs from heldout_signature's, or if the selected menu set is
    empty (normalizing by |S|=0 is undefined).
    """
    if not reference_signatures:
        raise ValueError("cannot compute novelty with zero reference agents")
    s = len(heldout_signature)
    if s == 0:
        raise ValueError("cannot compute novelty over an empty selected menu set")
    for agent_id, sig in reference_signatures.items():
        if len(sig) != s:
            raise ValueError(f"reference agent {agent_id!r} signature length {len(sig)} != heldout signature length {s}")

    distances: dict[str, float] = {}
    for agent_id, sig in reference_signatures.items():
        hamming = sum(1 for a, b in zip(heldout_signature, sig) if a != b)
        distances[agent_id] = hamming / s

    best_distance = min(distances.values())
    tied = sorted(agent_id for agent_id, d in distances.items() if d == best_distance)
    return best_distance, tied


def compute_novelty_score(
    heldout_signature: list[str], reference_signatures: dict[str, list[str]],
) -> tuple[float, str, int]:
    """The confirmed novelty score, plus which reference agent(s) achieved it.

    heldout_signature: the held-out agent's chosen action ID per selected
    menu, in a fixed menu order. reference_signatures: {agent_id:
    [action per selected menu, same order]} for every reference agent.

    Returns (novelty_score, nearest_reference_agent_id,
    nearest_reference_tie_count). Ties for "nearest" (multiple reference
    agents achieving the identical minimum Hamming distance) are broken by
    choosing the lexicographically smallest agent_id, but
    nearest_reference_tie_count records how many reference agents tied, so
    that information is never silently discarded.

    Raises ValueError if reference_signatures is empty, if any signature's
    length differs from heldout_signature's, or if the selected menu set is
    empty (normalizing by |S|=0 is undefined).
    """
    best_distance, tied = _nearest_reference_ties(heldout_signature, reference_signatures)
    return best_distance, tied[0], len(tied)


def compute_novelty_scores(
    heldout_actions: dict[str, list[str]], reference_actions: dict[str, list[str]],
    domain: str, split_by_agent: dict[str, str], represented_family_by_agent: dict[str, bool],
) -> list[NoveltyRecord]:
    """Compute one NoveltyRecord per held-out agent against the full
    reference library, for one domain and one specific selection.

    heldout_actions / reference_actions: {agent_id: [action per selected
    menu, same fixed order]}. split_by_agent / represented_family_by_agent:
    per-held-out-agent metadata (from agent_registry.csv); split is
    "calibration" or "test", the current registry terminology.
    """
    records = []
    for agent_id, signature in heldout_actions.items():
        _, tied_ids = _nearest_reference_ties(signature, reference_actions)
        novelty_score, nearest_id, tie_count = compute_novelty_score(signature, reference_actions)
        records.append(
            NoveltyRecord(
                agent_id=agent_id,
                domain=domain,
                split=split_by_agent[agent_id],
                represented_family=represented_family_by_agent[agent_id],
                novelty_score=novelty_score,
                nearest_reference_agent_id=nearest_id,
                nearest_reference_tie_count=tie_count,
                selected_menu_count=len(signature),
                nearest_reference_tie_ids=tuple(tied_ids),
            )
        )
    return records


# --- Risk-coverage aggregation ------------------------------------------------


# Exact, deterministic column-name mapping for the confirmed sensitivity
# tolerances -- never derived by string-formatting a float (0.10 formats as
# "0.1" in Python, which would silently collide with a differently-named
# column), so the CSV column set (schemas.RISK_COVERAGE_COLUMNS) always
# matches exactly.
_ELIGIBLE_TOLERANCE_COLUMN = {
    0.025: "eligible_tolerance_0025",
    0.05: "eligible_tolerance_005",
    0.10: "eligible_tolerance_010",
}


def risk_coverage_curve(
    novelty_by_agent: dict[str, float], prediction_error_by_agent: dict[str, float], thresholds: list[float],
    *, min_accepted_count: int = MIN_ACCEPTED_CALIBRATION_COUNT,
    sensitivity_tolerances: tuple[float, ...] = CALIBRATION_SENSITIVITY_TOLERANCES,
) -> list[dict]:
    """Sweep an accept/abstain threshold: an agent is *accepted* iff its
    novelty_score <= threshold, else *abstained*.

    Pure aggregation over already-computed novelty scores
    (compute_novelty_scores) and already-imported prediction errors
    (the matrix producer's heldout_predictions.csv) -- never predicts anything itself.
    Returns one row per threshold: accepted_count, abstained_count,
    coverage (accepted / total), accepted_percentage/abstained_percentage
    (coverage expressed as 0-100, so a caller/CSV always has both the raw
    count and a percentage, never percentage alone), prediction_risk (mean
    prediction_error among accepted agents, or None if nobody is accepted
    at that threshold -- an empty-acceptance risk is undefined, not zero,
    so callers must treat coverage=0 rows as a missing-risk gap rather
    than plotting a misleading point at (0, 0)), meets_minimum_accepted_count
    (accepted_count >= min_accepted_count, the confirmed abstention rule's
    minimum), and one eligible_tolerance_* boolean per confirmed
    sensitivity tolerance (meets_minimum_accepted_count AND
    prediction_risk <= that tolerance, always False when prediction_risk
    is None) -- see rulereveal.schemas.CALIBRATION_SENSITIVITY_TOLERANCES /
    select_abstention_threshold_by_max_mae for the rule these flags describe.
    """
    agent_ids = sorted(set(novelty_by_agent) & set(prediction_error_by_agent))
    if not agent_ids:
        raise ValueError("no agents have both a novelty_score and a prediction_error to aggregate")
    total = len(agent_ids)

    rows = []
    for threshold in thresholds:
        accepted = [a for a in agent_ids if novelty_by_agent[a] <= threshold]
        accepted_count = len(accepted)
        abstained_count = total - accepted_count
        accepted_errors = [prediction_error_by_agent[a] for a in accepted]
        risk = (sum(accepted_errors) / accepted_count) if accepted else None
        # Standard error of the mean prediction error ACROSS ACCEPTED
        # AGENTS at this threshold -- Work Packet J8's "one standard error
        # across accepted agents", computed from these same observation-
        # level accepted_errors, never inferred from an undocumented
        # confidence interval. None whenever risk itself is None (no
        # accepted agents) or fewer than 2 accepted agents (nothing to
        # vary); 0.0 is reserved for "computed and exactly zero".
        if accepted_count >= 2:
            mean_error = risk
            variance = sum((e - mean_error) ** 2 for e in accepted_errors) / (accepted_count - 1)
            risk_se = (variance ** 0.5) / (accepted_count ** 0.5)
        else:
            risk_se = None
        coverage = accepted_count / total
        meets_minimum = accepted_count >= min_accepted_count
        row = {
            "threshold": threshold,
            "accepted_count": accepted_count,
            "abstained_count": abstained_count,
            "coverage": coverage,
            "accepted_percentage": coverage * 100.0,
            "abstained_percentage": (abstained_count / total) * 100.0,
            "prediction_risk": risk,
            "prediction_risk_se": risk_se,
            "meets_minimum_accepted_count": meets_minimum,
        }
        for tolerance in sensitivity_tolerances:
            key = _ELIGIBLE_TOLERANCE_COLUMN.get(tolerance, f"eligible_tolerance_{tolerance}")
            row[key] = bool(meets_minimum and risk is not None and risk <= tolerance)
        rows.append(row)
    return rows


# --- Mean deployment regret + rulereveal-computed predictions ----------------


def mean_deployment_regret_by_agent(agent_ids: list[str], deployment_regret: np.ndarray) -> dict[str, float]:
    """Row-wise mean regret across ALL menus in one deployment bank, per
    agent.

    This is the confirmed interpretation of "mean deployment regret": a
    deployment bank (matched_deployment or shifted_deployment) has no
    "selected menus" subset the way the candidate bank does -- selection
    only ever happens against the candidate bank -- so an agent's mean
    deployment regret is simply the mean of its regret row over that
    bank's full, fixed menu set. deployment_regret: a 2-D [num_agents,
    num_menus] array from exactly ONE bank (matched OR shifted, never
    combined -- same one-bank-at-a-time discipline as the rest of J2/J6).
    Used for both reference agents (from the already-loaded regret.csv)
    and calibration/test agents (from evaluation_deployment_regret.csv).
    """
    return {agent_id: float(deployment_regret[i, :].mean()) for i, agent_id in enumerate(agent_ids)}


@dataclass(frozen=True)
class PredictionRecord:
    """One calibration/test agent's full prediction record: novelty plus
    rulereveal's own predicted/actual regret and prediction error -- the
    replacement for a legacy heldout_predictions.csv row for this agent.
    """

    agent_id: str
    domain: str
    split: str  # "calibration" | "test"
    represented_family: bool
    novelty_score: float
    nearest_reference_agent_id: str
    nearest_reference_tie_count: int
    predicted_regret: float
    actual_regret: float
    prediction_error: float
    # The signature-free baseline (Source of Truth Section 7): predicting
    # the reference-library mean deployment regret for every evaluated
    # agent, regardless of that agent's own signature -- the null model
    # nearest-signature prediction must be compared against. Computed once
    # per compute_predictions call from the SAME reference_mean_deployment_
    # regret dict already supplied for the real (signature-based)
    # prediction, so it is always defined over the identical reference
    # population/priors, never a separately chosen set of agents.
    signature_free_baseline_prediction: float = 0.0
    signature_free_baseline_error: float = 0.0
    nearest_reference_tie_ids: tuple[str, ...] = ()  # the FULL tied set, not just the lexicographic winner + a count


def reference_library_mean_deployment_regret(reference_mean_deployment_regret: dict[str, float]) -> float:
    """The signature-free baseline prediction: the unweighted mean, over
    every reference agent in the library, of that agent's own mean
    deployment regret (reference_mean_deployment_regret, as already
    computed by mean_deployment_regret_by_agent for the SAME deployment
    bank the real prediction is being scored against). Uniform reference
    priors are the primary experiment's confirmed default (Source of Truth
    Section 6), so an unweighted mean over the full reference library is
    the correct "signature-free" (no per-agent nearest-neighbor lookup)
    counterpart to the real, signature-based prediction -- not a new,
    separately invented formula.
    """
    if not reference_mean_deployment_regret:
        raise ValueError("cannot compute a reference-library mean over zero reference agents")
    return sum(reference_mean_deployment_regret.values()) / len(reference_mean_deployment_regret)


def compute_predictions(
    evaluation_signatures: dict[str, list[str]],
    reference_signatures: dict[str, list[str]],
    reference_mean_deployment_regret: dict[str, float],
    evaluation_actual_mean_deployment_regret: dict[str, float],
    domain: str,
    split_by_agent: dict[str, str],
    represented_family_by_agent: dict[str, bool],
) -> list[PredictionRecord]:
    """Compute one PredictionRecord per calibration/test agent.

    For each agent: novelty + the FULL tied-nearest-reference set via
    _nearest_reference_ties (not just the single lexicographically-
    smallest winner compute_novelty_score reports for display).
    predicted_regret is the mean of the TIED nearest references' own
    mean_deployment_regret (averaging over every tied agent, per the
    confirmed prediction rule -- never just one arbitrarily tie-broken
    agent). actual_regret comes from evaluation_actual_mean_deployment_
    regret[agent_id] (already computed by mean_deployment_regret_by_agent
    from that agent's own evaluation_deployment_regret.csv row).
    prediction_error = abs(predicted_regret - actual_regret).
    signature_free_baseline_prediction/_error are the same reference-
    library-mean null-model baseline for every agent in this call (see
    reference_library_mean_deployment_regret), never fabricated or copied
    from an older bundle.

    Never reads or touches heldout_predictions.csv -- this is rulereveal's
    own prediction algorithm, computed entirely from raw matrices.
    """
    baseline_prediction = reference_library_mean_deployment_regret(reference_mean_deployment_regret)
    records = []
    for agent_id, signature in evaluation_signatures.items():
        _, tied_ids = _nearest_reference_ties(signature, reference_signatures)
        novelty_score, nearest_id, tie_count = compute_novelty_score(signature, reference_signatures)
        predicted_regret = sum(reference_mean_deployment_regret[i] for i in tied_ids) / len(tied_ids)
        actual_regret = evaluation_actual_mean_deployment_regret[agent_id]
        records.append(
            PredictionRecord(
                agent_id=agent_id,
                domain=domain,
                split=split_by_agent[agent_id],
                represented_family=represented_family_by_agent[agent_id],
                novelty_score=novelty_score,
                nearest_reference_agent_id=nearest_id,
                nearest_reference_tie_count=tie_count,
                predicted_regret=predicted_regret,
                actual_regret=actual_regret,
                prediction_error=abs(predicted_regret - actual_regret),
                signature_free_baseline_prediction=baseline_prediction,
                signature_free_baseline_error=abs(actual_regret - baseline_prediction),
                nearest_reference_tie_ids=tuple(tied_ids),
            )
        )
    return records


# --- Calibration threshold selection (rulereveal's own benchmark methodology,
# never the matrix producer's per-agent prediction algorithm) -----------------------------


def select_abstention_threshold(
    calibration_novelty: dict[str, float], calibration_prediction_error: dict[str, float],
    target_risk: float, threshold_grid: list[float] | None = None,
) -> tuple[float, str]:
    """Select an abstention threshold using ONLY calibration-partition data.

    Default objective ("max_coverage_at_target_risk"): the largest
    threshold (maximum coverage) whose prediction_risk on the calibration
    split is defined and <= target_risk. A threshold that accepts zero
    agents has an undefined (None) risk and can never be feasible under
    this objective. If no threshold in the grid satisfies that, the
    smallest grid threshold is returned as a conservative fallback.

    threshold_grid defaults to the sorted unique calibration novelty
    scores (every threshold that could possibly change who is accepted).

    Returns (threshold_value, threshold_objective). The caller is
    responsible for recording threshold_source="calibration" alongside
    this -- this function never touches test-partition data, by
    construction (its only inputs are the calibration_* arguments).
    """
    grid = threshold_grid if threshold_grid is not None else sorted(set(calibration_novelty.values()))
    if not grid:
        raise ValueError("cannot select a threshold from an empty calibration set")

    curve = risk_coverage_curve(calibration_novelty, calibration_prediction_error, grid)
    feasible = [row for row in curve if row["prediction_risk"] is not None and row["prediction_risk"] <= target_risk]
    if not feasible:
        return grid[0], "max_coverage_at_target_risk"
    best = max(feasible, key=lambda row: row["coverage"])
    return best["threshold"], "max_coverage_at_target_risk"


def select_abstention_threshold_by_max_mae(
    calibration_novelty: dict[str, float],
    calibration_actual_regret: dict[str, float],
    calibration_predicted_regret: dict[str, float],
    maximum_calibration_mae: float = DEFAULT_MAXIMUM_CALIBRATION_MAE,
    threshold_grid: list[float] | None = None,
    min_accepted_count: int = MIN_ACCEPTED_CALIBRATION_COUNT,
) -> dict:
    """The confirmed, deterministic threshold-selection rule (Professor
    the senior author): tau* = max{tau : accepted calibration MAE <= maximum_calibration_mae
    and accepted_count(tau) >= min_accepted_count}.

    threshold_grid defaults to every observed calibration novelty value
    plus the two boundary values 0.0 (abstain-all) and 1.0 (accept-all),
    so both extremes are always representable even if not themselves
    observed. coverage = fraction of calibration agents accepted; risk =
    mean absolute prediction error among accepted agents (via
    risk_coverage_curve, reused unchanged). A threshold whose accepted
    count is below min_accepted_count (default MIN_ACCEPTED_CALIBRATION_
    COUNT = 10 -- exactly 9 accepted is ineligible) is explicitly excluded
    from the feasible set (never treated as "feasible" merely because
    risk_coverage_curve reports 0.0 risk for an empty/tiny acceptance) --
    this is what makes abstain-all a deliberate fallback, never an
    accidental winner of the coverage sort.

    Tie-break, in order: greatest coverage, then lowest calibration MAE,
    then smallest threshold (the conservative deterministic tie-break) --
    in practice, selecting the largest eligible observed threshold already
    determines the operating point.

    If no threshold satisfies both conditions: returns status="abstain_all"
    with threshold=None (never 0.0 or the smallest grid value -- a
    novelty-zero agent must never be spuriously accepted by an
    "abstain-all" threshold) and a human-readable reason.

    status is "threshold_found" (a usable, nonempty accepted set exists)
    or "abstain_all" -- this is the ALGORITHM's own vocabulary, describing
    only what the selection rule found. It never says "frozen": that word
    is reserved exclusively for rulereveal.j6.freeze_threshold's own
    output artifact, produced only by an explicit user action. Confusing
    the two was a historical bug (a pre-freeze "suggested" threshold
    displaying status "frozen"); callers building a frozen artifact should
    map "threshold_found" -> "frozen" themselves at that one point, never
    propagate this function's own status string as if it already meant
    that a freeze happened.

    Never touches test-partition data, by construction (only
    calibration_* arguments exist).
    """
    prediction_error = {
        agent_id: abs(calibration_predicted_regret[agent_id] - calibration_actual_regret[agent_id])
        for agent_id in calibration_novelty
    }
    grid = sorted(set(threshold_grid) if threshold_grid is not None else set(calibration_novelty.values()) | {0.0, 1.0})
    if not grid:
        raise ValueError("cannot select a threshold from an empty calibration set")

    curve = risk_coverage_curve(calibration_novelty, prediction_error, grid, min_accepted_count=min_accepted_count)
    feasible = [
        row for row in curve
        if row["accepted_count"] >= min_accepted_count
        and row["prediction_risk"] is not None
        and row["prediction_risk"] <= maximum_calibration_mae
    ]

    if not feasible:
        return {
            "status": "abstain_all",
            "threshold": None,
            "selection_rule": SELECTION_RULE_LARGEST_COVERAGE_SUBJECT_TO_MAE,
            "maximum_calibration_mae": maximum_calibration_mae,
            "minimum_accepted_count": min_accepted_count,
            "calibration_coverage": 0.0,
            "calibration_accepted_mae": None,
            "num_accepted": 0,
            "num_abstained": len(calibration_novelty),
            "reason": (
                f"no observed threshold keeps calibration MAE <= {maximum_calibration_mae} "
                f"among an accepted set of at least {min_accepted_count} agents"
            ),
        }

    best = min(feasible, key=lambda row: (-row["coverage"], row["prediction_risk"], row["threshold"]))
    return {
        "status": "threshold_found",
        "threshold": best["threshold"],
        "selection_rule": SELECTION_RULE_LARGEST_COVERAGE_SUBJECT_TO_MAE,
        "maximum_calibration_mae": maximum_calibration_mae,
        "minimum_accepted_count": min_accepted_count,
        "calibration_coverage": best["coverage"],
        "calibration_accepted_mae": best["prediction_risk"],
        "num_accepted": best["accepted_count"],
        "num_abstained": best["abstained_count"],
    }


def compute_threshold_sensitivity(
    calibration_novelty: dict[str, float],
    calibration_actual_regret: dict[str, float],
    calibration_predicted_regret: dict[str, float],
    tolerances: tuple[float, ...] = CALIBRATION_SENSITIVITY_TOLERANCES,
    threshold_grid: list[float] | None = None,
    min_accepted_count: int = MIN_ACCEPTED_CALIBRATION_COUNT,
) -> list[dict]:
    """Threshold sensitivity across the confirmed MAE tolerances (0.025,
    0.05, 0.10 by default -- see CALIBRATION_SENSITIVITY_TOLERANCES),
    applying the SAME min_accepted_count requirement at every tolerance.

    One row per tolerance: tolerance, is_primary (tolerance ==
    CONFIRMED_CALIBRATION_MAE_TOLERANCE -- only this row may ever be
    frozen for test evaluation), selected threshold or None,
    status ("threshold_found" | "abstain_all"), accepted_count,
    abstained_count, accepted_percentage, abstained_percentage,
    accepted_calibration_mae, minimum_accepted_count,
    total_calibration_count. Never inspects test-partition data, by
    construction (only calibration_* arguments exist) -- reuses
    select_abstention_threshold_by_max_mae unchanged for each tolerance,
    so sensitivity and the primary selection can never silently disagree
    on methodology.
    """
    total = len(calibration_novelty)
    rows = []
    for tolerance in tolerances:
        result = select_abstention_threshold_by_max_mae(
            calibration_novelty, calibration_actual_regret, calibration_predicted_regret,
            maximum_calibration_mae=tolerance, threshold_grid=threshold_grid, min_accepted_count=min_accepted_count,
        )
        accepted_count = result["num_accepted"]
        abstained_count = result["num_abstained"]
        rows.append({
            "tolerance": tolerance,
            "is_primary": tolerance == CONFIRMED_CALIBRATION_MAE_TOLERANCE,
            "status": result["status"],
            "threshold": result["threshold"],
            "accepted_count": accepted_count,
            "abstained_count": abstained_count,
            "accepted_percentage": (accepted_count / total * 100.0) if total else 0.0,
            "abstained_percentage": (abstained_count / total * 100.0) if total else 0.0,
            "accepted_calibration_mae": result["calibration_accepted_mae"],
            "minimum_accepted_count": min_accepted_count,
            "total_calibration_count": total,
        })
    return rows


def reject_calibration_test_leakage(threshold_source: str) -> None:
    """Enforce that a reported test-partition result's threshold came from
    calibration, never re-derived from test data. Raises ValidationError
    otherwise. This is a metadata check, not a statistical one -- callers
    must actually compute the threshold via select_abstention_threshold
    (calibration-only inputs) for this check to mean anything.
    """
    if threshold_source != "calibration":
        raise ValidationError(
            f"threshold_source must be 'calibration' for any reported test-partition result, got {threshold_source!r} "
            "-- a threshold must never be selected using test-partition data"
        )


def family_separation_summary(records: list[NoveltyRecord]) -> dict:
    """Diagnostic summary of novelty separation between represented-family
    and outside-family held-out agents -- not a guarantee, just a
    descriptive statistic (mean novelty per group, group sizes, and the
    difference of means) for the dashboard's novelty panel.
    """
    represented = [r.novelty_score for r in records if r.represented_family]
    outside = [r.novelty_score for r in records if not r.represented_family]
    mean_represented = sum(represented) / len(represented) if represented else None
    mean_outside = sum(outside) / len(outside) if outside else None
    return {
        "represented_family_count": len(represented),
        "outside_family_count": len(outside),
        "represented_family_mean_novelty": mean_represented,
        "outside_family_mean_novelty": mean_outside,
        "mean_novelty_difference": (
            mean_outside - mean_represented if mean_represented is not None and mean_outside is not None else None
        ),
    }
