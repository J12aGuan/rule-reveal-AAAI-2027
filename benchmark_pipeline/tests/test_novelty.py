"""Tests for rulereveal.novelty: the confirmed novelty-score formula,
risk-coverage aggregation, and calibration/test threshold discipline.
"""

from __future__ import annotations

import pytest

import numpy as np

from rulereveal.novelty import (
    NoveltyRecord,
    compute_novelty_score,
    compute_novelty_scores,
    compute_predictions,
    compute_threshold_sensitivity,
    family_separation_summary,
    mean_deployment_regret_by_agent,
    reference_library_mean_deployment_regret,
    reject_calibration_test_leakage,
    risk_coverage_curve,
    select_abstention_threshold,
    select_abstention_threshold_by_max_mae,
)
from rulereveal.schemas import (
    CALIBRATION_SENSITIVITY_TOLERANCES,
    CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    DEFAULT_MAXIMUM_CALIBRATION_MAE,
    MIN_ACCEPTED_CALIBRATION_COUNT,
)
from rulereveal.validation import ValidationError


# --- compute_novelty_score ---------------------------------------------------


def test_novelty_identical_to_one_reference_is_zero():
    heldout = ["A", "B", "A", "B"]
    refs = {"REF-1": ["A", "B", "A", "B"], "REF-2": ["B", "B", "B", "B"]}
    score, nearest, ties = compute_novelty_score(heldout, refs)
    assert score == 0.0
    assert nearest == "REF-1"
    assert ties == 1


def test_novelty_two_mismatches_among_eight_menus_is_quarter():
    # The example from the spec: 2 mismatches / 8 menus = 0.25.
    heldout = ["A"] * 8
    reference = ["A"] * 6 + ["B"] * 2  # 2 mismatches
    score, nearest, ties = compute_novelty_score(heldout, {"REF-1": reference})
    assert score == pytest.approx(0.25)


def test_novelty_takes_minimum_over_all_references():
    heldout = ["A", "A", "A"]
    refs = {
        "FAR": ["B", "B", "B"],  # distance 1.0
        "CLOSE": ["A", "A", "B"],  # distance 1/3
        "MEDIUM": ["A", "B", "B"],  # distance 2/3
    }
    score, nearest, ties = compute_novelty_score(heldout, refs)
    assert score == pytest.approx(1 / 3)
    assert nearest == "CLOSE"


def test_novelty_ties_broken_by_smallest_agent_id_and_tie_count_recorded():
    heldout = ["A", "A"]
    refs = {"ZEBRA": ["A", "B"], "ALPHA": ["A", "B"], "OMEGA": ["B", "B"]}
    score, nearest, ties = compute_novelty_score(heldout, refs)
    assert nearest == "ALPHA"  # lexicographically smallest among the tied
    assert ties == 2


def test_novelty_maximum_is_one_when_fully_disagreeing_with_every_reference():
    heldout = ["A", "A", "A"]
    refs = {"REF-1": ["B", "B", "B"], "REF-2": ["B", "B", "B"]}
    score, _, _ = compute_novelty_score(heldout, refs)
    assert score == 1.0


def test_novelty_empty_reference_signatures_raises():
    with pytest.raises(ValueError, match="zero reference agents"):
        compute_novelty_score(["A"], {})


def test_novelty_empty_selected_menu_set_raises():
    with pytest.raises(ValueError, match="empty selected menu set"):
        compute_novelty_score([], {"REF-1": []})


def test_novelty_mismatched_signature_length_raises():
    with pytest.raises(ValueError, match="signature length"):
        compute_novelty_score(["A", "B"], {"REF-1": ["A"]})


# --- compute_novelty_scores ---------------------------------------------------


def test_compute_novelty_scores_produces_one_record_per_heldout_agent():
    heldout = {"H1": ["A", "A"], "H2": ["B", "B"]}
    reference = {"R1": ["A", "A"], "R2": ["A", "B"]}
    records = compute_novelty_scores(
        heldout, reference, domain="subset",
        split_by_agent={"H1": "calibration", "H2": "test"},
        represented_family_by_agent={"H1": True, "H2": False},
    )
    assert len(records) == 2
    by_agent = {r.agent_id: r for r in records}
    assert by_agent["H1"].novelty_score == 0.0
    assert by_agent["H1"].split == "calibration"
    assert by_agent["H2"].represented_family is False
    assert by_agent["H1"].selected_menu_count == 2


# --- risk_coverage_curve -------------------------------------------------------


def test_risk_coverage_curve_basic():
    novelty = {"A": 0.0, "B": 0.5, "C": 1.0}
    error = {"A": 0.1, "B": 0.4, "C": 0.9}
    rows = risk_coverage_curve(novelty, error, thresholds=[0.0, 0.5, 1.0])
    by_threshold = {r["threshold"]: r for r in rows}
    assert by_threshold[0.0]["accepted_count"] == 1
    assert by_threshold[0.0]["coverage"] == pytest.approx(1 / 3)
    assert by_threshold[0.0]["prediction_risk"] == pytest.approx(0.1)
    assert by_threshold[1.0]["accepted_count"] == 3
    assert by_threshold[1.0]["coverage"] == pytest.approx(1.0)


def test_risk_coverage_curve_zero_accepted_has_undefined_not_zero_risk():
    """Zero accepted agents means the mean prediction error is undefined,
    not 0.0 -- a caller must never plot a false zero-risk point at
    coverage=0."""
    novelty = {"A": 0.5}
    error = {"A": 0.9}
    rows = risk_coverage_curve(novelty, error, thresholds=[0.0])
    assert rows[0]["accepted_count"] == 0
    assert rows[0]["coverage"] == 0.0
    assert rows[0]["prediction_risk"] is None


def test_risk_coverage_curve_true_zero_error_with_accepted_agents_stays_numeric_zero():
    """A genuinely zero MAE among at least one accepted agent must remain
    numeric 0.0, never conflated with the undefined (None) zero-accepted
    case."""
    novelty = {"A": 0.1, "B": 0.2}
    error = {"A": 0.0, "B": 0.0}
    rows = risk_coverage_curve(novelty, error, thresholds=[1.0])
    assert rows[0]["accepted_count"] == 2
    assert rows[0]["prediction_risk"] == 0.0


def test_risk_coverage_curve_monotonic_coverage_in_threshold():
    novelty = {f"A{i}": i / 10 for i in range(11)}
    error = {f"A{i}": 0.1 for i in range(11)}
    rows = risk_coverage_curve(novelty, error, thresholds=[0.0, 0.3, 0.6, 1.0])
    coverages = [r["coverage"] for r in rows]
    assert coverages == sorted(coverages)


def test_risk_coverage_curve_requires_overlapping_agents():
    with pytest.raises(ValueError, match="no agents"):
        risk_coverage_curve({"A": 0.1}, {"B": 0.2}, thresholds=[0.5])


# --- select_abstention_threshold + calibration/test discipline -----------------


def test_select_abstention_threshold_maximizes_coverage_within_target_risk():
    novelty = {"A": 0.0, "B": 0.2, "C": 0.5, "D": 0.9}
    error = {"A": 0.0, "B": 0.05, "C": 0.5, "D": 0.9}
    threshold, objective = select_abstention_threshold(novelty, error, target_risk=0.1)
    # Accepting {A, B} (threshold=0.2) gives mean risk 0.025 <= 0.1; accepting
    # {A, B, C} (threshold=0.5) gives mean risk ~0.183 > 0.1 -- so 0.2 is the max feasible.
    assert threshold == pytest.approx(0.2)
    assert objective == "max_coverage_at_target_risk"


def test_select_abstention_threshold_falls_back_to_smallest_grid_value_if_infeasible():
    novelty = {"A": 0.0, "B": 0.5}
    error = {"A": 0.9, "B": 0.9}
    threshold, _ = select_abstention_threshold(novelty, error, target_risk=-1.0)  # impossible to satisfy
    assert threshold == 0.0


def test_select_abstention_threshold_empty_calibration_raises():
    with pytest.raises(ValueError, match="empty calibration set"):
        select_abstention_threshold({}, {}, target_risk=0.1)


def test_select_abstention_threshold_only_uses_calibration_arguments():
    # Sanity: the function signature only accepts calibration_* data --
    # there is no way to pass test data in, by construction.
    import inspect

    sig = inspect.signature(select_abstention_threshold)
    assert list(sig.parameters)[:2] == ["calibration_novelty", "calibration_prediction_error"]


def test_reject_calibration_test_leakage_accepts_calibration_source():
    reject_calibration_test_leakage("calibration")  # no raise


def test_reject_calibration_test_leakage_rejects_test_source():
    with pytest.raises(ValidationError, match="must be 'calibration'"):
        reject_calibration_test_leakage("test")


def test_reject_calibration_test_leakage_rejects_arbitrary_source():
    with pytest.raises(ValidationError):
        reject_calibration_test_leakage("bogus")


# --- family_separation_summary --------------------------------------------------


def test_family_separation_summary_computes_group_means():
    records = [
        NoveltyRecord("H1", "subset", "test", True, 0.1, "R1", 1, 5),
        NoveltyRecord("H2", "subset", "test", True, 0.3, "R1", 1, 5),
        NoveltyRecord("H3", "subset", "test", False, 0.8, "R1", 1, 5),
        NoveltyRecord("H4", "subset", "test", False, 0.6, "R1", 1, 5),
    ]
    summary = family_separation_summary(records)
    assert summary["represented_family_count"] == 2
    assert summary["outside_family_count"] == 2
    assert summary["represented_family_mean_novelty"] == pytest.approx(0.2)
    assert summary["outside_family_mean_novelty"] == pytest.approx(0.7)
    assert summary["mean_novelty_difference"] == pytest.approx(0.5)


def test_family_separation_summary_handles_missing_group():
    records = [NoveltyRecord("H1", "subset", "test", True, 0.1, "R1", 1, 5)]
    summary = family_separation_summary(records)
    assert summary["outside_family_count"] == 0
    assert summary["outside_family_mean_novelty"] is None
    assert summary["mean_novelty_difference"] is None


# --- mean_deployment_regret_by_agent -------------------------------------------


def test_mean_deployment_regret_by_agent_is_row_wise_mean():
    regret = np.array([[0.0, 0.2, 0.4], [1.0, 1.0, 1.0]])
    result = mean_deployment_regret_by_agent(["A", "B"], regret)
    assert result["A"] == pytest.approx(0.2)
    assert result["B"] == pytest.approx(1.0)


# --- compute_predictions --------------------------------------------------------


def test_compute_predictions_averages_over_full_tied_reference_set():
    # Two references tie for nearest (distance 0 vs H1); their mean
    # deployment regrets are 0.2 and 0.4 -- predicted_regret must be the
    # average of BOTH tied agents (0.3), not just one arbitrarily chosen.
    evaluation_signatures = {"CAL-1": ["A", "A"]}
    reference_signatures = {"REF-1": ["A", "A"], "REF-2": ["A", "A"], "REF-3": ["B", "B"]}
    reference_mean_regret = {"REF-1": 0.2, "REF-2": 0.4, "REF-3": 0.9}
    actual_regret = {"CAL-1": 0.35}
    records = compute_predictions(
        evaluation_signatures, reference_signatures, reference_mean_regret, actual_regret,
        domain="subset", split_by_agent={"CAL-1": "calibration"}, represented_family_by_agent={"CAL-1": True},
    )
    assert len(records) == 1
    record = records[0]
    assert record.nearest_reference_tie_count == 2
    assert record.predicted_regret == pytest.approx(0.3)
    assert record.actual_regret == pytest.approx(0.35)
    assert record.prediction_error == pytest.approx(0.05)
    assert record.split == "calibration"


# --- select_abstention_threshold_by_max_mae -------------------------------------


def test_select_abstention_threshold_by_max_mae_picks_largest_coverage_within_limit():
    novelty = {"A": 0.0, "B": 0.2, "C": 0.5, "D": 0.9}
    predicted = {"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.1}
    actual = {"A": 0.1, "B": 0.15, "C": 0.6, "D": 0.9}  # errors: 0, 0.05, 0.5, 0.8
    # min_accepted_count=1: this toy 4-agent calibration set is far below the
    # confirmed MIN_ACCEPTED_CALIBRATION_COUNT=10 -- exercising the coverage/
    # MAE selection logic in isolation; the min-count rule has its own tests.
    result = select_abstention_threshold_by_max_mae(novelty, actual, predicted, maximum_calibration_mae=0.1, min_accepted_count=1)
    assert result["status"] == "threshold_found"  # algorithm-level vocabulary -- never "frozen" (see rulereveal.j6.freeze_threshold)
    assert result["threshold"] == pytest.approx(0.2)  # accepting {A, B}: mean error 0.025 <= 0.1
    assert result["selection_rule"] == "largest_coverage_subject_to_calibration_mae"


def test_select_abstention_threshold_by_max_mae_tie_break_prefers_lower_mae_then_smaller_threshold():
    # Two thresholds both yield the same coverage (2/3): 0.3 and 0.6 accept
    # the same two agents {A, B} since no observed novelty falls strictly
    # between them -- the smaller threshold (0.3) must win the tie-break.
    novelty = {"A": 0.1, "B": 0.3, "C": 0.9}
    predicted = {"A": 0.0, "B": 0.0, "C": 0.0}
    actual = {"A": 0.0, "B": 0.0, "C": 0.9}
    result = select_abstention_threshold_by_max_mae(
        novelty, actual, predicted, maximum_calibration_mae=0.1, threshold_grid=[0.1, 0.3, 0.6, 0.9], min_accepted_count=1,
    )
    assert result["threshold"] == pytest.approx(0.3)


def test_select_abstention_threshold_by_max_mae_returns_abstain_all_with_null_threshold():
    novelty = {"A": 0.0, "B": 0.5}
    predicted = {"A": 0.0, "B": 0.0}
    actual = {"A": 0.9, "B": 0.9}  # every agent has a large error, including at novelty 0
    result = select_abstention_threshold_by_max_mae(novelty, actual, predicted, maximum_calibration_mae=0.1, min_accepted_count=1)
    assert result["status"] == "abstain_all"
    assert result["threshold"] is None  # never 0.0 or the smallest grid value
    assert "reason" in result


# --- Confirmed minimum accepted-count rule (MIN_ACCEPTED_CALIBRATION_COUNT=10) --


def _toy_calibration_set(n: int, novelty_step: float = 0.05, error: float = 0.0) -> tuple[dict, dict, dict]:
    novelty = {f"A{i}": round(i * novelty_step, 4) for i in range(n)}
    predicted = {f"A{i}": 0.0 for i in range(n)}
    actual = {f"A{i}": error for i in range(n)}
    return novelty, actual, predicted


def test_min_accepted_count_default_is_ten():
    assert MIN_ACCEPTED_CALIBRATION_COUNT == 10


def test_exactly_nine_accepted_is_ineligible_forces_abstain_all():
    # 9 agents, all with zero prediction error (MAE trivially satisfied) --
    # the ONLY reason to reject every threshold is the accepted-count floor.
    novelty, actual, predicted = _toy_calibration_set(9)
    result = select_abstention_threshold_by_max_mae(novelty, actual, predicted, maximum_calibration_mae=0.05)
    assert result["status"] == "abstain_all"
    assert result["threshold"] is None
    assert result["num_accepted"] == 0


def test_exactly_ten_accepted_is_eligible():
    novelty, actual, predicted = _toy_calibration_set(10)
    result = select_abstention_threshold_by_max_mae(novelty, actual, predicted, maximum_calibration_mae=0.05)
    assert result["status"] == "threshold_found"
    assert result["num_accepted"] == 10


def test_confirmed_primary_tolerance_is_005():
    assert CONFIRMED_CALIBRATION_MAE_TOLERANCE == 0.05
    assert DEFAULT_MAXIMUM_CALIBRATION_MAE == 0.05


def test_select_abstention_threshold_by_max_mae_never_touches_test_data():
    import inspect

    sig = inspect.signature(select_abstention_threshold_by_max_mae)
    assert list(sig.parameters)[:3] == [
        "calibration_novelty", "calibration_actual_regret", "calibration_predicted_regret",
    ]


# --- risk_coverage_curve: counts + percentages + eligibility flags -------------


def test_risk_coverage_curve_reports_counts_and_percentages():
    novelty, actual, predicted = _toy_calibration_set(10)
    error = {a: abs(predicted[a] - actual[a]) for a in novelty}
    rows = risk_coverage_curve(novelty, error, thresholds=[0.0, 1.0], min_accepted_count=10)
    zero_row = next(r for r in rows if r["threshold"] == 0.0)
    full_row = next(r for r in rows if r["threshold"] == 1.0)
    assert zero_row["accepted_count"] == 1
    assert zero_row["accepted_percentage"] == pytest.approx(10.0)
    assert zero_row["abstained_count"] == 9
    assert zero_row["abstained_percentage"] == pytest.approx(90.0)
    assert zero_row["meets_minimum_accepted_count"] is False
    assert full_row["accepted_count"] == 10
    assert full_row["accepted_percentage"] == pytest.approx(100.0)
    assert full_row["meets_minimum_accepted_count"] is True
    assert full_row["eligible_tolerance_0025"] is True
    assert full_row["eligible_tolerance_005"] is True
    assert full_row["eligible_tolerance_010"] is True


def test_risk_coverage_curve_eligibility_respects_tolerance_boundaries():
    # 10 accepted agents, mean prediction error exactly 0.05.
    novelty = {f"A{i}": 0.0 for i in range(10)}
    predicted = {f"A{i}": 0.0 for i in range(10)}
    actual = {f"A{i}": 0.05 for i in range(10)}
    error = {a: abs(predicted[a] - actual[a]) for a in novelty}
    rows = risk_coverage_curve(novelty, error, thresholds=[0.0])
    row = rows[0]
    assert row["prediction_risk"] == pytest.approx(0.05)
    assert row["eligible_tolerance_0025"] is False  # 0.05 > 0.025
    assert row["eligible_tolerance_005"] is True  # 0.05 <= 0.05
    assert row["eligible_tolerance_010"] is True  # 0.05 <= 0.10


# --- compute_threshold_sensitivity ----------------------------------------------


def test_threshold_sensitivity_covers_confirmed_tolerances_with_min_count_everywhere():
    novelty, actual, predicted = _toy_calibration_set(10)
    rows = compute_threshold_sensitivity(novelty, actual, predicted)
    assert [r["tolerance"] for r in rows] == list(CALIBRATION_SENSITIVITY_TOLERANCES)
    for row in rows:
        assert row["minimum_accepted_count"] == MIN_ACCEPTED_CALIBRATION_COUNT
        assert row["total_calibration_count"] == 10
        assert row["status"] in ("threshold_found", "abstain_all")
        assert set(row.keys()) == {
            "tolerance", "is_primary", "status", "threshold", "accepted_count", "abstained_count",
            "accepted_percentage", "abstained_percentage", "accepted_calibration_mae",
            "minimum_accepted_count", "total_calibration_count",
        }


def test_threshold_sensitivity_marks_exactly_one_row_primary_at_005():
    novelty, actual, predicted = _toy_calibration_set(10)
    rows = compute_threshold_sensitivity(novelty, actual, predicted)
    primary_rows = [r for r in rows if r["is_primary"]]
    assert len(primary_rows) == 1
    assert primary_rows[0]["tolerance"] == pytest.approx(0.05)


def test_threshold_sensitivity_never_touches_test_data():
    import inspect

    sig = inspect.signature(compute_threshold_sensitivity)
    assert list(sig.parameters)[:3] == [
        "calibration_novelty", "calibration_actual_regret", "calibration_predicted_regret",
    ]


def test_threshold_sensitivity_applies_min_count_at_every_tolerance():
    # 9 accepted, zero error everywhere -- MAE trivially satisfies every
    # tolerance, but the min-10 floor must still force abstain_all at all three.
    novelty, actual, predicted = _toy_calibration_set(9)
    rows = compute_threshold_sensitivity(novelty, actual, predicted)
    assert all(r["status"] == "abstain_all" for r in rows)
    assert all(r["threshold"] is None for r in rows)


# --- reference_library_mean_deployment_regret / signature-free baseline --------


def test_reference_library_mean_deployment_regret_is_unweighted_mean():
    assert reference_library_mean_deployment_regret({"REF-1": 0.2, "REF-2": 0.4, "REF-3": 0.9}) == pytest.approx(0.5)


def test_reference_library_mean_deployment_regret_rejects_empty_library():
    with pytest.raises(ValueError):
        reference_library_mean_deployment_regret({})


def test_compute_predictions_signature_free_baseline_is_reference_library_mean():
    # Same fixture as test_compute_predictions_averages_over_full_tied_reference_set:
    # reference-library mean = (0.2 + 0.4 + 0.9) / 3 = 0.5, independent of
    # which reference agent(s) are nearest to CAL-1's own signature.
    evaluation_signatures = {"CAL-1": ["A", "A"]}
    reference_signatures = {"REF-1": ["A", "A"], "REF-2": ["A", "A"], "REF-3": ["B", "B"]}
    reference_mean_regret = {"REF-1": 0.2, "REF-2": 0.4, "REF-3": 0.9}
    actual_regret = {"CAL-1": 0.35}
    records = compute_predictions(
        evaluation_signatures, reference_signatures, reference_mean_regret, actual_regret,
        domain="subset", split_by_agent={"CAL-1": "calibration"}, represented_family_by_agent={"CAL-1": True},
    )
    record = records[0]
    assert record.signature_free_baseline_prediction == pytest.approx(0.5)
    assert record.signature_free_baseline_error == pytest.approx(0.15)
    # The real, signature-based prediction (0.3) is closer to the actual
    # regret (0.35) than the signature-free baseline (0.5) is -- the
    # nearest-signature prediction improves over the baseline here.
    assert record.prediction_error < record.signature_free_baseline_error
