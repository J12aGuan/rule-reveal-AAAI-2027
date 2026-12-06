"""Tests for rulereveal.classification_metrics: AUROC/AUPRC and the
novelty/prediction-error association statistic for prespecified
family-membership proxy classification only.
"""

from __future__ import annotations

import pytest

from rulereveal.classification_metrics import (
    MIN_ASSOCIATION_N,
    MIN_CLASSIFICATION_N,
    compute_auprc,
    compute_auroc,
    compute_auroc_auprc,
    compute_family_novelty_classification_report,
    compute_novelty_prediction_error_association,
)


def test_perfect_separation_gives_auroc_one():
    # Positives (e.g. "outside-family") score strictly higher than negatives.
    scores = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0}
    labels = {"a": True, "b": True, "c": False, "d": False}
    result = compute_auroc(scores, labels)
    assert result["available"] is True
    assert result["auroc"] == 1.0


def test_perfect_anti_separation_gives_auroc_zero():
    scores = {"a": 0.0, "b": 0.0, "c": 1.0, "d": 1.0}
    labels = {"a": True, "b": True, "c": False, "d": False}
    result = compute_auroc(scores, labels)
    assert result["auroc"] == 0.0


def test_random_separation_gives_auroc_half():
    scores = {"a": 0.0, "b": 1.0, "c": 0.0, "d": 1.0}
    labels = {"a": True, "b": True, "c": False, "d": False}
    result = compute_auroc(scores, labels)
    assert abs(result["auroc"] - 0.5) < 1e-9


def test_ties_use_average_rank():
    # a,b tie at 0.5; splits credit between them.
    scores = {"a": 0.5, "b": 0.5, "c": 0.0, "d": 1.0}
    labels = {"a": True, "b": False, "c": True, "d": False}
    result = compute_auroc(scores, labels)
    assert result["available"] is True
    assert 0.0 <= result["auroc"] <= 1.0


def test_single_class_population_is_unavailable_not_an_error():
    scores = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
    labels = {"a": False, "b": False, "c": False, "d": False}
    result = compute_auroc(scores, labels)
    assert result["available"] is False
    assert "one class" in result["reason"]
    assert result["auroc"] is None


def test_below_minimum_n_is_unavailable():
    scores = {"a": 0.1, "b": 0.9}
    labels = {"a": True, "b": False}
    result = compute_auroc(scores, labels)
    assert result["available"] is False
    assert str(MIN_CLASSIFICATION_N) in result["reason"]


def test_auprc_perfect_separation_is_one():
    scores = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0}
    labels = {"a": True, "b": True, "c": False, "d": False}
    result = compute_auprc(scores, labels)
    assert result["available"] is True
    assert result["auprc"] == 1.0


def test_auprc_single_class_is_unavailable():
    scores = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
    labels = {"a": True, "b": True, "c": True, "d": True}
    result = compute_auprc(scores, labels)
    assert result["available"] is False


def test_combined_wrapper_returns_both_metrics():
    scores = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0}
    labels = {"a": True, "b": True, "c": False, "d": False}
    result = compute_auroc_auprc(scores, labels)
    assert result["available"] is True
    assert result["auroc"] == 1.0
    assert result["auprc"] is not None
    assert result["n"] == 4


def test_combined_wrapper_short_circuits_when_auroc_unavailable():
    scores = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
    labels = {"a": False, "b": False, "c": False, "d": False}
    result = compute_auroc_auprc(scores, labels)
    assert result["available"] is False
    assert result["auprc"] is None


def test_only_agents_with_both_score_and_label_are_used():
    scores = {"a": 0.0, "b": 1.0, "c": 0.5, "unscored": 0.9}
    labels = {"a": True, "b": False, "c": True, "unlabeled": False}
    result = compute_auroc(scores, labels)
    # Only a, b, c have both -- below MIN_CLASSIFICATION_N (4), so unavailable.
    assert result["available"] is False


# --- compute_family_novelty_classification_report --------------------------------


def test_family_novelty_classification_report_states_positive_class_and_direction():
    scores = {"a": 0.0, "b": 0.0, "c": 1.0, "d": 1.0}
    represented_family = {"a": True, "b": True, "c": False, "d": False}
    report = compute_family_novelty_classification_report(scores, represented_family, population="final_test_agents")
    assert report["population"] == "final_test_agents"
    assert report["score_used"] == "signature_novelty"
    assert report["positive_class"] == "outside_family"
    assert report["negative_class"] == "represented_family"
    assert report["positive_class_count"] == 2
    assert report["negative_class_count"] == 2
    assert report["total_count"] == 4
    assert report["positive_class_prevalence"] == pytest.approx(0.5)
    assert report["available"] is True
    assert report["auroc"] == 1.0


def test_family_novelty_classification_report_honest_when_single_class():
    scores = {"a": 0.9, "b": 1.0, "c": 0.95, "d": 1.0}
    represented_family = {"a": False, "b": False, "c": False, "d": False}
    report = compute_family_novelty_classification_report(scores, represented_family, population="deployed_algorithms")
    assert report["available"] is False
    assert "one class" in report["reason"]
    assert report["positive_class_count"] == 4
    assert report["negative_class_count"] == 0
    assert report["total_count"] == 4
    assert report["positive_class_prevalence"] == pytest.approx(1.0)


def test_family_novelty_classification_report_never_uses_unmatched_agents():
    scores = {"a": 0.0, "b": 1.0, "extra": 0.5}
    represented_family = {"a": True, "b": False}
    report = compute_family_novelty_classification_report(scores, represented_family, population="llm_agents")
    assert report["total_count"] == 2


# --- compute_novelty_prediction_error_association ---------------------------------


def test_novelty_prediction_error_association_perfect_monotonic():
    novelty = {f"a{i}": 0.1 * i for i in range(5)}
    error = {f"a{i}": 0.2 * i for i in range(5)}
    result = compute_novelty_prediction_error_association(novelty, error, population="final_test_agents")
    assert result["available"] is True
    assert result["statistic"] == "spearman_rank_correlation"
    assert result["value"] == pytest.approx(1.0)
    assert result["n"] == 5
    assert result["population"] == "final_test_agents"


def test_novelty_prediction_error_association_unavailable_below_minimum_n():
    novelty = {"a": 0.1, "b": 0.2}
    error = {"a": 0.1, "b": 0.2}
    result = compute_novelty_prediction_error_association(novelty, error, population="llm_agents")
    assert result["available"] is False
    assert str(MIN_ASSOCIATION_N) in result["reason"]
    assert result["value"] is None


def test_novelty_prediction_error_association_unavailable_when_constant():
    novelty = {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5}
    error = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
    result = compute_novelty_prediction_error_association(novelty, error, population="final_test_agents")
    assert result["available"] is False
    assert "constant" in result["reason"]
