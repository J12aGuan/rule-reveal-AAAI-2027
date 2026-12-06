"""Tests for rulereveal.claim_audit: the robustness claim-audit mapping
from paper statements to recomputed artifacts. Never hardcodes the
paper's reported numbers as pass/fail results -- only structural/logical
properties recomputed from actual saved artifacts determine status, and a
claim can reach "pass" only when that recompute happened at the paper's
own claimed scale (paper_scale=True), never merely at demo/smoke scale.
"""

from __future__ import annotations

import pytest

from rulereveal.claim_audit import CLAIM_AUDIT_STATUSES, audit_claim, build_robustness_claim_audit, render_claim_audit
from rulereveal.exact_selection import Table2SweepConfig, run_table2_sweep
from rulereveal.theorem_checks import (
    hardness_reduction_construction_check,
    pairwise_characterization_check,
    score_equivalence_construction_check,
)


def test_claim_audit_statuses_use_the_required_five_value_vocabulary():
    assert CLAIM_AUDIT_STATUSES == ("pass", "fail", "not_verified_demo", "missing_evidence", "not_applicable")


def test_audit_claim_missing_evidence_when_no_recomputed_value():
    entry = audit_claim(
        claim_id="x", claim_text="text", source_artifact="a", field_or_calculation="f",
        run_config_identity={}, paper_reported_value=5, recomputed_value=None,
    )
    assert entry.status == "missing_evidence"


def test_audit_claim_pass_via_predicate_requires_paper_scale():
    entry = audit_claim(
        claim_id="x", claim_text="text", source_artifact="a", field_or_calculation="f",
        run_config_identity={}, recomputed_value=0, pass_predicate=lambda v: v == 0, paper_scale=True,
    )
    assert entry.status == "pass"


def test_audit_claim_predicate_satisfied_at_demo_scale_is_not_verified_demo_not_pass():
    entry = audit_claim(
        claim_id="x", claim_text="text", source_artifact="a", field_or_calculation="f",
        run_config_identity={}, recomputed_value=0, pass_predicate=lambda v: v == 0,
    )
    assert entry.status == "not_verified_demo"


def test_audit_claim_fail_via_predicate_regardless_of_scale():
    for paper_scale in (True, False):
        entry = audit_claim(
            claim_id="x", claim_text="text", source_artifact="a", field_or_calculation="f",
            run_config_identity={}, recomputed_value=3, pass_predicate=lambda v: v == 0, paper_scale=paper_scale,
        )
        assert entry.status == "fail"


def test_audit_claim_never_marks_pass_from_paper_value_alone():
    # No recomputed_value at all -- even though paper_reported_value looks
    # perfectly fine, status must be "missing_evidence", never "pass".
    entry = audit_claim(
        claim_id="x", claim_text="text", source_artifact="a", field_or_calculation="f",
        run_config_identity={}, paper_reported_value=0.05, recomputed_value=None, tolerance=0.01,
    )
    assert entry.status == "missing_evidence"


def test_audit_claim_numeric_tolerance_comparison_requires_paper_scale_to_pass():
    entry = audit_claim(
        claim_id="x", claim_text="text", source_artifact="a", field_or_calculation="f",
        run_config_identity={}, paper_reported_value=0.05, recomputed_value=0.055, tolerance=0.01, paper_scale=True,
    )
    assert entry.status == "pass"
    entry_demo = audit_claim(
        claim_id="x", claim_text="text", source_artifact="a", field_or_calculation="f",
        run_config_identity={}, paper_reported_value=0.05, recomputed_value=0.055, tolerance=0.01,
    )
    assert entry_demo.status == "not_verified_demo"
    entry2 = audit_claim(
        claim_id="x", claim_text="text", source_artifact="a", field_or_calculation="f",
        run_config_identity={}, paper_reported_value=0.05, recomputed_value=0.10, tolerance=0.01, paper_scale=True,
    )
    assert entry2.status == "fail"


def test_audit_claim_not_applicable_when_no_predicate_or_tolerance():
    entry = audit_claim(
        claim_id="x", claim_text="text", source_artifact="a", field_or_calculation="f",
        run_config_identity={}, recomputed_value="some computed thing",
    )
    assert entry.status == "not_applicable"
    assert "no pass/fail rule" in entry.notes


def test_build_robustness_claim_audit_all_missing_evidence_when_nothing_supplied():
    entries = build_robustness_claim_audit(run_config_identity={"run_id": "seed_2099_cfg_8f11d6007bac"})
    assert all(e.status == "missing_evidence" for e in entries)
    assert len(entries) == 12


def test_bootstrap_worst_case_claim_is_missing_evidence_not_not_applicable_without_a_bound():
    """Regression: a bootstrap_summary WAS supplied (so a related, but
    different, metric exists) but bootstrap_worst_case_bound was NOT --
    this claim has nothing to compare max_pairwise_distance_error against,
    so it must be missing_evidence, never not_applicable (a prior bug
    reported not_applicable here while its own notes field said evidence
    was missing -- a genuine contradiction)."""
    from types import SimpleNamespace

    fake_bootstrap_summary = SimpleNamespace(max_pairwise_distance_error=0.02, mean_jaccard_overlap_with_full_sample=0.7)
    entries = build_robustness_claim_audit(run_config_identity={}, bootstrap_summary=fake_bootstrap_summary)
    by_id = {e.claim_id: e for e in entries}
    entry = by_id["bootstrap_distance_estimation_more_stable_than_worst_case"]
    assert entry.status == "missing_evidence"
    assert entry.status != "not_applicable"
    assert "missing" in entry.notes.lower()


def test_build_robustness_claim_audit_exact_solver_claims_not_verified_at_demo_scale():
    sweep = run_table2_sweep(Table2SweepConfig(trials_per_shape=2, base_seed=1))
    entries = build_robustness_claim_audit(run_config_identity={}, table2_sweep_results=sweep)
    by_id = {e.claim_id: e for e in entries}
    # Demo-scale (far fewer instances than the paper's 200) -- satisfying
    # the condition must never be reported as "pass".
    assert by_id["exact_vs_exhaustive_agreement"].status == "not_verified_demo"
    assert by_id["greedy_within_worst_case_guarantee"].status == "not_verified_demo"
    # These weren't supplied -- must remain missing_evidence, never fabricated.
    assert by_id["pairwise_characterization_holds"].status == "missing_evidence"


def test_build_robustness_claim_audit_exact_solver_claims_pass_at_paper_scale():
    sweep = run_table2_sweep(Table2SweepConfig(trials_per_shape=2, base_seed=1))
    entries = build_robustness_claim_audit(run_config_identity={}, table2_sweep_results=sweep, paper_scale=True)
    by_id = {e.claim_id: e for e in entries}
    assert by_id["exact_vs_exhaustive_agreement"].status == "pass"
    assert by_id["greedy_within_worst_case_guarantee"].status == "pass"


def test_build_robustness_claim_audit_exact_optimum_claim_fails_when_greedy_falls_short():
    """Regression for the reported bug: a real min ratio of ~0.9333 (not
    1.0) must FAIL the exact-optimum claim, even though the weaker
    (1-1/e) guarantee still passes -- these are two distinct claim ids."""
    sweep = run_table2_sweep(Table2SweepConfig(trials_per_shape=10, base_seed=1))
    entries = build_robustness_claim_audit(run_config_identity={}, table2_sweep_results=sweep, paper_scale=True)
    by_id = {e.claim_id: e for e in entries}
    min_ratio = by_id["greedy_attains_exact_optimum_every_instance"].recomputed_value
    if min_ratio < 1.0 - 1e-9:
        assert by_id["greedy_attains_exact_optimum_every_instance"].status == "fail"
        assert by_id["greedy_within_worst_case_guarantee"].status == "pass"


def test_build_robustness_claim_audit_theorem_check_claims():
    pairwise = pairwise_characterization_check(num_agents=4, num_menus=8, epsilon=0.3, seed=1)
    score_equiv = score_equivalence_construction_check(budget=5)
    entries = build_robustness_claim_audit(
        run_config_identity={}, pairwise_characterization_result=pairwise, score_equivalence_result=score_equiv,
        paper_scale=True,
    )
    by_id = {e.claim_id: e for e in entries}
    assert by_id["pairwise_characterization_holds"].status == "pass"
    assert by_id["score_equivalence_construction_holds"].status == "pass"


def test_build_robustness_claim_audit_hardness_reduction_claim_never_exceeds_not_verified_demo():
    """NP-hardness cannot be proven by any finite computation -- even a
    caller that asserts paper_scale=True must not get "pass" here; the
    claim entry itself hardcodes paper_scale=False."""
    result = hardness_reduction_construction_check()
    entries = build_robustness_claim_audit(
        run_config_identity={}, hardness_reduction_result=result, paper_scale=True,
    )
    by_id = {e.claim_id: e for e in entries}
    assert by_id["hardness_reduction_construction_holds"].status == "not_verified_demo"


def test_build_robustness_claim_audit_wrong_regime_penalty_from_cross_regime_results():
    cross_regime_results = [
        {"wrong_regime_penalty_ratio_shifted_target": 2.0, "wrong_regime_penalty_ratio_matched_target": 2.1},
        {"wrong_regime_penalty_ratio_shifted_target": 1.5, "wrong_regime_penalty_ratio_matched_target": 1.6},
    ]
    entries = build_robustness_claim_audit(run_config_identity={}, cross_regime_results=cross_regime_results, paper_scale=True)
    by_id = {e.claim_id: e for e in entries}
    assert by_id["wrong_regime_penalty_exceeds_one"].status == "pass"
    assert by_id["wrong_regime_penalty_exceeds_one"].recomputed_value == 1.5


def test_build_robustness_claim_audit_flags_a_failing_wrong_regime_penalty():
    cross_regime_results = [
        {"wrong_regime_penalty_ratio_shifted_target": 0.5, "wrong_regime_penalty_ratio_matched_target": 0.6},
    ]  # would violate the claim
    entries = build_robustness_claim_audit(run_config_identity={}, cross_regime_results=cross_regime_results)
    by_id = {e.claim_id: e for e in entries}
    assert by_id["wrong_regime_penalty_exceeds_one"].status == "fail"


def test_build_robustness_claim_audit_wrong_regime_penalty_exactly_one_fails_not_passes():
    """Regression for the reported bug: matched==shifted selections make
    the ratio exactly 1.0 -- this demonstrates NO regime effect and must
    fail the "exceeds one" claim, never pass it (the old predicate,
    `>= 1.0 - 1e-6`, wrongly accepted this exact boundary case)."""
    cross_regime_results = [
        {"wrong_regime_penalty_ratio_shifted_target": 1.0, "wrong_regime_penalty_ratio_matched_target": 1.2},
    ]
    entries = build_robustness_claim_audit(run_config_identity={}, cross_regime_results=cross_regime_results, paper_scale=True)
    by_id = {e.claim_id: e for e in entries}
    assert by_id["wrong_regime_penalty_exceeds_one"].status == "fail"


def test_build_robustness_claim_audit_wrong_regime_penalty_considers_matched_target_too():
    """Regression for a real bug: the claim audit's recomputed_value used
    to take the min over ONLY wrong_regime_penalty_ratio_shifted_target,
    silently ignoring wrong_regime_penalty_ratio_matched_target even
    though every cross-regime row carries both regime directions. A row
    whose matched-target ratio is lower than every shifted-target ratio
    must still surface as the true minimum -- independently reproduced
    against real seed-2099 demo evidence: shifted-only min was
    1.0186170212765957 (scheduling/action/B4 shifted) while the true
    minimum across both directions was 1.0134589502018843 (the SAME row's
    matched-target ratio)."""
    cross_regime_results = [
        {"wrong_regime_penalty_ratio_shifted_target": 1.0186170212765957, "wrong_regime_penalty_ratio_matched_target": 1.0134589502018843},
        {"wrong_regime_penalty_ratio_shifted_target": 1.075, "wrong_regime_penalty_ratio_matched_target": 1.086},
    ]
    entries = build_robustness_claim_audit(run_config_identity={}, cross_regime_results=cross_regime_results, paper_scale=True)
    by_id = {e.claim_id: e for e in entries}
    entry = by_id["wrong_regime_penalty_exceeds_one"]
    assert entry.recomputed_value == pytest.approx(1.0134589502018843)
    assert entry.status == "pass"  # still > 1.0 -- fixing the value must never flip a genuinely-passing claim


def test_render_claim_audit_produces_html_table():
    entries = build_robustness_claim_audit(run_config_identity={})
    html = render_claim_audit(entries)
    assert "<table>" in html
    assert "missing_evidence" in html
    assert "exact_vs_exhaustive_agreement" in html
