"""Regression tests for the controlled functional Demo fixture
(controlled-demo-v2) and its diagnostic cases.

The maintained Demo Core bundle 5b3a604b... is structurally valid but
scientifically uninformative (matched and shifted select the same two menus,
zero wrong-regime penalty, 100% overlap, every coordinate stopping at step 2
with zero marginal gain). controlled-demo-v2 is a SEPARATE, explicitly
versioned Demo identity built to exercise the branches Source of Truth
Section 12 requires. It never overwrites the published Demo bundle.

These tests use a small toy menu bank so they run in seconds, and assert the
STRUCTURAL properties the design guarantees -- not the exact seed-2099
numbers, which belong in the fixture's own persisted artifacts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rulereveal import j2, j3
from rulereveal.controlled_demo_diagnostics import (
    NEAR_TIE_RELATIVE_TOLERANCE,
    build_near_tie_case,
    build_nearest_reference_tie_case,
    build_nondegenerate_exact_case,
    build_zero_marginal_gain_case,
)
from rulereveal.controlled_demo_fixture import (
    CONTROLLED_ANALYSIS_SEED,
    CONTROLLED_CALIBRATION_AGENTS,
    CONTROLLED_FIXTURE_VERSION,
    CONTROLLED_RANDOM_BASELINE_SEED,
    CONTROLLED_REFERENCE_AGENTS,
    CONTROLLED_TEST_AGENTS,
    NUM_CONTROLLED_CHANNELS,
    generate_controlled_demo_matrices,
)
from rulereveal.demo_matrices import DATA_SOURCE_DEMO, controlled_channel_of, menu_channel
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
IDENTITY = {"fixture_version": CONTROLLED_FIXTURE_VERSION, "run_id": "r", "full_config_hash": "h", "matrix_bundle_id": "b"}


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("ctrl_menus")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "515151", "--num-menus", "60", "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    return [p for p in (data_dir / "runs").iterdir() if p.is_dir()][0]


@pytest.fixture(scope="module")
def controlled_matrices(tmp_path_factory, menu_run_dir) -> Path:
    out = tmp_path_factory.mktemp("ctrl_matrices") / menu_run_dir.name
    generate_controlled_demo_matrices(menu_run_dir, out, run_id=menu_run_dir.name)
    return out


def _selection_inputs(matrices: Path, domain: str, bank: str):
    ca = pd.read_csv(matrices / domain / "candidate" / "actions.csv").set_index("agent_id")
    agent_ids = ca.index.tolist()
    menu_ids = list(ca.columns)
    n = len(agent_ids)
    coverage = j2.build_menu_coverage(ca.to_numpy())
    pairs = j2.build_pair_index(n)
    prior = np.array([1.0 / n] * n)
    deploy = pd.read_csv(matrices / domain / bank / "actions.csv").set_index("agent_id").loc[agent_ids]
    weights = np.full(deploy.shape[1], 1.0 / deploy.shape[1])
    distance = j2.compute_action_distance(deploy.to_numpy(), weights)
    pair_weight = j2.build_pair_weights(distance, prior, mode="graded")
    vector = [float(pair_weight[i, j]) for i, j in pairs]
    return coverage, vector, menu_ids, pairs, n


# --- Roster and identity --------------------------------------------------


def test_roster_counts_match_the_source_of_truth_bands():
    """Section 12: ~12-15 calibration and ~8-10 test agents per domain."""
    assert len(CONTROLLED_REFERENCE_AGENTS) == NUM_CONTROLLED_CHANNELS == 18
    assert 12 <= len(CONTROLLED_CALIBRATION_AGENTS) <= 15
    assert 8 <= len(CONTROLLED_TEST_AGENTS) <= 10


def test_analysis_seeds_are_separate_from_the_menu_seed():
    """Section 4: menu_seed=2099 is frozen; analysis seeds are distinct."""
    assert CONTROLLED_ANALYSIS_SEED != 2099
    assert CONTROLLED_RANDOM_BASELINE_SEED != 2099
    assert CONTROLLED_ANALYSIS_SEED != CONTROLLED_RANDOM_BASELINE_SEED


def test_every_reference_agent_owns_exactly_one_distinct_channel():
    channels = [controlled_channel_of(a.subset_policy) for a in CONTROLLED_REFERENCE_AGENTS]
    assert len(set(channels)) == len(channels), "channels must be distinct for one-hot separation"
    assert set(channels) == set(range(NUM_CONTROLLED_CHANNELS))


def test_menu_channel_is_deterministic_and_agent_independent():
    a = [menu_channel(f"M-{i}", NUM_CONTROLLED_CHANNELS) for i in range(50)]
    b = [menu_channel(f"M-{i}", NUM_CONTROLLED_CHANNELS) for i in range(50)]
    assert a == b
    assert len(set(a)) > 1, "menus must spread across channels"


def test_generated_bundle_is_demo_labeled(controlled_matrices):
    manifest = json.loads((controlled_matrices / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_source"] == DATA_SOURCE_DEMO


# --- The regime effect the old fixture could not produce ------------------


@pytest.mark.parametrize("domain", ["subset", "scheduling"])
def test_matched_and_shifted_select_different_menu_sets(controlled_matrices, domain):
    cov, matched_vec, menu_ids, pairs, _n = _selection_inputs(controlled_matrices, domain, "matched_deployment")
    _cov2, shifted_vec, _ids2, _p2, _n2 = _selection_inputs(controlled_matrices, domain, "shifted_deployment")
    matched = j3.rulereveal_greedy(cov, matched_vec, 8, pairs, menu_ids=menu_ids)
    shifted = j3.rulereveal_greedy(cov, shifted_vec, 8, pairs, menu_ids=menu_ids)
    assert set(matched.selected_menu_ids) != set(shifted.selected_menu_ids), (
        "matched and shifted must not select the identical suite -- that was the old fixture's core defect"
    )


@pytest.mark.parametrize("domain", ["subset", "scheduling"])
def test_selection_uses_multiple_positive_marginal_gain_steps(controlled_matrices, domain):
    """The old fixture stopped at 2 menus with zero_marginal_gain."""
    cov, vec, menu_ids, pairs, _n = _selection_inputs(controlled_matrices, domain, "matched_deployment")
    result = j3.rulereveal_greedy(cov, vec, 8, pairs, menu_ids=menu_ids)
    assert len(result.selected_menu_ids) == 8
    assert result.stopping_reason == "budget_exhausted"
    assert all(step.marginal_gain > 0 for step in result.trace), [s.marginal_gain for s in result.trace]


@pytest.mark.parametrize("domain", ["subset", "scheduling"])
def test_wrong_regime_effect_is_nonzero(controlled_matrices, domain):
    from rulereveal.cross_regime_analysis import evaluate_suite_under_weights

    cov, matched_vec, menu_ids, pairs, _n = _selection_inputs(controlled_matrices, domain, "matched_deployment")
    _c, shifted_vec, _i, _p, _n2 = _selection_inputs(controlled_matrices, domain, "shifted_deployment")
    matched = j3.rulereveal_greedy(cov, matched_vec, 8, pairs, menu_ids=menu_ids)
    shifted = j3.rulereveal_greedy(cov, shifted_vec, 8, pairs, menu_ids=menu_ids)
    correct = evaluate_suite_under_weights(cov, shifted_vec, shifted.selected_menu_indices)
    wrong = evaluate_suite_under_weights(cov, shifted_vec, matched.selected_menu_indices)
    assert wrong.residual_weighted_ambiguity != correct.residual_weighted_ambiguity, (
        "the wrong-regime suite must leave different residual ambiguity -- a zero effect is the old defect"
    )
    assert wrong.residual_weighted_ambiguity > correct.residual_weighted_ambiguity
    assert wrong.residual_weighted_ambiguity / correct.residual_weighted_ambiguity > 1.0


# --- Diagnostic cases -----------------------------------------------------


def test_near_tie_case_comes_from_the_real_algorithm(controlled_matrices):
    cov, vec, menu_ids, pairs, _n = _selection_inputs(controlled_matrices, "subset", "matched_deployment")
    case = build_near_tie_case(coverage=cov, pair_weight_vector=vec, menu_ids=menu_ids, pairs=pairs, identity=IDENTITY)

    assert case["menu_a_id"] != case["menu_b_id"]
    assert case["is_near_tie"] is True
    assert case["relative_difference"] <= NEAR_TIE_RELATIVE_TOLERANCE
    assert case["absolute_difference"] >= 0
    assert case["criterion"] and case["tie_break_rule"]
    # The documented winner must be what the REAL greedy picks between them.
    duel = [menu_ids.index(case["menu_a_id"]), menu_ids.index(case["menu_b_id"])]
    real = j3.rulereveal_greedy([cov[m] for m in duel], vec, 1, pairs, menu_ids=[menu_ids[m] for m in duel])
    assert case["deterministic_winner_menu_id"] == real.selected_menu_ids[0]
    assert case["final_paper_eligible"] is False


def test_near_tie_case_is_deterministic(controlled_matrices):
    cov, vec, menu_ids, pairs, _n = _selection_inputs(controlled_matrices, "subset", "matched_deployment")
    a = build_near_tie_case(coverage=cov, pair_weight_vector=vec, menu_ids=menu_ids, pairs=pairs, identity=IDENTITY)
    b = build_near_tie_case(coverage=cov, pair_weight_vector=vec, menu_ids=menu_ids, pairs=pairs, identity=IDENTITY)
    for field in ("menu_a_id", "menu_b_id", "deterministic_winner_menu_id",
                  "winner_after_perturbation_menu_id", "selection_changed_under_perturbation"):
        assert a[field] == b[field]


def test_near_tie_records_both_menus_with_distinct_coverage(controlled_matrices):
    """Two menus on the same channel are duplicates; a near-tie between them
    would be undocumentable because no weight perturbation could separate."""
    cov, vec, menu_ids, pairs, _n = _selection_inputs(controlled_matrices, "subset", "matched_deployment")
    case = build_near_tie_case(coverage=cov, pair_weight_vector=vec, menu_ids=menu_ids, pairs=pairs, identity=IDENTITY)
    assert cov[case["menu_a_index"]] != cov[case["menu_b_index"]]
    assert case["perturbation"]["num_pairs_perturbed"] > 0


def test_exact_solver_instance_is_nondegenerate(controlled_matrices):
    cov, vec, menu_ids, pairs, n = _selection_inputs(controlled_matrices, "subset", "matched_deployment")
    case = build_nondegenerate_exact_case(
        coverage=cov, pair_weight_vector=vec, menu_ids=menu_ids, pairs=pairs, num_agents=n, identity=IDENTITY,
    )
    assert case["budget_smaller_than_useful_candidates"] is True
    assert case["num_menus_with_positive_value"] > case["budget"]
    assert case["saturates_after_one_menu"] is False, "a one-menu optimum is a degenerate instance"
    assert case["solved_by_taking_every_useful_menu"] is False
    assert case["exhaustive_vs_bnb_mismatch"] is False
    assert case["solver_status"] == "optimal"


def test_exact_solver_case_persists_objectives_sets_and_gap(controlled_matrices):
    cov, vec, menu_ids, pairs, n = _selection_inputs(controlled_matrices, "subset", "matched_deployment")
    case = build_nondegenerate_exact_case(
        coverage=cov, pair_weight_vector=vec, menu_ids=menu_ids, pairs=pairs, num_agents=n, identity=IDENTITY,
    )
    assert len(case["greedy_selected_menu_ids"]) == case["budget"]
    assert len(case["exact_selected_menu_ids"]) == case["budget"]
    assert case["greedy_objective"] > 0 and case["exact_objective"] > 0
    assert case["absolute_gap"] >= 0
    assert case["greedy_objective"] <= case["exact_objective"] + 1e-12, "greedy can never beat the exact optimum"
    assert case["exact_objective"] == pytest.approx(case["branch_and_bound_objective"])
    assert case["total_runtime_seconds"] >= 0


def test_zero_marginal_gain_case_stops_early_without_filler():
    case = build_zero_marginal_gain_case(identity=IDENTITY)
    assert case["stopping_reason"] == "zero_marginal_gain"
    assert case["selected_fewer_than_budget"] is True
    assert case["num_selected"] < case["requested_budget"]
    assert case["all_selected_gains_positive"] is True
    assert case["next_best_gain_is_exactly_zero"] is True
    assert case["next_best_marginal_gain_after_stopping"] == 0.0
    assert case["no_zero_value_filler_selected"] is True


def test_zero_marginal_gain_case_is_separate_from_the_main_fixture(controlled_matrices):
    """The edge case must not change the primary fixture's behavior."""
    case = build_zero_marginal_gain_case(identity=IDENTITY)
    assert case["num_candidate_menus"] == 6, "focused instance, not a primary coordinate"
    cov, vec, menu_ids, pairs, _n = _selection_inputs(controlled_matrices, "subset", "matched_deployment")
    main = j3.rulereveal_greedy(cov, vec, 8, pairs, menu_ids=menu_ids)
    assert main.stopping_reason == "budget_exhausted"
    assert len(main.selected_menu_ids) == 8


def test_nearest_reference_tie_reports_only_what_the_output_shows():
    tied = [{"agent_id": "A", "nearest_reference_agent_id": "R1", "nearest_reference_tie_count": 3,
             "novelty_score": 0.0, "predicted_regret": 0.1, "actual_regret": 0.1}]
    case = build_nearest_reference_tie_case(predictions_rows=tied, identity=IDENTITY)
    assert case["tie_observed"] is True
    assert case["num_rows_with_nearest_reference_tie"] == 1
    assert "average" in case["tie_break_rule"]

    untied = [{"agent_id": "A", "nearest_reference_agent_id": "R1", "nearest_reference_tie_count": 1,
               "novelty_score": 0.2, "predicted_regret": 0.1, "actual_regret": 0.1}]
    none_case = build_nearest_reference_tie_case(predictions_rows=untied, identity=IDENTITY)
    assert none_case["tie_observed"] is False, "must never claim a tie that the output does not show"


def test_all_diagnostic_cases_carry_demo_labels(controlled_matrices):
    cov, vec, menu_ids, pairs, n = _selection_inputs(controlled_matrices, "subset", "matched_deployment")
    cases = [
        build_near_tie_case(coverage=cov, pair_weight_vector=vec, menu_ids=menu_ids, pairs=pairs, identity=IDENTITY),
        build_nondegenerate_exact_case(coverage=cov, pair_weight_vector=vec, menu_ids=menu_ids, pairs=pairs,
                                       num_agents=n, identity=IDENTITY),
        build_zero_marginal_gain_case(identity=IDENTITY),
    ]
    for case in cases:
        assert case["data_source"] == DATA_SOURCE_DEMO
        assert case["final_paper_eligible"] is False
        assert case["fixture_version"] == CONTROLLED_FIXTURE_VERSION


# --- The controlled fixture must not disturb the existing one -------------


def test_controlled_roster_is_disjoint_from_the_published_demo_roster():
    from rulereveal.demo_matrices import DEMO_REFERENCE_AGENTS

    published = {a.agent_id for a in DEMO_REFERENCE_AGENTS}
    controlled = {a.agent_id for a in CONTROLLED_REFERENCE_AGENTS}
    assert not (published & controlled), "controlled agents must be a separate identity, never overwrite the published roster"


def test_default_generator_behavior_is_unchanged_without_a_roster():
    """The controlled work is additive: the built-in roster still applies
    when no explicit roster is supplied."""
    import inspect

    from rulereveal.demo_matrices import generate_demo_matrices

    signature = inspect.signature(generate_demo_matrices)
    assert signature.parameters["reference_roster"].default is None
    assert signature.parameters["num_channels"].default == 0
