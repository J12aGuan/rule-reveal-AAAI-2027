"""Tests for rulereveal.deployed_algorithm_analysis: regret/novelty/
prediction for the deployed-algorithm out-of-library case study, using a
real (small) generated menu bank so oracle-based regret is computed
against genuine feasible-action enumeration, never a mock.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rulereveal.deployed_algorithm_analysis import (
    evaluate_deployed_algorithm,
    mean_deployment_regret,
    score_actions_on_bank,
    summarize_deployed_algorithm_population,
)
from rulereveal.demo_matrices import generate_demo_matrices
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("deployed_algorithm_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "80808", "--num-menus", str(NUM_MENUS), "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture(scope="module")
def demo_matrix_dir(tmp_path_factory, menu_run_dir) -> Path:
    matrix_dir = tmp_path_factory.mktemp("deployed_algorithm_matrices") / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, matrix_dir)
    return matrix_dir


def _load_bank(menu_run_dir: Path, domain: str, bank: str):
    bank_dir = menu_run_dir / bank / domain
    menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False)
    if domain == "subset":
        choice_df = pd.read_csv(bank_dir / "items.csv")
        comps_df = pd.read_csv(bank_dir / "complementarities.csv")
    else:
        choice_df = pd.read_csv(bank_dir / "jobs.csv")
        comps_df = None
    return menus_df, choice_df, comps_df


def test_score_actions_on_bank_reference_agent_action_reproduces_its_own_regret(menu_run_dir, demo_matrix_dir):
    # A deployed-algorithm "clone" of an existing reference agent's actual
    # actions must recompute the SAME regret as that reference agent's own
    # regret.csv row -- confirming score_actions_on_bank uses the
    # authoritative oracle formula consistently.
    menus_df, choice_df, comps_df = _load_bank(menu_run_dir, "subset", "matched_deployment")
    reference_actions = pd.read_csv(demo_matrix_dir / "subset" / "matched_deployment" / "actions.csv").set_index("agent_id")
    reference_regret = pd.read_csv(demo_matrix_dir / "subset" / "matched_deployment" / "regret.csv").set_index("agent_id")
    agent_id = reference_actions.index[0]
    menu_ids = [c for c in reference_actions.columns]
    actions_by_menu = {m: reference_actions.loc[agent_id, m] for m in menu_ids}

    scores = score_actions_on_bank("subset", menus_df, choice_df, comps_df, actions_by_menu)
    for menu_id in menu_ids:
        assert scores[menu_id].status == "valid"
        assert abs(scores[menu_id].normalized_regret - float(reference_regret.loc[agent_id, menu_id])) < 1e-6


def test_score_actions_on_bank_infeasible_action_is_flagged_invalid_with_max_regret(menu_run_dir):
    menus_df, choice_df, comps_df = _load_bank(menu_run_dir, "subset", "candidate")
    menu_id = menus_df["menu_id"].iloc[0]
    # Select every item on the menu -- guaranteed to exceed max_selected.
    all_item_ids = choice_df.loc[choice_df["menu_id"] == menu_id, "item_id"].tolist()
    infeasible_action = "subset:" + "|".join(sorted(all_item_ids))

    scores = score_actions_on_bank("subset", menus_df, choice_df, comps_df, {menu_id: infeasible_action})
    assert scores[menu_id].status == "invalid_infeasible"
    assert scores[menu_id].normalized_regret == 1.0
    assert scores[menu_id].raw_regret is None


def test_mean_deployment_regret_averages_across_menus():
    from rulereveal.deployed_algorithm_analysis import MenuActionScore

    scores = {
        "M1": MenuActionScore("M1", "valid", 0.2, 0.5),
        "M2": MenuActionScore("M2", "valid", 0.4, 1.0),
    }
    assert mean_deployment_regret(scores) == pytest.approx(0.3)


def test_mean_deployment_regret_empty_raises():
    with pytest.raises(ValueError, match="zero menus"):
        mean_deployment_regret({})


def test_evaluate_deployed_algorithm_twin_of_reference_has_near_zero_error(menu_run_dir, demo_matrix_dir):
    # A deployed algorithm whose candidate-bank AND deployment-bank actions
    # exactly reproduce an existing reference agent's own actions should be
    # predicted almost perfectly (novelty 0, prediction_error ~ 0).
    domain = "subset"
    candidate_actions = pd.read_csv(demo_matrix_dir / domain / "candidate" / "actions.csv").set_index("agent_id")
    matched_actions = pd.read_csv(demo_matrix_dir / domain / "matched_deployment" / "actions.csv").set_index("agent_id")
    matched_regret_df = pd.read_csv(demo_matrix_dir / domain / "matched_deployment" / "regret.csv").set_index("agent_id")
    shifted_actions = pd.read_csv(demo_matrix_dir / domain / "shifted_deployment" / "actions.csv").set_index("agent_id")
    shifted_regret_df = pd.read_csv(demo_matrix_dir / domain / "shifted_deployment" / "regret.csv").set_index("agent_id")

    twin_agent = candidate_actions.index[0]
    candidate_menu_ids = list(candidate_actions.columns)
    reference_signatures = {a: candidate_actions.loc[a, candidate_menu_ids].tolist() for a in candidate_actions.index}
    reference_mean_regret_matched = {a: float(matched_regret_df.loc[a].mean()) for a in matched_regret_df.index}
    reference_mean_regret_shifted = {a: float(shifted_regret_df.loc[a].mean()) for a in shifted_regret_df.index}

    menus_matched, choice_matched, comps_matched = _load_bank(menu_run_dir, domain, "matched_deployment")
    menus_shifted, choice_shifted, comps_shifted = _load_bank(menu_run_dir, domain, "shifted_deployment")
    matched_actions_by_menu = {m: matched_actions.loc[twin_agent, m] for m in matched_actions.columns}
    shifted_actions_by_menu = {m: shifted_actions.loc[twin_agent, m] for m in shifted_actions.columns}
    matched_scores = score_actions_on_bank(domain, menus_matched, choice_matched, comps_matched, matched_actions_by_menu)
    shifted_scores = score_actions_on_bank(domain, menus_shifted, choice_shifted, comps_shifted, shifted_actions_by_menu)

    record = evaluate_deployed_algorithm(
        algorithm_agent_id="TWIN-ALG", domain=domain,
        selected_menu_signature=candidate_actions.loc[twin_agent, candidate_menu_ids].tolist(),
        reference_signatures=reference_signatures,
        reference_mean_regret_matched=reference_mean_regret_matched, reference_mean_regret_shifted=reference_mean_regret_shifted,
        matched_scores=matched_scores, shifted_scores=shifted_scores,
        frozen_threshold=0.5, frozen_threshold_status="frozen",
    )
    assert record.novelty_score == 0.0
    # predicted_regret is the mean of every reference agent TIED at
    # novelty 0 (the confirmed tied-nearest-reference rule) -- with a
    # richer reference roster, more than one reference agent can share
    # the twin's exact candidate-bank signature, so the expected
    # prediction_error is computed from that full tied set, never
    # hardcoded to "the twin's own regret alone".
    tied_agents = [a for a, sig in reference_signatures.items() if sig == reference_signatures[twin_agent]]
    expected_predicted = sum(reference_mean_regret_matched[a] for a in tied_agents) / len(tied_agents)
    assert record.prediction_error == pytest.approx(abs(expected_predicted - record.actual_regret), abs=1e-6)
    assert record.decision == "accept"
    assert record.represented_family is False
    assert record.num_invalid_menus_matched == 0


def test_evaluate_deployed_algorithm_abstain_all_status_forces_abstain(menu_run_dir, demo_matrix_dir):
    domain = "subset"
    candidate_actions = pd.read_csv(demo_matrix_dir / domain / "candidate" / "actions.csv").set_index("agent_id")
    matched_regret_df = pd.read_csv(demo_matrix_dir / domain / "matched_deployment" / "regret.csv").set_index("agent_id")
    shifted_regret_df = pd.read_csv(demo_matrix_dir / domain / "shifted_deployment" / "regret.csv").set_index("agent_id")
    twin_agent = candidate_actions.index[0]
    candidate_menu_ids = list(candidate_actions.columns)
    reference_signatures = {a: candidate_actions.loc[a, candidate_menu_ids].tolist() for a in candidate_actions.index}
    reference_mean_regret_matched = {a: float(matched_regret_df.loc[a].mean()) for a in matched_regret_df.index}
    reference_mean_regret_shifted = {a: float(shifted_regret_df.loc[a].mean()) for a in shifted_regret_df.index}

    menus_matched, choice_matched, comps_matched = _load_bank(menu_run_dir, domain, "matched_deployment")
    matched_actions = pd.read_csv(demo_matrix_dir / domain / "matched_deployment" / "actions.csv").set_index("agent_id")
    matched_actions_by_menu = {m: matched_actions.loc[twin_agent, m] for m in matched_actions.columns}
    matched_scores = score_actions_on_bank(domain, menus_matched, choice_matched, comps_matched, matched_actions_by_menu)

    record = evaluate_deployed_algorithm(
        algorithm_agent_id="ANY-ALG", domain=domain,
        selected_menu_signature=candidate_actions.loc[twin_agent, candidate_menu_ids].tolist(),
        reference_signatures=reference_signatures,
        reference_mean_regret_matched=reference_mean_regret_matched, reference_mean_regret_shifted=reference_mean_regret_shifted,
        matched_scores=matched_scores, shifted_scores=matched_scores,
        frozen_threshold=None, frozen_threshold_status="abstain_all",
    )
    assert record.decision == "abstain"


def test_summarize_deployed_algorithm_population_empty():
    summary = summarize_deployed_algorithm_population([])
    assert summary["count"] == 0
    assert summary["accepted_mae"] is None


def test_summarize_deployed_algorithm_population_computes_median_and_group_mae():
    from rulereveal.deployed_algorithm_analysis import DeployedAlgorithmRecord

    records = [
        DeployedAlgorithmRecord("A1", "subset", False, 0.1, "R1", 1, 0.1, 0.12, 0.02, "accept", 0, 0, 0.5, 0.38),
        DeployedAlgorithmRecord("A2", "subset", False, 0.9, "R2", 1, 0.1, 0.4, 0.3, "abstain", 0, 0, 0.5, 0.1),
        DeployedAlgorithmRecord("A3", "subset", False, 0.5, "R1", 1, 0.1, 0.2, 0.1, "accept", 0, 0, 0.5, 0.3),
    ]
    summary = summarize_deployed_algorithm_population(records)
    assert summary["count"] == 3
    assert summary["median_novelty"] == 0.5
    assert summary["flagged_count"] == 1
    assert summary["accepted_count"] == 2
    assert summary["accepted_mae"] == pytest.approx((0.02 + 0.1) / 2)
    assert summary["flagged_mae"] == pytest.approx(0.3)
    assert summary["nearest_signature_mae"] == pytest.approx((0.02 + 0.3 + 0.1) / 3)
    assert summary["signature_free_baseline_mae"] == pytest.approx((0.38 + 0.1 + 0.3) / 3)
    assert summary["mae_improvement_over_baseline"] == pytest.approx((0.38 + 0.1 + 0.3) / 3 - (0.02 + 0.3 + 0.1) / 3)


def test_summarize_deployed_algorithm_population_empty_reports_null_baseline_fields():
    summary = summarize_deployed_algorithm_population([])
    assert summary["nearest_signature_mae"] is None
    assert summary["signature_free_baseline_mae"] is None
    assert summary["mae_improvement_over_baseline"] is None
