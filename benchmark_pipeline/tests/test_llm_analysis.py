"""Tests for rulereveal.llm_analysis: LLM out-of-library evaluation
(regret via the shared oracle formula, novelty/prediction/abstention via
the already-frozen threshold), plus a structural leakage guard confirming
this module has no code path into reference-library selection, pair-
weight estimation, or threshold calibration.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rulereveal.demo_matrices import generate_demo_matrices
from rulereveal.llm_analysis import (
    INVALID_ACTION_SENTINEL,
    actions_by_menu_for_scoring,
    evaluate_llm_agent,
)
from rulereveal.llm_ingestion import process_llm_call
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("llm_analysis_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "90909", "--num-menus", str(NUM_MENUS), "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture(scope="module")
def demo_matrix_dir(tmp_path_factory, menu_run_dir) -> Path:
    matrix_dir = tmp_path_factory.mktemp("llm_analysis_matrices") / menu_run_dir.name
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


def test_invalid_action_sentinel_scores_as_infeasible_with_max_regret(menu_run_dir):
    from rulereveal.deployed_algorithm_analysis import score_actions_on_bank

    menus_df, choice_df, comps_df = _load_bank(menu_run_dir, "subset", "matched_deployment")
    menu_id = menus_df["menu_id"].iloc[0]
    scores = score_actions_on_bank("subset", menus_df, choice_df, comps_df, {menu_id: INVALID_ACTION_SENTINEL})
    assert scores[menu_id].status == "invalid_infeasible"
    assert scores[menu_id].normalized_regret == 1.0


def test_actions_by_menu_for_scoring_substitutes_sentinel_for_invalid_calls():
    valid_call = process_llm_call(agent_id="A", domain="subset", menu_id="M1", raw_response_text="SELECTED: item_1", valid_choice_ids={"item_1"})
    invalid_call = process_llm_call(agent_id="A", domain="subset", menu_id="M2", raw_response_text="not parseable")
    mapping = actions_by_menu_for_scoring({"M1": valid_call, "M2": invalid_call})
    assert mapping["M1"] == "subset:item_1"
    assert mapping["M2"] == INVALID_ACTION_SENTINEL


def test_evaluate_llm_agent_twin_of_reference_has_near_zero_error(menu_run_dir, demo_matrix_dir):
    from rulereveal.deployed_algorithm_analysis import score_actions_on_bank

    domain = "subset"
    candidate_actions = pd.read_csv(demo_matrix_dir / domain / "candidate" / "actions.csv").set_index("agent_id")
    matched_actions = pd.read_csv(demo_matrix_dir / domain / "matched_deployment" / "actions.csv").set_index("agent_id")
    matched_regret_df = pd.read_csv(demo_matrix_dir / domain / "matched_deployment" / "regret.csv").set_index("agent_id")
    shifted_regret_df = pd.read_csv(demo_matrix_dir / domain / "shifted_deployment" / "regret.csv").set_index("agent_id")

    twin_agent = candidate_actions.index[0]
    candidate_menu_ids = list(candidate_actions.columns)
    reference_signatures = {a: candidate_actions.loc[a, candidate_menu_ids].tolist() for a in candidate_actions.index}
    reference_mean_regret_matched = {a: float(matched_regret_df.loc[a].mean()) for a in matched_regret_df.index}
    reference_mean_regret_shifted = {a: float(shifted_regret_df.loc[a].mean()) for a in shifted_regret_df.index}

    menus_matched, choice_matched, comps_matched = _load_bank(menu_run_dir, domain, "matched_deployment")
    matched_actions_by_menu = {m: matched_actions.loc[twin_agent, m] for m in matched_actions.columns}
    matched_scores = score_actions_on_bank(domain, menus_matched, choice_matched, comps_matched, matched_actions_by_menu)

    record = evaluate_llm_agent(
        agent_id="TWIN-LLM", domain=domain,
        selected_menu_signature=candidate_actions.loc[twin_agent, candidate_menu_ids].tolist(),
        reference_signatures=reference_signatures,
        reference_mean_regret_matched=reference_mean_regret_matched, reference_mean_regret_shifted=reference_mean_regret_shifted,
        matched_scores=matched_scores, shifted_scores=matched_scores,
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


def test_evaluate_llm_agent_with_invalid_menus_gets_penalized(menu_run_dir, demo_matrix_dir):
    from rulereveal.deployed_algorithm_analysis import score_actions_on_bank

    domain = "subset"
    candidate_actions = pd.read_csv(demo_matrix_dir / domain / "candidate" / "actions.csv").set_index("agent_id")
    matched_regret_df = pd.read_csv(demo_matrix_dir / domain / "matched_deployment" / "regret.csv").set_index("agent_id")
    shifted_regret_df = pd.read_csv(demo_matrix_dir / domain / "shifted_deployment" / "regret.csv").set_index("agent_id")
    reference_signatures = {a: candidate_actions.loc[a, list(candidate_actions.columns)].tolist() for a in candidate_actions.index}
    reference_mean_regret_matched = {a: float(matched_regret_df.loc[a].mean()) for a in matched_regret_df.index}
    reference_mean_regret_shifted = {a: float(shifted_regret_df.loc[a].mean()) for a in shifted_regret_df.index}

    menus_matched, choice_matched, comps_matched = _load_bank(menu_run_dir, domain, "matched_deployment")
    all_invalid = {m: INVALID_ACTION_SENTINEL for m in menus_matched["menu_id"]}
    matched_scores = score_actions_on_bank(domain, menus_matched, choice_matched, comps_matched, all_invalid)

    record = evaluate_llm_agent(
        agent_id="ALL-INVALID-LLM", domain=domain,
        selected_menu_signature=[INVALID_ACTION_SENTINEL] * len(candidate_actions.columns),
        reference_signatures=reference_signatures,
        reference_mean_regret_matched=reference_mean_regret_matched, reference_mean_regret_shifted=reference_mean_regret_shifted,
        matched_scores=matched_scores, shifted_scores=matched_scores,
        frozen_threshold=0.5, frozen_threshold_status="frozen",
    )
    assert record.actual_regret == 1.0  # every menu scored invalid -> maximum regret throughout
    assert record.num_invalid_menus_matched == len(menus_matched)


# --- Structural leakage guard --------------------------------------------------


def test_llm_analysis_module_never_imports_selection_or_calibration_functions():
    """Static/structural guard: rulereveal.llm_analysis must have no
    import of J2 pair-weight/distance code, J3 selection code, or
    novelty's threshold-SELECTION functions -- confirming, at the source-
    code level (not just by convention), that there is no possible code
    path for LLM data to reach reference-library selection, pair-weight
    estimation, or calibration/threshold calibration.
    """
    source = (REPO_ROOT / "src" / "rulereveal" / "llm_analysis.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported_names.add(node.module)
            for alias in node.names:
                imported_names.add(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)

    forbidden_modules = {"rulereveal.j2", "rulereveal.j3"}
    forbidden_functions = {
        "rulereveal.novelty.select_abstention_threshold",
        "rulereveal.novelty.select_abstention_threshold_by_max_mae",
    }
    assert not (imported_names & forbidden_modules), f"llm_analysis.py must never import {forbidden_modules}"
    assert not (imported_names & forbidden_functions), f"llm_analysis.py must never import {forbidden_functions}"


def test_llm_ingestion_module_never_imports_selection_or_calibration_functions():
    source = (REPO_ROOT / "src" / "rulereveal" / "llm_ingestion.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported_names.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)
    assert "rulereveal.j2" not in imported_names
    assert "rulereveal.j3" not in imported_names
