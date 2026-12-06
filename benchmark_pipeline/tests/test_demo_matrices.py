"""Tests for rulereveal.demo_matrices: the deterministic synthetic/demo
agent-matrix generator used for pipeline testing when the matrix producer's real
matrices are not yet available.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rulereveal.action_canonicalization import validate_canonical_action
from rulereveal.demo_matrices import (
    DATA_SOURCE_DEMO,
    DEMO_CALIBRATION_AGENTS,
    DEMO_REFERENCE_AGENTS,
    DEMO_TEST_AGENTS,
    MAX_DEMO_REFERENCE_AGENTS,
    MIN_DEMO_REFERENCE_AGENTS,
    generate_demo_matrices,
)
from rulereveal.j2_data import load_rule_reveal_data, validate_rule_reveal_data
from rulereveal.novelty import compute_novelty_scores, compute_predictions, select_abstention_threshold_by_max_mae
from rulereveal.schemas import BANKS, DOMAINS, MIN_ACCEPTED_CALIBRATION_COUNT
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
VALIDATE_HANDOFF_SCRIPT = REPO_ROOT / "portable_validator" / "validate_handoff.py"
NUM_MENUS = 6


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("demo_matrices_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "70707", "--num-menus", str(NUM_MENUS), "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture()
def demo_matrix_dir(tmp_path, menu_run_dir) -> Path:
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, matrix_dir)
    return matrix_dir


def test_generate_demo_matrices_writes_full_bundle(demo_matrix_dir):
    assert (demo_matrix_dir / "reference_agents.csv").exists()
    assert (demo_matrix_dir / "manifest.json").exists()
    assert (demo_matrix_dir / "agent_registry.csv").exists()
    for domain in DOMAINS:
        for bank in BANKS:
            bank_dir = demo_matrix_dir / domain / bank
            assert (bank_dir / "actions.csv").exists()
            assert (bank_dir / "regret.csv").exists()
            assert (bank_dir / "raw_regret.csv").exists()


def test_manifest_records_demo_provenance(demo_matrix_dir, menu_run_dir):
    manifest = json.loads((demo_matrix_dir / "manifest.json").read_text(encoding="utf-8"))
    menu_manifest = json.loads((menu_run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_source"] == DATA_SOURCE_DEMO
    assert manifest["run_id"] == demo_matrix_dir.name
    assert manifest["full_config_hash"] == menu_manifest["full_config_hash"]
    assert "matrix_schema_version" in manifest
    assert "generated_at" in manifest


def test_reference_agents_csv_has_all_named_demo_agents(demo_matrix_dir):
    df = pd.read_csv(demo_matrix_dir / "reference_agents.csv")
    assert len(df) == MAX_DEMO_REFERENCE_AGENTS
    assert set(df["agent_id"]) == {a.agent_id for a in DEMO_REFERENCE_AGENTS}
    assert df["agent_index"].tolist() == list(range(MAX_DEMO_REFERENCE_AGENTS))
    assert abs(df["current_prior"].sum() - 1.0) < 1e-9


def test_num_reference_agents_can_be_restricted(menu_run_dir, tmp_path):
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    summary = generate_demo_matrices(menu_run_dir, matrix_dir, num_reference_agents=3, num_calibration_agents=0, num_test_agents=0)
    assert summary["num_agents"] == 3
    df = pd.read_csv(matrix_dir / "reference_agents.csv")
    assert len(df) == 3


def test_num_reference_agents_out_of_range_rejected(menu_run_dir, tmp_path):
    with pytest.raises(ValueError, match="num_reference_agents"):
        generate_demo_matrices(menu_run_dir, tmp_path / "matrices" / menu_run_dir.name, num_reference_agents=1)
    with pytest.raises(ValueError, match="num_reference_agents"):
        generate_demo_matrices(
            menu_run_dir, tmp_path / "matrices2" / menu_run_dir.name, num_reference_agents=MAX_DEMO_REFERENCE_AGENTS + 1,
        )


def test_calibration_and_test_agent_counts_can_be_restricted(menu_run_dir, tmp_path):
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    summary = generate_demo_matrices(menu_run_dir, matrix_dir, num_calibration_agents=1, num_test_agents=2)
    assert summary["num_calibration_agents"] == 1
    assert summary["num_test_agents"] == 2
    assert len(summary["calibration_agent_ids"]) == 1
    assert len(summary["test_agent_ids"]) == 2


def test_partial_split_generation_writes_only_requested_splits(menu_run_dir, tmp_path):
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    summary = generate_demo_matrices(menu_run_dir, matrix_dir, splits=("calibration", "test"))
    assert not (matrix_dir / "reference_agents.csv").exists()
    assert not (matrix_dir / "subset" / "candidate" / "actions.csv").exists()
    assert (matrix_dir / "subset" / "candidate" / "evaluation_actions.csv").exists()
    assert (matrix_dir / "subset" / "matched_deployment" / "evaluation_deployment_regret.csv").exists()
    manifest = json.loads((matrix_dir / "manifest.json").read_text())
    assert manifest["data_source_by_split"] == {"calibration": DATA_SOURCE_DEMO, "test": DATA_SOURCE_DEMO}
    assert summary["splits_written"] == ["calibration", "test"]


def test_actions_are_canonical_and_reference_real_menu_items(demo_matrix_dir, menu_run_dir):
    for domain in DOMAINS:
        bank_dir = demo_matrix_dir / domain / "candidate"
        actions_df = pd.read_csv(bank_dir / "actions.csv")
        menu_dir = menu_run_dir / "candidate" / domain
        if domain == "subset":
            choice_df = pd.read_csv(menu_dir / "items.csv")
            choice_col = "item_id"
        else:
            choice_df = pd.read_csv(menu_dir / "jobs.csv")
            choice_col = "job_id"
        choice_ids_by_menu = {mid: set(g[choice_col]) for mid, g in choice_df.groupby("menu_id")}

        menu_ids = [c for c in actions_df.columns if c != "agent_id"]
        for _, row in actions_df.iterrows():
            for menu_id in menu_ids:
                cell = row[menu_id]
                assert isinstance(cell, str) and cell.strip() != ""
                validate_canonical_action(cell, domain, valid_choice_ids=choice_ids_by_menu[menu_id])


def test_regret_is_normalized_and_in_bounds(demo_matrix_dir):
    for domain in DOMAINS:
        for bank in BANKS:
            regret_df = pd.read_csv(demo_matrix_dir / domain / bank / "regret.csv")
            values = regret_df.iloc[:, 1:].to_numpy(dtype=float)
            assert (values >= 0).all()
            assert (values <= 1).all()


def test_raw_regret_nonnegative(demo_matrix_dir):
    for domain in DOMAINS:
        for bank in BANKS:
            raw_df = pd.read_csv(demo_matrix_dir / domain / bank / "raw_regret.csv")
            values = raw_df.iloc[:, 1:].to_numpy(dtype=float)
            assert (values >= 0).all()


def test_agents_disagree_at_least_somewhere(demo_matrix_dir):
    # Distinct policies must actually produce distinct choices somewhere --
    # otherwise J2's distance computation would have nothing to measure.
    actions_df = pd.read_csv(demo_matrix_dir / "subset" / "candidate" / "actions.csv")
    menu_cols = [c for c in actions_df.columns if c != "agent_id"]
    distinct_choice_sets = actions_df[menu_cols].apply(lambda col: col.nunique(), axis=0)
    assert (distinct_choice_sets > 1).any()


def test_demo_matrices_validate_via_internal_loader(demo_matrix_dir, menu_run_dir):
    data = load_rule_reveal_data(menu_run_dir, demo_matrix_dir)
    summary = validate_rule_reveal_data(data)
    assert summary["validated"] is True
    assert summary["num_agents"] == MAX_DEMO_REFERENCE_AGENTS


def test_demo_matrices_pass_the_standalone_handoff_validator(demo_matrix_dir, menu_run_dir):
    result = subprocess.run(
        [sys.executable, str(VALIDATE_HANDOFF_SCRIPT), "--matrix-run-dir", str(demo_matrix_dir), "--menu-run-dir", str(menu_run_dir)],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "VALID" in result.stdout


def test_matched_and_shifted_deployment_banks_both_populated(demo_matrix_dir):
    for domain in DOMAINS:
        matched = pd.read_csv(demo_matrix_dir / domain / "matched_deployment" / "actions.csv")
        shifted = pd.read_csv(demo_matrix_dir / domain / "shifted_deployment" / "actions.csv")
        assert len(matched.columns) > 1
        assert len(shifted.columns) > 1
        assert set(matched.columns) != set(shifted.columns)  # different menu IDs per bank


def test_agent_registry_marks_reference_calibration_and_test_splits(demo_matrix_dir):
    registry_df = pd.read_csv(demo_matrix_dir / "agent_registry.csv")
    assert set(registry_df["split"].unique()) == {"reference", "calibration", "test"}
    assert set(registry_df["domain"].unique()) == set(DOMAINS)
    reference_ids = set(registry_df.loc[registry_df["split"] == "reference", "agent_id"])
    assert reference_ids == {a.agent_id for a in DEMO_REFERENCE_AGENTS}
    calibration_ids = set(registry_df.loc[registry_df["split"] == "calibration", "agent_id"])
    assert calibration_ids == {a.agent_id for a in DEMO_CALIBRATION_AGENTS}
    test_ids = set(registry_df.loc[registry_df["split"] == "test", "agent_id"])
    assert test_ids == {a.agent_id for a in DEMO_TEST_AGENTS}


def test_calibration_and_test_agents_have_varied_novelty(demo_matrix_dir):
    # Some calibration agents must be low-novelty (the "twin"), some high
    # (adversarial) -- exercised through policy design, not manipulation.
    reference_actions = pd.read_csv(demo_matrix_dir / "subset" / "candidate" / "actions.csv").set_index("agent_id")
    evaluation_actions = pd.read_csv(demo_matrix_dir / "subset" / "candidate" / "evaluation_actions.csv").set_index("agent_id")
    twin_row = evaluation_actions.loc["DEMO-CAL-REWARD-TWIN"]
    reference_twin_row = reference_actions.loc["DEMO-REF-REWARD-FOCUSED"]
    adversarial_row = evaluation_actions.loc["DEMO-CAL-ADVERSARIAL"]
    twin_agreement = (twin_row == reference_twin_row).mean()
    adversarial_agreement = (adversarial_row == reference_twin_row).mean()
    assert twin_agreement > adversarial_agreement  # twin resembles the reference far more than the adversarial agent does


def test_deterministic_across_repeated_calls(menu_run_dir, tmp_path):
    dir_a = tmp_path / "a" / menu_run_dir.name
    dir_b = tmp_path / "b" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, dir_a, stochastic_seed=42)
    generate_demo_matrices(menu_run_dir, dir_b, stochastic_seed=42)
    for domain in DOMAINS:
        for bank in BANKS:
            a = pd.read_csv(dir_a / domain / bank / "actions.csv")
            b = pd.read_csv(dir_b / domain / bank / "actions.csv")
            pd.testing.assert_frame_equal(a, b)


def test_calibration_population_is_at_least_twelve(demo_matrix_dir):
    assert len(DEMO_CALIBRATION_AGENTS) >= 12


def test_test_population_is_at_least_eight(demo_matrix_dir):
    assert len(DEMO_TEST_AGENTS) >= 8


def test_calibration_population_has_represented_and_outside_family_variety():
    represented = {a.agent_family for a in DEMO_REFERENCE_AGENTS}
    represented_cal = [a for a in DEMO_CALIBRATION_AGENTS if a.agent_family in represented]
    outside_cal = [a for a in DEMO_CALIBRATION_AGENTS if a.agent_family not in represented]
    assert len(represented_cal) >= 2
    assert len(outside_cal) >= 2


def test_test_population_has_represented_and_outside_family_variety():
    represented = {a.agent_family for a in DEMO_REFERENCE_AGENTS}
    represented_test = [a for a in DEMO_TEST_AGENTS if a.agent_family in represented]
    outside_test = [a for a in DEMO_TEST_AGENTS if a.agent_family not in represented]
    assert len(represented_test) >= 2
    assert len(outside_test) >= 2


def _compute_calibration_threshold_result(matrix_dir, domain):
    ref_actions = pd.read_csv(matrix_dir / domain / "candidate" / "actions.csv").set_index("agent_id")
    cal_actions = pd.read_csv(matrix_dir / domain / "candidate" / "evaluation_actions.csv").set_index("agent_id")
    menu_ids = list(ref_actions.columns)
    reference_signatures = {a: ref_actions.loc[a, menu_ids].tolist() for a in ref_actions.index}
    cal_signatures = {a: cal_actions.loc[a, menu_ids].tolist() for a in cal_actions.index}

    registry = pd.read_csv(matrix_dir / "agent_registry.csv")
    registry_d = registry[registry["domain"] == domain]
    split_by_agent = dict(zip(registry_d["agent_id"], registry_d["split"]))
    represented_family_by_agent = {
        row["agent_id"]: str(row["represented_family"]).lower() == "true" for _, row in registry_d.iterrows()
    }

    matched_ref_regret = pd.read_csv(matrix_dir / domain / "matched_deployment" / "regret.csv").set_index("agent_id")
    matched_cal_regret = pd.read_csv(
        matrix_dir / domain / "matched_deployment" / "evaluation_deployment_regret.csv"
    ).set_index("agent_id")
    reference_mean_regret = {a: float(matched_ref_regret.loc[a].mean()) for a in matched_ref_regret.index}
    cal_actual_regret = {a: float(matched_cal_regret.loc[a].mean()) for a in matched_cal_regret.index}

    records = compute_novelty_scores(cal_signatures, reference_signatures, domain, split_by_agent, represented_family_by_agent)
    novelty_by_agent = {r.agent_id: r.novelty_score for r in records}
    predictions = compute_predictions(
        cal_signatures, reference_signatures, reference_mean_regret, cal_actual_regret,
        domain, split_by_agent, represented_family_by_agent,
    )
    predicted_regret = {p.agent_id: p.predicted_regret for p in predictions}
    return select_abstention_threshold_by_max_mae(novelty_by_agent, cal_actual_regret, predicted_regret)


def test_full_calibration_population_reaches_confirmed_threshold_success_path(menu_run_dir, tmp_path):
    # Requirement: at least one controlled scenario where >=10 calibration
    # agents are accepted with calibration MAE <= 0.05 -- the confirmed
    # rule's SUCCESSFUL path, which the original 4-agent population could
    # never reach (4 < MIN_ACCEPTED_CALIBRATION_COUNT regardless of error).
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    generate_demo_matrices(
        menu_run_dir, matrix_dir, num_calibration_agents=len(DEMO_CALIBRATION_AGENTS), num_test_agents=0,
    )
    for domain in DOMAINS:
        result = _compute_calibration_threshold_result(matrix_dir, domain)
        assert result["status"] == "threshold_found", f"{domain}: expected threshold_found, got {result}"
        assert result["num_accepted"] >= MIN_ACCEPTED_CALIBRATION_COUNT
        assert result["calibration_accepted_mae"] <= 0.05


def test_small_calibration_population_forces_abstain_all(menu_run_dir, tmp_path):
    # Requirement: preserve a controlled scenario where no threshold
    # qualifies and the correct outcome is abstain_all. Using only the
    # original first 4 calibration agents is a structural guarantee (their
    # count can never reach MIN_ACCEPTED_CALIBRATION_COUNT=10), independent
    # of any numeric tuning.
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, matrix_dir, num_calibration_agents=4, num_test_agents=0)
    for domain in DOMAINS:
        result = _compute_calibration_threshold_result(matrix_dir, domain)
        assert result["status"] == "abstain_all"
        assert result["threshold"] is None
        assert result["num_accepted"] < MIN_ACCEPTED_CALIBRATION_COUNT


def test_different_stochastic_seed_changes_stochastic_agent_only(menu_run_dir, tmp_path):
    dir_a = tmp_path / "a" / menu_run_dir.name
    dir_b = tmp_path / "b" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, dir_a, stochastic_seed=1)
    generate_demo_matrices(menu_run_dir, dir_b, stochastic_seed=2)
    a = pd.read_csv(dir_a / "subset" / "candidate" / "actions.csv").set_index("agent_id")
    b = pd.read_csv(dir_b / "subset" / "candidate" / "actions.csv").set_index("agent_id")
    # Any agent whose policy depends on stochastic_seed changes -- either
    # the literal "stochastic" policy (uniform-random among nonempty
    # feasible actions, see _choose_action) or any "_noisy" policy (a
    # seeded perturbation added to an otherwise-deterministic score, see
    # _noisy_perturbation). Every fully deterministic agent must not.
    seed_dependent_agent_ids = {
        agent.agent_id for agent in DEMO_REFERENCE_AGENTS
        if "stochastic" in agent.subset_policy or "noisy" in agent.subset_policy
        or "stochastic" in agent.scheduling_policy or "noisy" in agent.scheduling_policy
    }
    assert "DEMO-REF-STOCHASTIC-BASELINE" in seed_dependent_agent_ids
    assert len(seed_dependent_agent_ids) >= 2  # confirms the additional seed-dependent agents are actually present
    deterministic_agents = [aid for aid in a.index if aid not in seed_dependent_agent_ids]
    pd.testing.assert_frame_equal(a.loc[deterministic_agents], b.loc[deterministic_agents])
    for seed_dependent_id in seed_dependent_agent_ids:
        assert not a.loc[seed_dependent_id].equals(b.loc[seed_dependent_id]), f"{seed_dependent_id} did not change with stochastic_seed"
