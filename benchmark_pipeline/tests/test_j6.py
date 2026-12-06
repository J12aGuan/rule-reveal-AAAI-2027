"""Tests for src/rulereveal/j6.py: the unified experiment runner.

Uses a small generated menu run plus toy matrices (never the matrix producer's real
data), calling run_experiment() directly (not via subprocess) so
intermediate state is easy to assert on.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rulereveal.j2_data import load_reference_agents_csv, load_rule_reveal_data
from rulereveal.j6 import (
    BUDGET_CURVE_MAX,
    compute_expected_result_dir,
    compute_or_get_calibration_analysis,
    ensure_current_format_result,
    freeze_threshold,
    is_current_format_result,
    migrate_result_to_current_format,
    resolve_agent_priors,
    run_experiment,
    run_test_evaluation,
)
from rulereveal.validation import ValidationError
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from tests.toy_matrices import (
    write_toy_agent_registry,
    write_toy_evaluation_actions,
    write_toy_evaluation_deployment_regret,
    write_toy_matrices,
)

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6
NUM_AGENTS = 4

REQUIRED_OUTPUT_FILES = [
    "config.json", "validation.json", "selected_menus.csv", "selection_trace.csv", "budget_curve.csv",
    "method_summary.csv", "random_repetitions.csv",
    "runtime.json", "memory.json", "seed.txt", "source_snapshot.txt", "provenance.json",
]


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir),
            "--seed", "8080",
            "--num-menus", str(NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture()
def matrix_run_dir(tmp_path, menu_run_dir) -> Path:
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=13)
    return matrix_dir


def _basic_config(menu_run_dir: Path, matrix_run_dir: Path, output_dir: Path, **overrides) -> dict:
    config = {
        "menu_run_dir": str(menu_run_dir),
        "matrix_run_dir": str(matrix_run_dir),
        "output_dir": str(output_dir),
        "domain": "subset",
        "deployment_condition": "matched_deployment",
        "distance_type": "regret",
        "mode": "graded",
        "budget_max": 5,
        "seed": 100,
        "methods": [{"name": "rulereveal_direct"}, {"name": "rulereveal_lazy"}],
    }
    config.update(overrides)
    return config


# --- Happy path -----------------------------------------------------------------


def test_run_experiment_produces_all_required_files(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    for filename in REQUIRED_OUTPUT_FILES:
        assert (result_dir / filename).exists(), filename


def test_run_experiment_result_dir_under_run_id(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    assert menu_run_dir.name in str(result_dir)


def test_config_json_records_identity_fields(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    saved = json.loads((result_dir / "config.json").read_text())
    assert saved["run_id"] == menu_run_dir.name
    assert saved["domain"] == "subset"
    assert saved["deployment_condition"] == "matched_deployment"
    assert saved["input_hash"] == result_dir.name.replace("inputs_", "")


def test_config_json_never_writes_legacy_held_out_agent_ids(tmp_path, menu_run_dir, matrix_run_dir):
    # legacy_held_out_agent_ids was write-only in config.json (never
    # consumed there -- the Agent Data tab reads its own copy from
    # rulereveal.j2_data's matrix-validation summary instead) and has been
    # removed from this new result export. requires_split_assignment is
    # unrelated and stays.
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    saved = json.loads((result_dir / "config.json").read_text())
    assert "legacy_held_out_agent_ids" not in saved
    assert "requires_split_assignment" in saved


def test_direct_and_lazy_agree_on_selection(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    selected = pd.read_csv(result_dir / "selected_menus.csv")
    direct = selected[selected.method == "rulereveal_direct"]["menu_id"].tolist()
    lazy = selected[selected.method == "rulereveal_lazy"]["menu_id"].tolist()
    assert direct == lazy


def test_all_requested_methods_appear_in_method_summary(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results",
        methods=[
            {"name": "rulereveal_direct"}, {"name": "random", "num_repetitions": 3},
            {"name": "max_average_regret"}, {"name": "unweighted_disagreement"},
            {"name": "kcenter"}, {"name": "facility_location"},
        ],
    )
    result_dir = run_experiment(config)
    summary = pd.read_csv(result_dir / "method_summary.csv")
    assert set(summary["method"]) == {
        "rulereveal_direct", "random", "max_average_regret", "unweighted_disagreement", "kcenter", "facility_location",
    }


def test_budget_curve_covers_every_integer_prefix(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=5)
    result_dir = run_experiment(config)
    curve = pd.read_csv(result_dir / "budget_curve.csv")
    direct_budgets = sorted(curve[curve.method == "rulereveal_direct"]["budget"].tolist())
    # rulereveal_direct is one of the three methods extended through
    # BUDGET_CURVE_MAX regardless of the study's own (smaller) configured
    # budget_max -- see rulereveal.j6._BUDGET_CURVE_EXTENDED_METHODS.
    assert direct_budgets == list(range(BUDGET_CURVE_MAX + 1))


def test_random_repetitions_recorded(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", methods=[{"name": "random", "num_repetitions": 7}])
    result_dir = run_experiment(config)
    reps = pd.read_csv(result_dir / "random_repetitions.csv")
    # One row per (repetition, budget) -- Work Packet J7's repetition-level
    # outcome export, not one row per repetition.
    assert reps["repetition"].nunique() == 7
    assert reps["seed"].nunique() == 7
    assert {"budget", "weighted_pair_coverage", "normalized_weighted_coverage", "residual_weighted_ambiguity"} <= set(reps.columns)
    # Every repetition reports the same set of budgets (0..budget_max).
    budgets_per_repetition = reps.groupby("repetition")["budget"].apply(lambda s: tuple(sorted(s)))
    assert budgets_per_repetition.nunique() == 1


def test_budget_curve_has_ci_columns_populated_only_for_random(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results",
        methods=[{"name": "rulereveal_direct"}, {"name": "random", "num_repetitions": 5}],
    )
    result_dir = run_experiment(config)
    curve = pd.read_csv(result_dir / "budget_curve.csv")
    assert "ci_lower" in curve.columns and "ci_upper" in curve.columns
    direct_rows = curve[curve.method == "rulereveal_direct"]
    random_rows = curve[curve.method == "random"]
    assert direct_rows["ci_lower"].isna().all()
    assert random_rows["ci_lower"].notna().any()
    assert (random_rows.dropna(subset=["ci_lower", "ci_upper"])["ci_lower"] <= random_rows.dropna(subset=["ci_lower", "ci_upper"])["ci_upper"]).all()


# --- Result identity ---------------------------------------------------------


def test_identical_config_reuses_same_result_dir(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    dir_a = run_experiment(config)
    dir_b = run_experiment(dict(config))
    assert dir_a == dir_b


def test_different_seed_gets_different_result_dir(tmp_path, menu_run_dir, matrix_run_dir):
    config_a = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", seed=1)
    config_b = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", seed=2)
    dir_a = run_experiment(config_a)
    dir_b = run_experiment(config_b)
    assert dir_a != dir_b
    assert dir_a.exists() and dir_b.exists()  # neither run overwrote the other


def test_different_methods_get_different_result_dir(tmp_path, menu_run_dir, matrix_run_dir):
    config_a = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", methods=[{"name": "rulereveal_direct"}])
    config_b = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", methods=[{"name": "random", "num_repetitions": 3}])
    dir_a = run_experiment(config_a)
    dir_b = run_experiment(config_b)
    assert dir_a != dir_b


def test_different_domain_gets_different_result_dir(tmp_path, menu_run_dir, matrix_run_dir):
    config_a = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", domain="subset")
    config_b = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", domain="scheduling")
    dir_a = run_experiment(config_a)
    dir_b = run_experiment(config_b)
    assert dir_a != dir_b


def test_changed_matrix_content_gets_new_result_dir_and_preserves_old(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    dir_a = run_experiment(config)

    path = matrix_run_dir / "subset" / "candidate" / "regret.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "0.999999"
    df.to_csv(path, index=False)

    dir_b = run_experiment(config)
    assert dir_a != dir_b
    assert dir_a.exists()  # old result preserved, not overwritten


# --- Threshold mode -----------------------------------------------------------


def test_threshold_mode_requires_epsilon(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", mode="threshold")
    with pytest.raises(ValidationError, match="epsilon is required"):
        run_experiment(config)


def test_graded_mode_rejects_epsilon(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", mode="graded", epsilon=0.1)
    with pytest.raises(ValidationError, match="must not be given"):
        run_experiment(config)


def test_threshold_mode_runs_with_epsilon(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", mode="threshold", epsilon=0.2)
    result_dir = run_experiment(config)
    saved = json.loads((result_dir / "config.json").read_text())
    assert saved["epsilon"] == 0.2
    assert "eps_0.2000" in str(result_dir)


# --- Config validation ----------------------------------------------------------


def test_missing_required_key_rejected(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    del config["domain"]
    with pytest.raises(ValidationError, match="missing required keys"):
        run_experiment(config)


def test_unknown_method_rejected(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", methods=[{"name": "bogus_method"}])
    with pytest.raises(ValidationError, match="unknown method"):
        run_experiment(config)


def test_empty_methods_rejected(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", methods=[])
    with pytest.raises(ValidationError, match="nonempty list"):
        run_experiment(config)


def test_invalid_data_contract_rejected(tmp_path, menu_run_dir, matrix_run_dir):
    (matrix_run_dir / "subset" / "candidate" / "regret.csv").unlink()
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    with pytest.raises(ValidationError):
        run_experiment(config)


# --- compute_expected_result_dir (server cache-check support) -------------------


def test_compute_expected_result_dir_matches_actual_run(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    predicted = compute_expected_result_dir(config)
    actual = run_experiment(config)
    assert predicted == actual


def test_compute_expected_result_dir_never_creates_files(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    config = _basic_config(menu_run_dir, matrix_run_dir, output_dir)
    predicted = compute_expected_result_dir(config)
    assert not predicted.exists()
    assert not output_dir.exists()


# --- Legacy held-out Stage-A output files: removed entirely, never written -------


def test_run_experiment_never_writes_legacy_heldout_stage_a_files(tmp_path, menu_run_dir, matrix_run_dir):
    """The legacy, always-empty Stage-A-level heldout_predictions.csv/
    novelty_scores.csv/risk_coverage.csv are no longer written at all --
    the current workflow's own calibration_novelty_scores.csv/
    calibration_risk_coverage.csv (nested under calibration/<id>/) are a
    completely different, non-legacy artifact.
    """
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    for legacy_filename in ("heldout_predictions.csv", "novelty_scores.csv", "risk_coverage.csv"):
        assert not (result_dir / legacy_filename).exists(), legacy_filename
    saved = json.loads((result_dir / "config.json").read_text())
    assert "novelty_status" not in saved


# --- Stage B/C: calibration analysis, threshold freeze, test evaluation ---------


def _write_evaluation_fixtures(
    matrix_run_dir: Path, domain: str, deployment_condition: str,
    calibration_agent_ids: list[str], test_agent_ids: list[str],
    reference_agent_ids: list[str], seed: int = 7,
) -> None:
    write_toy_agent_registry(
        matrix_run_dir, reference_agent_ids, calibration_agent_ids=calibration_agent_ids, test_agent_ids=test_agent_ids,
    )
    all_evaluation_agents = calibration_agent_ids + test_agent_ids
    write_toy_evaluation_actions(matrix_run_dir, domain, all_evaluation_agents, seed=seed)
    write_toy_evaluation_deployment_regret(matrix_run_dir, domain, deployment_condition, all_evaluation_agents, seed=seed)


def _run_stage_a_and_load_data(menu_run_dir: Path, matrix_run_dir: Path, tmp_path: Path, **overrides):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", **overrides)
    result_dir = run_experiment(config)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    return result_dir, data, config


def test_calibration_analysis_not_available_without_calibration_agents(tmp_path, menu_run_dir, matrix_run_dir):
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name},
    )
    assert analysis["status"] == "not_available"
    assert "reason" in analysis


def test_calibration_analysis_computed_end_to_end(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002"], ["TEST-001"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name},
    )
    assert analysis["status"] == "computed"
    assert analysis["num_calibration_agents"] == 2
    novelty_scores = pd.read_csv(analysis["analysis_dir"] / "calibration_novelty_scores.csv")
    assert set(novelty_scores["agent_id"]) == {"CAL-001", "CAL-002"}
    predictions = pd.read_csv(analysis["analysis_dir"] / "calibration_predictions.csv")
    assert (predictions["prediction_error"] >= 0).all()
    risk_coverage = pd.read_csv(analysis["analysis_dir"] / "calibration_risk_coverage.csv")
    assert not risk_coverage.empty


def test_calibration_analysis_is_content_addressed_and_never_overwritten(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001"], ["TEST-001"], reference_agent_ids, seed=1,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis_a = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name},
    )
    assert analysis_a["status"] == "computed"
    old_dir = analysis_a["analysis_dir"]
    old_predictions = pd.read_csv(old_dir / "calibration_predictions.csv")

    # Change ONLY calibration data (different seed -> different action/regret values).
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001"], ["TEST-001"], reference_agent_ids, seed=99,
    )
    data2 = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    analysis_b = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data2, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name},
    )
    assert analysis_b["calibration_analysis_id"] != analysis_a["calibration_analysis_id"]
    # The OLD analysis directory must still exist, untouched.
    assert old_dir.is_dir()
    pd.testing.assert_frame_equal(pd.read_csv(old_dir / "calibration_predictions.csv"), old_predictions)


def test_freeze_threshold_is_idempotent_and_confirmed_at_primary_tolerance(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002", "CAL-003"], ["TEST-001"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name},
    )
    frozen_a = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"])
    assert frozen_a["already_frozen"] is False
    # Default maximum_calibration_mae is now the confirmed primary tolerance
    # (0.05) -- freezing at it is labeled "confirmed_primary".
    assert frozen_a["rule_status"] == "confirmed_primary"
    assert frozen_a["minimum_accepted_count"] == 10

    frozen_b = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"])
    assert frozen_b["already_frozen"] is True
    assert frozen_b["frozen_threshold_id"] == frozen_a["frozen_threshold_id"]


def test_freeze_threshold_at_sensitivity_tolerance_is_confirmed_sensitivity(tmp_path, menu_run_dir, matrix_run_dir):
    # freeze_threshold() itself (the core function) still accepts any
    # tolerance -- only the HTTP freeze endpoint enforces "0.05 only" (see
    # test_server.py::test_freeze_threshold_rejects_non_primary_tolerance).
    # At a confirmed sensitivity tolerance (0.10), rule_status is
    # "confirmed_sensitivity" -- the senior author confirmed all three
    # tolerances (0.025/0.05/0.10), not just the primary one.
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002", "CAL-003"], ["TEST-001"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=0.10,
    )
    frozen = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"], maximum_calibration_mae=0.10)
    assert frozen["rule_status"] == "confirmed_sensitivity"
    assert frozen["minimum_accepted_count"] == 10


def test_freeze_threshold_at_truly_out_of_band_tolerance_is_provisional(tmp_path, menu_run_dir, matrix_run_dir):
    # A tolerance outside the confirmed set entirely (neither 0.025, 0.05,
    # nor 0.10) is the only case that still yields "provisional_pending_approval".
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002", "CAL-003"], ["TEST-001"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=0.20,
    )
    frozen = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"], maximum_calibration_mae=0.20)
    assert frozen["rule_status"] == "provisional_pending_approval"


def test_unfreeze_threshold_clears_active_pointer_without_deleting_artifact(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002"], ["TEST-001"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=1.0,
    )
    frozen = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"])
    threshold_path = frozen["threshold_dir"] / "abstention_threshold.json"
    assert threshold_path.is_file()
    before_bytes = threshold_path.read_bytes()

    from rulereveal.j6 import unfreeze_threshold

    result = unfreeze_threshold(result_dir, analysis["calibration_analysis_id"])
    assert result["status"] == "unfrozen"
    assert result["previous_frozen_threshold_id"] == frozen["frozen_threshold_id"]

    # The immutable artifact is completely untouched on disk.
    assert threshold_path.is_file()
    assert threshold_path.read_bytes() == before_bytes

    # Unfreezing an already-unfrozen calibration analysis is a harmless no-op.
    result2 = unfreeze_threshold(result_dir, analysis["calibration_analysis_id"])
    assert result2["status"] == "unfrozen"
    assert result2["previous_frozen_threshold_id"] is None


def test_run_test_evaluation_accept_abstain_end_to_end(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002"], ["TEST-001", "TEST-002"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=1.0,  # generous, so it actually freezes
    )
    assert analysis["status"] == "computed"
    frozen = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"])
    threshold_dir = frozen["threshold_dir"]

    result = run_test_evaluation(
        result_dir, "rulereveal_direct", threshold_dir, frozen["frozen_threshold_id"],
        data, config["domain"], config["deployment_condition"],
    )
    assert result["status"] == "computed"
    assert result["num_test_agents"] == 2
    assert result["num_accepted"] + result["num_abstained"] == 2
    decisions = pd.read_csv(result["test_dir"] / "test_abstention_decisions.csv")
    assert set(decisions["decision"]) <= {"accept", "abstain"}


def test_run_test_evaluation_blocked_when_threshold_stale(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001"], ["TEST-001"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=1.0,
    )
    frozen = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"])
    threshold_dir = frozen["threshold_dir"]

    # Corrupt the frozen artifact's own recorded selected_menu_checksum to
    # simulate "the benchmark changed since this was frozen".
    threshold_path = threshold_dir / "abstention_threshold.json"
    payload = json.loads(threshold_path.read_text())
    payload["selected_menu_checksum"] = "not-the-real-checksum"
    threshold_path.write_text(json.dumps(payload))

    result = run_test_evaluation(
        result_dir, "rulereveal_direct", threshold_dir, frozen["frozen_threshold_id"],
        data, config["domain"], config["deployment_condition"],
    )
    assert result["status"] == "blocked"
    assert "stale" in result["reason"]


def test_test_evaluation_id_changes_when_test_data_changes_but_threshold_unchanged(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002"], ["TEST-001"], reference_agent_ids, seed=3,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=1.0,
    )
    frozen = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"])
    threshold_dir = frozen["threshold_dir"]

    result_a = run_test_evaluation(
        result_dir, "rulereveal_direct", threshold_dir, frozen["frozen_threshold_id"], data,
        config["domain"], config["deployment_condition"],
    )

    # Change ONLY test-agent data -- calibration/threshold must be untouched.
    write_toy_evaluation_actions(matrix_run_dir, "subset", ["CAL-001", "CAL-002", "TEST-001"], seed=123)
    write_toy_evaluation_deployment_regret(matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002", "TEST-001"], seed=123)
    data2 = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    result_b = run_test_evaluation(
        result_dir, "rulereveal_direct", threshold_dir, frozen["frozen_threshold_id"], data2,
        config["domain"], config["deployment_condition"],
    )

    assert result_b["test_evaluation_id"] != result_a["test_evaluation_id"]
    assert result_b["frozen_threshold_id"] == result_a["frozen_threshold_id"] == frozen["frozen_threshold_id"]
    # The OLD test evaluation directory is untouched.
    assert result_a["test_dir"].is_dir()


def test_abstain_all_threshold_is_null_and_never_accepts_a_zero_novelty_agent(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001"], ["TEST-001"], reference_agent_ids,
    )
    # Force a zero-novelty calibration agent with a huge prediction error, so
    # NO threshold (including the smallest/zero one) satisfies a tiny MAE cap.
    candidate_actions = pd.read_csv(matrix_run_dir / "subset" / "candidate" / "actions.csv")
    evaluation_actions_path = matrix_run_dir / "subset" / "candidate" / "evaluation_actions.csv"
    evaluation_actions_df = pd.read_csv(evaluation_actions_path)
    for col in evaluation_actions_df.columns[1:]:
        evaluation_actions_df.loc[evaluation_actions_df["agent_id"] == "CAL-001", col] = candidate_actions.iloc[0][col]
    evaluation_actions_df.to_csv(evaluation_actions_path, index=False)

    regret_path = matrix_run_dir / "subset" / "matched_deployment" / "evaluation_deployment_regret.csv"
    regret_df = pd.read_csv(regret_path)
    for col in regret_df.columns[1:]:
        regret_df.loc[regret_df["agent_id"] == "CAL-001", col] = 1.0  # far from any reference agent's own regret
    regret_df.to_csv(regret_path, index=False)

    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=0.001,
    )
    frozen = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"])
    assert frozen["status"] == "abstain_all"
    assert frozen["threshold"] is None

    result = run_test_evaluation(
        result_dir, "rulereveal_direct", frozen["threshold_dir"], frozen["frozen_threshold_id"], data,
        config["domain"], config["deployment_condition"],
    )
    assert result["status"] == "computed"
    assert result["num_accepted"] == 0  # every test agent abstains, even a hypothetical zero-novelty one


# --- Leakage: calibration/test agents can never affect Stage A selection --------


def test_calibration_and_test_data_never_changes_stage_a_selection(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results_a")
    result_dir_a = run_experiment(config)
    selected_a = pd.read_csv(result_dir_a / "selected_menus.csv")

    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002"], ["TEST-001"], reference_agent_ids,
    )
    config_b = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results_b")
    result_dir_b = run_experiment(config_b)
    selected_b = pd.read_csv(result_dir_b / "selected_menus.csv")

    pd.testing.assert_frame_equal(selected_a, selected_b)
    non_timing_columns = ["method", "num_selected", "final_weighted_pair_coverage", "requested_budget_max", "final_step", "stopping_reason"]
    method_summary_a = pd.read_csv(result_dir_a / "method_summary.csv")[non_timing_columns]
    method_summary_b = pd.read_csv(result_dir_b / "method_summary.csv")[non_timing_columns]
    pd.testing.assert_frame_equal(method_summary_a, method_summary_b)


def test_actions_csv_with_extra_calibration_agent_row_is_rejected(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001"], [], reference_agent_ids,
    )
    # Sneak a calibration agent's row directly into actions.csv (the
    # reference-only file) -- this must be rejected by validate_matrix_labels,
    # never silently accepted as an extra reference agent.
    actions_path = matrix_run_dir / "subset" / "candidate" / "actions.csv"
    actions_df = pd.read_csv(actions_path)
    evaluation_row = pd.read_csv(matrix_run_dir / "subset" / "candidate" / "evaluation_actions.csv")
    extra_row = evaluation_row[evaluation_row["agent_id"] == "CAL-001"]
    pd.concat([actions_df, extra_row], ignore_index=True).to_csv(actions_path, index=False)

    with pytest.raises(ValidationError):
        run_experiment(_basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results"))


def test_j3_selection_functions_have_no_agent_split_parameter():
    import inspect

    from rulereveal.j3 import rulereveal_greedy, rulereveal_lazy

    for fn in (rulereveal_greedy, rulereveal_lazy):
        params = set(inspect.signature(fn).parameters)
        assert not any("agent" in p or "split" in p for p in params)


# --- Reference-agent prior overrides -------------------------------------------


def _uniform_priors(matrix_run_dir: Path) -> dict:
    ref_df = pd.read_csv(matrix_run_dir / "reference_agents.csv")
    n = len(ref_df)
    return {agent_id: 1.0 / n for agent_id in ref_df["agent_id"]}


def test_default_priors_used_when_no_override(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    config_out = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
    assert config_out["priors_source"] == "reference_agents_csv"
    ref_df = pd.read_csv(matrix_run_dir / "reference_agents.csv")
    expected = dict(zip(ref_df["agent_id"], ref_df["current_prior"]))
    assert config_out["priors_used"] == pytest.approx(expected)


def test_custom_priors_recorded_and_used(tmp_path, menu_run_dir, matrix_run_dir):
    priors = _uniform_priors(matrix_run_dir)
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", reference_priors=priors)
    result_dir = run_experiment(config)
    config_out = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
    assert config_out["priors_source"] == "custom"
    assert config_out["priors_used"] == pytest.approx(priors)


def test_priors_with_wrong_agent_set_rejected(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results",
        reference_priors={"NOT-A-REAL-AGENT": 1.0},
    )
    with pytest.raises(ValidationError, match="reference_priors must specify exactly"):
        run_experiment(config)


def test_priors_not_summing_to_one_rejected_by_validate_experiment_config(tmp_path, menu_run_dir, matrix_run_dir):
    from rulereveal.j6 import validate_experiment_config

    priors = _uniform_priors(matrix_run_dir)
    first_key = next(iter(priors))
    priors[first_key] = priors[first_key] + 0.5  # break the sum
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", reference_priors=priors)
    with pytest.raises(ValidationError, match="sum to"):
        validate_experiment_config(config)


def test_negative_prior_rejected_by_validate_experiment_config(tmp_path, menu_run_dir, matrix_run_dir):
    from rulereveal.j6 import validate_experiment_config

    priors = _uniform_priors(matrix_run_dir)
    first_key = next(iter(priors))
    priors[first_key] = -0.1
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", reference_priors=priors)
    with pytest.raises(ValidationError, match="nonnegative"):
        validate_experiment_config(config)


def test_different_priors_produce_different_expected_result_dirs(tmp_path, menu_run_dir, matrix_run_dir):
    uniform = _uniform_priors(matrix_run_dir)
    ref_df = pd.read_csv(matrix_run_dir / "reference_agents.csv")
    n = len(ref_df)
    skewed = {agent_id: (0.7 if i == 0 else 0.3 / (n - 1)) for i, agent_id in enumerate(ref_df["agent_id"])}

    config_uniform = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", reference_priors=uniform)
    config_skewed = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", reference_priors=skewed)
    assert compute_expected_result_dir(config_uniform) != compute_expected_result_dir(config_skewed)


def test_priors_affect_pair_weights_and_therefore_the_published_result(tmp_path, menu_run_dir, matrix_run_dir):
    ref_df = pd.read_csv(matrix_run_dir / "reference_agents.csv")
    n = len(ref_df)
    uniform = {agent_id: 1.0 / n for agent_id in ref_df["agent_id"]}
    skewed = {agent_id: (0.85 if i == 0 else 0.15 / (n - 1)) for i, agent_id in enumerate(ref_df["agent_id"])}

    dir_uniform = run_experiment(_basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results_a", reference_priors=uniform))
    dir_skewed = run_experiment(_basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results_b", reference_priors=skewed))
    assert dir_uniform != dir_skewed

    curve_uniform = pd.read_csv(dir_uniform / "budget_curve.csv")
    curve_skewed = pd.read_csv(dir_skewed / "budget_curve.csv")
    # A materially different prior distribution over only 4 agents should
    # be reflected somewhere in the resulting weighted-coverage curve --
    # not necessarily every row, but not a byte-identical curve either.
    assert not curve_uniform["weighted_pair_coverage"].equals(curve_skewed["weighted_pair_coverage"])


# --- Stopping reason / requested-budget / selection trace (Run RuleReveal audit fix) --------


def test_rulereveal_saturates_before_requested_budget_with_correct_stopping_reason(tmp_path, menu_run_dir, matrix_run_dir):
    """The exact audited scenario: requested budget 8, RuleReveal genuinely
    stops after 1 menu because no further menu adds pair coverage -- and
    this must now be visible in method_summary.csv, not just inferable.
    rulereveal_direct's OWN requested_budget_max is BUDGET_CURVE_MAX (it is
    one of the three methods always extended for budget-curve reporting --
    see _BUDGET_CURVE_EXTENDED_METHODS), never the outer config budget_max.
    """
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8, methods=[{"name": "rulereveal_direct"}],
    )
    result_dir = run_experiment(config)
    summary = pd.read_csv(result_dir / "method_summary.csv").iloc[0]
    assert summary["requested_budget_max"] == BUDGET_CURVE_MAX
    assert summary["num_selected"] == 1
    assert summary["final_step"] == 1
    assert summary["stopping_reason"] == "zero_marginal_gain"


def test_stopping_reason_distinguishes_budget_reached_from_zero_marginal_gain(tmp_path, menu_run_dir, matrix_run_dir):
    """max_average_regret at budget_max=1 never gets the chance to try (and
    reject) a second menu, so it must be labeled "budget_reached" -- it is
    never extended through BUDGET_CURVE_MAX (see
    _BUDGET_CURVE_EXTENDED_METHODS), so its requested budget really is 1.
    rulereveal_direct, by contrast, is always run through at least
    BUDGET_CURVE_MAX regardless of the requested budget_max, and genuinely
    stops after 1 menu on this fixture because no further menu adds pair
    coverage -- "zero_marginal_gain" -- these are genuinely different
    situations even though num_selected is 1 in both cases.
    """
    tight = run_experiment(_basic_config(menu_run_dir, matrix_run_dir, tmp_path / "tight", budget_max=1, methods=[{"name": "max_average_regret"}]))
    loose = run_experiment(_basic_config(menu_run_dir, matrix_run_dir, tmp_path / "loose", budget_max=8, methods=[{"name": "rulereveal_direct"}]))
    tight_summary = pd.read_csv(tight / "method_summary.csv").iloc[0]
    loose_summary = pd.read_csv(loose / "method_summary.csv").iloc[0]
    assert tight_summary["num_selected"] == loose_summary["num_selected"] == 1
    assert tight_summary["stopping_reason"] == "budget_reached"
    assert loose_summary["stopping_reason"] == "zero_marginal_gain"


def test_unweighted_disagreement_stopping_reason_is_captured(tmp_path, menu_run_dir, matrix_run_dir):
    """unweighted_disagreement is a thin uniform-weight call into the same
    greedy as RuleReveal (rulereveal.j5.unweighted_disagreement) and already
    computes its own stopping_reason -- this must now reach method_summary,
    not be silently dropped in _run_one_method.
    """
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8, methods=[{"name": "unweighted_disagreement"}])
    result_dir = run_experiment(config)
    summary = pd.read_csv(result_dir / "method_summary.csv").iloc[0]
    assert summary["stopping_reason"] in ("zero_marginal_gain", "budget_reached")


def test_baselines_without_early_stopping_get_budget_reached(tmp_path, menu_run_dir, matrix_run_dir):
    """max_average_regret/kcenter/facility_location have no early-stop
    concept and are never extended through BUDGET_CURVE_MAX (see
    _BUDGET_CURVE_EXTENDED_METHODS) -- with budget_max well under the
    candidate count, they must always be classified "budget_reached",
    derived purely from already-known counts, never a new algorithmic
    decision. random IS one of the extended methods, so its own
    num_selected/stopping_reason reflect its actual (larger) run budget,
    checked separately below rather than assumed equal to the other three.
    """
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=3,
        methods=[
            {"name": "random", "num_repetitions": 2}, {"name": "max_average_regret"},
            {"name": "kcenter"}, {"name": "facility_location"},
        ],
    )
    result_dir = run_experiment(config)
    summary = pd.read_csv(result_dir / "method_summary.csv").set_index("method")
    for method in ("max_average_regret", "kcenter", "facility_location"):
        assert summary.loc[method, "num_selected"] == 3
        assert summary.loc[method, "stopping_reason"] == "budget_reached"
    random_row = summary.loc["random"]
    assert random_row["requested_budget_max"] == BUDGET_CURVE_MAX
    assert random_row["num_selected"] <= BUDGET_CURVE_MAX
    if random_row["stopping_reason"] == "budget_reached":
        assert random_row["num_selected"] == BUDGET_CURVE_MAX
    else:
        assert random_row["stopping_reason"] == "no_more_candidates"
        assert random_row["num_selected"] < BUDGET_CURVE_MAX


def test_different_budget_max_gets_different_result_dir(tmp_path, menu_run_dir, matrix_run_dir):
    dir_1 = compute_expected_result_dir(_basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=1))
    dir_4 = compute_expected_result_dir(_basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=4))
    dir_8 = compute_expected_result_dir(_basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8))
    assert len({dir_1, dir_4, dir_8}) == 3


def test_selection_trace_csv_created_with_one_row_per_real_step(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8,
        methods=[{"name": "rulereveal_direct"}, {"name": "random", "num_repetitions": 2}],
    )
    result_dir = run_experiment(config)
    trace = pd.read_csv(result_dir / "selection_trace.csv")
    summary = pd.read_csv(result_dir / "method_summary.csv").set_index("method")

    for method in ("rulereveal_direct", "random"):
        method_rows = trace[trace.method == method].sort_values("step")
        assert len(method_rows) == summary.loc[method, "num_selected"]
        assert method_rows["step"].tolist() == list(range(1, len(method_rows) + 1))
        # exactly one row (the last) is marked as the final step, and only
        # that row carries the stopping reason
        assert method_rows["is_final_step"].tolist() == [False] * (len(method_rows) - 1) + [True]
        assert method_rows.iloc[-1]["stopping_reason"] == summary.loc[method, "stopping_reason"]
        assert method_rows.iloc[:-1]["stopping_reason"].fillna("").eq("").all()


def test_selection_trace_matches_selected_menus_csv(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8,
        methods=[{"name": "random", "num_repetitions": 2}],
    )
    result_dir = run_experiment(config)
    trace = pd.read_csv(result_dir / "selection_trace.csv")
    selected = pd.read_csv(result_dir / "selected_menus.csv")
    trace_ids = trace[trace.method == "random"].sort_values("step")["menu_id"].tolist()
    selected_ids = selected[selected.method == "random"].sort_values("step")["menu_id"].tolist()
    assert trace_ids == selected_ids


def test_selection_trace_marginal_gain_matches_budget_curve_deltas(tmp_path, menu_run_dir, matrix_run_dir):
    """The trace's marginal_gain must be exactly the consecutive difference
    of budget_curve.csv's own already-computed weighted_pair_coverage
    column -- never a second, independently-recomputed value.
    """
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8,
        methods=[{"name": "random", "num_repetitions": 2}],
    )
    result_dir = run_experiment(config)
    trace = pd.read_csv(result_dir / "selection_trace.csv")
    curve = pd.read_csv(result_dir / "budget_curve.csv")
    curve_random = curve[curve.method == "random"].set_index("budget")["weighted_pair_coverage"]
    for _, row in trace[trace.method == "random"].iterrows():
        expected = curve_random.loc[row["step"]] - curve_random.loc[row["step"] - 1]
        assert row["marginal_gain"] == pytest.approx(expected, abs=1e-9)


# --- Cache/schema-upgrade: reusing a result computed before stopping_reason existed ----------


def _downgrade_to_old_format(result_dir: Path, drop_curve: bool = False) -> None:
    """Rewrite a freshly-computed result directory to look exactly like one
    produced by the code version before method_summary.csv gained
    requested_budget_max/final_step/stopping_reason and selection_trace.csv
    existed at all -- the only way to test upgrading a *real* old result
    without keeping a second, unmaintained copy of the old runner around.
    """
    summary_path = result_dir / "method_summary.csv"
    df = pd.read_csv(summary_path)
    df[["method", "num_selected", "runtime_seconds", "final_weighted_pair_coverage"]].to_csv(summary_path, index=False)

    # Old code stored every method's OWN concrete, single-selection curve in
    # budget_curve.csv -- including random, which current code correctly
    # reports there as the across-repetition MEAN instead (menu_index/
    # menu_id intentionally None -- a mean has no "the menu picked at this
    # step"; see rulereveal.j6._mean_budget_curve_rows). Patch random's rows
    # back to concrete per-step picks, sourced from this same fresh run's
    # own selection_trace.csv (its representative-repetition trace) before
    # it is deleted below, so this synthetic "old" directory is a faithful
    # stand-in for what old code actually wrote -- never an artifact of the
    # new mean-curve schema.
    curve_path = result_dir / "budget_curve.csv"
    trace_path = result_dir / "selection_trace.csv"
    if curve_path.exists() and trace_path.exists():
        curve_df = pd.read_csv(curve_path)
        trace_df = pd.read_csv(trace_path)
        random_trace = trace_df[trace_df["method"] == "random"]
        if not random_trace.empty:
            menu_id_by_step = dict(zip(random_trace["step"], random_trace["menu_id"]))
            menu_index_by_step = dict(zip(random_trace["step"], random_trace["menu_index"]))
            mask = curve_df["method"] == "random"
            curve_df.loc[mask, "menu_id"] = curve_df.loc[mask, "budget"].map(menu_id_by_step)
            curve_df.loc[mask, "menu_index"] = curve_df.loc[mask, "budget"].map(menu_index_by_step)
            curve_df.to_csv(curve_path, index=False)

    (result_dir / "selection_trace.csv").unlink()
    if drop_curve:
        (result_dir / "budget_curve.csv").unlink()


def test_is_current_format_result_false_for_old_format(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8, methods=[{"name": "rulereveal_direct"}])
    result_dir = run_experiment(config)
    assert is_current_format_result(result_dir) is True
    _downgrade_to_old_format(result_dir)
    assert is_current_format_result(result_dir) is False


def test_migrate_reproduces_exact_stopping_reasons_of_a_fresh_run(tmp_path, menu_run_dir, matrix_run_dir):
    """The migrated result for an old-format directory must match, field for
    field, what run_experiment would have produced natively for the same
    config -- proving the backfill is exact, not a guess. Uses methods
    NEVER extended through BUDGET_CURVE_MAX (max_average_regret/kcenter,
    not rulereveal_direct/random -- see _BUDGET_CURVE_EXTENDED_METHODS):
    migrate_result_to_current_format backfills requested_budget_max
    uniformly from config.json's single budget_max, which is only correct
    for a method that was genuinely run at that one budget -- a real old
    (pre-extension) result directory never had a per-method-extended
    method in it either, since that concept postdates this format.
    """
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8,
        methods=[{"name": "max_average_regret"}, {"name": "kcenter"}],
    )
    result_dir = run_experiment(config)
    reference_summary = pd.read_csv(result_dir / "method_summary.csv").set_index("method")
    reference_trace = pd.read_csv(result_dir / "selection_trace.csv")

    _downgrade_to_old_format(result_dir)
    assert migrate_result_to_current_format(result_dir) is True

    migrated_summary = pd.read_csv(result_dir / "method_summary.csv").set_index("method")
    for method in reference_summary.index:
        assert migrated_summary.loc[method, "stopping_reason"] == reference_summary.loc[method, "stopping_reason"]
        assert migrated_summary.loc[method, "requested_budget_max"] == reference_summary.loc[method, "requested_budget_max"]
        assert migrated_summary.loc[method, "final_step"] == reference_summary.loc[method, "final_step"]
        # the original scientific values themselves must be byte-identical,
        # never recomputed or altered by migration
        assert migrated_summary.loc[method, "num_selected"] == reference_summary.loc[method, "num_selected"]
        assert migrated_summary.loc[method, "runtime_seconds"] == reference_summary.loc[method, "runtime_seconds"]
        assert migrated_summary.loc[method, "final_weighted_pair_coverage"] == reference_summary.loc[method, "final_weighted_pair_coverage"]

    migrated_trace = pd.read_csv(result_dir / "selection_trace.csv")
    pd.testing.assert_frame_equal(
        migrated_trace.sort_values(["method", "step"]).reset_index(drop=True),
        reference_trace.sort_values(["method", "step"]).reset_index(drop=True),
    )
    assert is_current_format_result(result_dir) is True


def test_migrate_never_invents_missing_stopping_reason_when_curve_is_gone(tmp_path, menu_run_dir, matrix_run_dir):
    """If budget_curve.csv (needed to reconstruct selection_trace.csv) is
    also missing, migration must refuse rather than fabricate a trace or
    a reason -- the directory stays untouched and the caller must recompute.
    """
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8, methods=[{"name": "rulereveal_direct"}])
    result_dir = run_experiment(config)
    _downgrade_to_old_format(result_dir, drop_curve=True)

    before = (result_dir / "method_summary.csv").read_bytes()
    assert migrate_result_to_current_format(result_dir) is False
    after = (result_dir / "method_summary.csv").read_bytes()
    assert before == after  # untouched -- no partial migration ever written
    assert not (result_dir / "selection_trace.csv").exists()


def test_ensure_current_format_result_signals_recompute_when_unmigratable(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8, methods=[{"name": "rulereveal_direct"}])
    result_dir = run_experiment(config)
    _downgrade_to_old_format(result_dir, drop_curve=True)
    assert ensure_current_format_result(result_dir) is False


def test_ensure_current_format_result_migrates_and_signals_reusable(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8, methods=[{"name": "rulereveal_direct"}])
    result_dir = run_experiment(config)
    _downgrade_to_old_format(result_dir)
    assert ensure_current_format_result(result_dir) is True
    assert is_current_format_result(result_dir) is True


def test_no_method_summary_row_has_a_missing_stopping_reason_after_migration(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8,
        methods=[
            {"name": "rulereveal_direct"}, {"name": "rulereveal_lazy"}, {"name": "random", "num_repetitions": 2},
            {"name": "max_average_regret"}, {"name": "unweighted_disagreement"}, {"name": "kcenter"}, {"name": "facility_location"},
        ],
    )
    result_dir = run_experiment(config)
    _downgrade_to_old_format(result_dir)
    assert migrate_result_to_current_format(result_dir) is True
    summary = pd.read_csv(result_dir / "method_summary.csv")
    assert summary["stopping_reason"].notna().all()
    assert (summary["stopping_reason"].astype(str).str.strip() != "").all()


# --- Random baseline: mean-based primary curve (fixes historical rep-0 bug) -------


def test_random_primary_curve_is_the_across_repetition_mean(tmp_path, menu_run_dir, matrix_run_dir):
    """budget_curve.csv's random rows must be the across-repetition MEAN,
    with ci_lower <= weighted_pair_coverage (the stored point) <= ci_upper
    at every budget -- the historical bug stored repetition 0's single
    draw as the point value while the CI described the mean of all
    repetitions, so the point could legitimately fall outside its own CI.
    """
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=5,
        methods=[{"name": "random", "num_repetitions": 25, "bootstrap_resamples": 200}],
    )
    result_dir = run_experiment(config)
    curve = pd.read_csv(result_dir / "budget_curve.csv")
    random_rows = curve[curve.method == "random"].dropna(subset=["ci_lower", "ci_upper"])
    assert not random_rows.empty
    assert (random_rows["ci_lower"] <= random_rows["weighted_pair_coverage"] + 1e-12).all()
    assert (random_rows["weighted_pair_coverage"] <= random_rows["ci_upper"] + 1e-12).all()
    # No concrete menu identity for a mean curve -- never invented.
    assert random_rows["menu_index"].isna().all()
    assert random_rows["menu_id"].isna().all()


def test_random_point_value_no_longer_matches_repetition_zero_alone(tmp_path, menu_run_dir, matrix_run_dir):
    """Regression guard: the old bug's exact signature (budget_curve.csv's
    point value equaling repetition 0's own single-draw curve, rather than
    the across-repetition mean) must never return.

    selection_trace.csv follows the representative repetition (rep 0, see
    _run_one_method) using the EXACT SAME internal coverage/pair-weight
    vectors as budget_curve.csv's mean -- so comparing these two
    already-computed, already-consistent files directly (no external
    re-derivation of weights needed) is both simpler and more faithful
    than reconstructing the pipeline by hand.
    """
    # budget_max deliberately left well below the candidate pool size (only
    # a few menus selected out of many) -- checking near the FULL pool size
    # (e.g. selecting almost every candidate menu) would make nearly every
    # repetition converge to the same near-saturated coverage regardless of
    # which specific menus were picked, which would make this toy fixture's
    # rep0-vs-mean comparison spuriously coincide and prove nothing.
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=1, seed=777,
        methods=[{"name": "random", "num_repetitions": 30}],
    )
    result_dir = run_experiment(config)
    curve = pd.read_csv(result_dir / "budget_curve.csv")
    trace = pd.read_csv(result_dir / "selection_trace.csv")

    mean_value = float(curve[(curve.method == "random") & (curve.budget == 1)]["weighted_pair_coverage"].iloc[0])
    rep0_final_row = trace[(trace.method == "random") & (trace.step == 1)]
    assert not rep0_final_row.empty
    assert rep0_final_row["selection_kind"].iloc[0] == "representative_repetition"
    rep0_value = float(rep0_final_row["cumulative_weighted_coverage"].iloc[0])

    # With 30 independent repetitions selecting just 1 of many candidate
    # menus each, repetition 0 coinciding exactly with the mean of all 30
    # is astronomically unlikely -- a real difference here is the actual
    # guard against the old bug.
    assert rep0_value != pytest.approx(mean_value)


# --- Cross-platform peak-memory units ---------------------------------------------


def test_peak_memory_bytes_on_macos_is_used_as_is(monkeypatch):
    """Darwin's ru_maxrss is already in bytes -- must never be multiplied
    by 1024 (the historical bug: a magnitude heuristic, not a platform
    check, wrongly inflated a real ~954 MiB macOS value to ~954 GiB).

    _peak_memory_bytes imports both `platform` and `resource` LOCALLY
    (inside the function, not at module scope -- `resource` is POSIX-only
    and must not break a Windows import of this module), so both are
    faked via sys.modules rather than rulereveal.j6's own namespace.
    """
    from unittest.mock import MagicMock

    from rulereveal import j6

    fake_platform = MagicMock()
    fake_platform.system.return_value = "Darwin"
    fake_resource = MagicMock()
    fake_resource.getrusage.return_value.ru_maxrss = 1_000_783_872  # a real ~954 MiB macOS value
    monkeypatch.setitem(sys.modules, "platform", fake_platform)
    monkeypatch.setitem(sys.modules, "resource", fake_resource)

    assert j6._peak_memory_bytes() == 1_000_783_872


def test_peak_memory_bytes_on_linux_is_converted_from_kib(monkeypatch):
    """Linux's (and every other non-Darwin POSIX platform's) ru_maxrss is
    in KiB -- must be multiplied by 1024 to report bytes.
    """
    from unittest.mock import MagicMock

    from rulereveal import j6

    fake_platform = MagicMock()
    fake_platform.system.return_value = "Linux"
    fake_resource = MagicMock()
    fake_resource.getrusage.return_value.ru_maxrss = 977_328  # a real ~954 MiB value reported in KiB
    monkeypatch.setitem(sys.modules, "platform", fake_platform)
    monkeypatch.setitem(sys.modules, "resource", fake_resource)

    assert j6._peak_memory_bytes() == 977_328 * 1024


# --- Scientific implementation versioning: cache invalidation --------------------


def test_analysis_implementation_version_is_recorded(tmp_path, menu_run_dir, matrix_run_dir):
    from rulereveal.j6 import ANALYSIS_IMPLEMENTATION_VERSION

    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    saved = json.loads((result_dir / "config.json").read_text())
    assert saved["analysis_implementation_version"] == ANALYSIS_IMPLEMENTATION_VERSION


def test_stale_pre_version_result_dir_is_never_reused_or_overwritten(tmp_path, menu_run_dir, matrix_run_dir):
    """Reproduces the old-cache problem: a result directory computed under
    a hash payload that OMITS analysis_implementation_version (simulating
    a result computed by code before this field existed) must never be
    treated as a cache hit by compute_expected_result_dir, and
    run_experiment must compute a fresh result at a DIFFERENT path rather
    than silently overwriting the stale directory's different scientific
    contents.
    """
    import hashlib as _hashlib

    from rulereveal.j6 import _agent_prior_checksum, _input_content_hash, _result_dir, resolve_agent_priors
    from rulereveal.generators.common import sha256_of_file

    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=4)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    run_id = data["manifest"]["run_id"]
    reference_agents_df = data["reference_agents"].sort_values("agent_index", kind="mergesort").reset_index(drop=True)
    agent_priors = resolve_agent_priors(reference_agents_df, None)

    domain, deployment_condition = config["domain"], config["deployment_condition"]
    candidate_matrix_dir = matrix_run_dir / domain / "candidate"
    deployment_matrix_dir = matrix_run_dir / domain / deployment_condition
    matrix_checksums = {
        "candidate_actions_csv": sha256_of_file(candidate_matrix_dir / "actions.csv"),
        "candidate_regret_csv": sha256_of_file(candidate_matrix_dir / "regret.csv"),
        "deployment_actions_csv": sha256_of_file(deployment_matrix_dir / "actions.csv"),
        "deployment_regret_csv": sha256_of_file(deployment_matrix_dir / "regret.csv"),
    }
    from rulereveal import deployment_weights as deployment_weights_module

    menus_df = pd.read_csv(menu_run_dir / deployment_condition / domain / "menus.csv")
    deployment_menu_ids = menus_df.sort_values("bank_menu_index", kind="mergesort")["menu_id"].tolist()
    weights_df = deployment_weights_module.resolve_deployment_weights(deployment_menu_ids, None, f"{domain}/{deployment_condition}")
    deployment_weight_checksum = _hashlib.sha256(weights_df.to_csv(index=False).encode("utf-8")).hexdigest()
    methods_checksum = _hashlib.sha256(json.dumps(config["methods"], sort_keys=True).encode("utf-8")).hexdigest()
    agent_prior_checksum = _agent_prior_checksum(reference_agents_df, agent_priors)

    # A hash payload that OMITS analysis_implementation_version -- exactly
    # what an old, pre-versioning process would have computed.
    stale_hash = _input_content_hash({
        "run_id": run_id, "domain": domain, "deployment_condition": deployment_condition,
        "distance_type": config["distance_type"], "mode": config["mode"], "epsilon": None,
        "budget_max": config["budget_max"], "seed": config["seed"], "methods_checksum": methods_checksum,
        "agent_prior_checksum": agent_prior_checksum, "deployment_weight_checksum": deployment_weight_checksum,
        **matrix_checksums,
    })
    stale_dir = _result_dir(tmp_path / "results", run_id, config, stale_hash)
    stale_dir.mkdir(parents=True)
    (stale_dir / "config.json").write_text(json.dumps({"stale_marker": "pre-versioning cached result"}), encoding="utf-8")
    (stale_dir / "method_summary.csv").write_text("method,num_selected\nrulereveal_direct,999\n", encoding="utf-8")

    expected_dir = compute_expected_result_dir(config)
    assert expected_dir != stale_dir, "current code must never compute the same path as a pre-versioning result"

    result_dir = run_experiment(config)
    assert result_dir == expected_dir
    assert result_dir != stale_dir
    # The stale directory is untouched -- never read, never overwritten.
    assert (stale_dir / "config.json").read_text(encoding="utf-8") == '{"stale_marker": "pre-versioning cached result"}'
    fresh_summary = pd.read_csv(result_dir / "method_summary.csv")
    assert (fresh_summary["method"] == "rulereveal_direct").any()
    assert "num_selected" in fresh_summary.columns and "stopping_reason" in fresh_summary.columns


# --- Tie-break consistency (regression: SUB-CAND-000005 vs SUB-CAND-000029) ---
#
# Independent audit against the real seed-2099 subset/matched_deployment/
# action/graded coordinate found the primary trace (via run_experiment,
# reading current_prior through pandas' default C-engine float parser)
# selecting SUB-CAND-000029 at step 4, while the cross-regime evidence
# pipeline (computing priors fresh as 1.0/n at runtime, never reading
# current_prior from CSV at all) selected SUB-CAND-000005 at the same
# step. Root cause, confirmed by direct inspection: the two candidates'
# marginal gains are EXACTLY, analytically tied under bit-correct uniform
# priors (0.0 difference) -- the default parser recovered a current_prior
# value 1 ULP away from the written 1.0/18 double, which was enough to
# flip which candidate's floating-point-accumulated weighted-coverage sum
# came out marginally larger, breaking the deterministic smaller-menu-
# index tie-break in different directions in different pipelines. This is
# NOT a bug in rulereveal.j3's tie-break logic itself (see
# test_ties_break_to_smaller_menu_index in tests/test_j3.py, and
# test_randomized_direct_and_lazy_agree above) -- it is an input-
# reproducibility bug, fixed by routing every reference_agents.csv read
# through j2_data.load_reference_agents_csv's round_trip float parsing
# (rulereveal.study.py's study-creation path and rulereveal.j6.
# compute_expected_result_dir/run_experiment all now share this one
# loader). The real 500-candidate seed-2099 menu bank that reproduces the
# exact flip is gitignored (matrices/ is never committed -- see
# docs/J2_DATA_CONTRACT.md), so this regression is covered here at the
# level that IS reproducible without it: proving the fix's core
# guarantee, that every pipeline recovers a bit-identical uniform prior
# array from the same CSV content, regardless of how many agents share
# it or how that decimal string round-trips under a naive parser.


@pytest.mark.parametrize("num_agents", [4, 18, 37])
def test_load_reference_agents_csv_priors_are_bit_identical_to_runtime_uniform_priors(tmp_path, num_agents):
    """The exact guarantee the tie-break-consistency fix depends on: a
    current_prior column written as repr(1.0/n) must be recovered, via
    j2_data.load_reference_agents_csv, as EXACTLY np.array([1.0/n]*n) --
    bit-for-bit, not merely approximately -- for any n, matching every
    pipeline (rulereveal.study.create_study, rulereveal.j6.run_experiment,
    rulereveal.j6.compute_expected_result_dir, and
    rulereveal.demo_bundle_export's cross-regime/robustness helpers, which
    compute 1.0/n directly at runtime) so a genuine analytical tie between
    two candidates' marginal gains can never be broken differently by
    different pipelines again.
    """
    prior = 1.0 / num_agents
    rows = "\n".join(f"{i},A{i},fam,{prior!r}" for i in range(num_agents))
    path = tmp_path / "reference_agents.csv"
    path.write_text(f"agent_index,agent_id,agent_family,current_prior\n{rows}\n", encoding="utf-8")

    reference_agents_df = load_reference_agents_csv(path)
    loaded_priors = resolve_agent_priors(reference_agents_df, None)
    runtime_priors = np.array([1.0 / num_agents] * num_agents)

    assert np.array_equal(loaded_priors, runtime_priors)


def test_budget_curve_covers_required_budgets_for_all_three_main_methods(tmp_path, menu_run_dir, matrix_run_dir):
    """Source of Truth Section 6: budget curves report B=4, 8, 16 for all
    three main comparisons (RuleReveal, unweighted disagreement, random).
    Every one of budgets 4/8/16 must have a packaged row for each method,
    regardless of how many menus a method actually manages to select --
    a stopped-early/plateaued method still gets a row at every requested
    budget (rulereveal.metrics.build_budget_curve's plateau rows), so
    "packaged" and "actually selected" are deliberately different
    questions here. No method may silently stop at B=8.
    """
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8,
        methods=[
            {"name": "rulereveal_direct"}, {"name": "unweighted_disagreement"},
            {"name": "random", "num_repetitions": 5},
        ],
    )
    result_dir = run_experiment(config)
    curve = pd.read_csv(result_dir / "budget_curve.csv")
    for method in ("rulereveal_direct", "unweighted_disagreement", "random"):
        method_budgets = set(curve[curve.method == method]["budget"].tolist())
        for required_budget in (4, 8, 16):
            assert required_budget in method_budgets, f"{method} missing packaged budget={required_budget}"


def test_direct_and_lazy_agree_through_budget_curve_max(tmp_path, menu_run_dir, matrix_run_dir):
    """Direct and lazy RuleReveal must return identical selected sets and
    traces (Source of Truth Section 6) all the way through
    BUDGET_CURVE_MAX, not merely through the study's own configured
    (smaller) budget_max.
    """
    config = _basic_config(
        menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=8,
        methods=[{"name": "rulereveal_direct"}, {"name": "rulereveal_lazy"}],
    )
    result_dir = run_experiment(config)
    selected = pd.read_csv(result_dir / "selected_menus.csv")
    direct = selected[selected.method == "rulereveal_direct"].sort_values("step")["menu_id"].tolist()
    lazy = selected[selected.method == "rulereveal_lazy"].sort_values("step")["menu_id"].tolist()
    assert direct == lazy
    assert len(direct) > 0

    summary = pd.read_csv(result_dir / "method_summary.csv").set_index("method")
    assert summary.loc["rulereveal_direct", "requested_budget_max"] == BUDGET_CURVE_MAX
    assert summary.loc["rulereveal_lazy", "requested_budget_max"] == BUDGET_CURVE_MAX


def test_selected_menu_ids_for_method_max_step_caps_to_primary_budget(tmp_path):
    """The exact mechanism that keeps the PRIMARY selected menu set S
    unchanged by the budget-curve reporting extension: max_step slices
    selected_menus.csv's rows down to steps 1..max_step, never inferring
    the cap from len(order) -- both compute_or_get_calibration_analysis
    and run_test_evaluation must pass max_step=PRIMARY_BUDGET so S never
    silently grows to include budget-curve-only extension steps.
    """
    from rulereveal.j6 import _selected_menu_ids_for_method

    rows = [
        {"method": "rulereveal_direct", "step": s, "menu_index": s - 1, "menu_id": f"M{s}", "selection_kind": "actual"}
        for s in range(1, BUDGET_CURVE_MAX + 1)
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "selected_menus.csv", index=False)

    full = _selected_menu_ids_for_method(tmp_path, "rulereveal_direct")
    assert len(full) == BUDGET_CURVE_MAX

    capped = _selected_menu_ids_for_method(tmp_path, "rulereveal_direct", max_step=8)
    assert capped == full[:8]
    assert len(capped) == 8


def test_compute_expected_result_dir_and_run_experiment_use_identical_prior_parsing(tmp_path, menu_run_dir, matrix_run_dir):
    """compute_expected_result_dir (the cheap cache-key path) and
    run_experiment (the real computation path) must derive the exact same
    agent_prior_checksum from the same reference_agents.csv -- both now
    route through j2_data.load_reference_agents_csv -- so a cache lookup
    can never diverge from what a fresh computation would actually
    produce because the two paths parsed current_prior differently.
    """
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=4)
    expected_dir = compute_expected_result_dir(config)
    result_dir = run_experiment(config)
    assert result_dir == expected_dir


# --- Normalized weighted coverage -------------------------------------------------


def test_normalized_weighted_coverage_in_zero_to_one_and_matches_raw_ratio(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=5)
    result_dir = run_experiment(config)
    curve = pd.read_csv(result_dir / "budget_curve.csv")
    assert "normalized_weighted_coverage" in curve.columns
    assert (curve["normalized_weighted_coverage"] >= -1e-9).all()
    assert (curve["normalized_weighted_coverage"] <= 1.0 + 1e-9).all()

    for method in curve["method"].unique():
        method_curve = curve[curve.method == method].sort_values("budget")
        total_positive = (
            method_curve.iloc[0]["residual_weighted_ambiguity"] + method_curve.iloc[0]["weighted_pair_coverage"]
        )
        for _, row in method_curve.iterrows():
            expected = row["weighted_pair_coverage"] / total_positive if total_positive else 0.0
            assert row["normalized_weighted_coverage"] == pytest.approx(expected, abs=1e-9)

    summary = pd.read_csv(result_dir / "method_summary.csv")
    assert "final_normalized_weighted_coverage" in summary.columns
    assert (summary["final_normalized_weighted_coverage"] >= -1e-9).all()
    assert (summary["final_normalized_weighted_coverage"] <= 1.0 + 1e-9).all()


def test_normalized_weighted_coverage_is_zero_at_budget_zero(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results", budget_max=5)
    result_dir = run_experiment(config)
    curve = pd.read_csv(result_dir / "budget_curve.csv")
    zero_budget_rows = curve[curve.budget == 0]
    assert (zero_budget_rows["normalized_weighted_coverage"] == 0.0).all()


# --- Calibration/test metadata completeness --------------------------------------


def test_calibration_predictions_metadata_is_fully_populated(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002"], ["TEST-001"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name},
    )
    assert analysis["status"] == "computed"

    predictions = pd.read_csv(analysis["analysis_dir"] / "calibration_predictions.csv")
    assert not predictions.empty
    assert predictions["deployment_condition"].notna().all()
    assert (predictions["deployment_condition"] == "matched_deployment").all()
    assert predictions["calibration_analysis_id"].notna().all()
    assert (predictions["calibration_analysis_id"] == analysis["calibration_analysis_id"]).all()
    assert predictions["result_id"].notna().all()
    assert predictions["split"].eq("calibration").all()

    novelty_scores = pd.read_csv(analysis["analysis_dir"] / "calibration_novelty_scores.csv")
    assert "split" in novelty_scores.columns
    assert "heldout_partition" not in novelty_scores.columns

    risk_coverage = pd.read_csv(analysis["analysis_dir"] / "calibration_risk_coverage.csv")
    assert "split" in risk_coverage.columns
    assert "heldout_partition" not in risk_coverage.columns
    assert (risk_coverage["split"] == "calibration").all()


def test_test_predictions_metadata_is_fully_populated(tmp_path, menu_run_dir, matrix_run_dir):
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002"], ["TEST-001"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=1.0,
    )
    assert analysis["status"] == "computed"
    frozen = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"], maximum_calibration_mae=1.0)

    test_result = run_test_evaluation(
        result_dir, "rulereveal_direct", frozen["threshold_dir"], frozen["frozen_threshold_id"],
        data, config["domain"], config["deployment_condition"],
    )
    assert test_result["status"] == "computed"
    test_predictions = pd.read_csv(test_result["test_dir"] / "test_predictions.csv")
    assert not test_predictions.empty
    assert test_predictions["deployment_condition"].notna().all()
    assert (test_predictions["deployment_condition"] == "matched_deployment").all()
    assert test_predictions["calibration_analysis_id"].notna().all()
    assert (test_predictions["calibration_analysis_id"] == analysis["calibration_analysis_id"]).all()
    assert test_predictions["split"].eq("test").all()


# --- Threshold terminology: suggestion vs. explicit freeze ------------------------


def test_suggested_threshold_status_is_never_frozen(tmp_path, menu_run_dir, matrix_run_dir):
    """calibration_analysis.json's suggested_threshold.status (the
    algorithm's own vocabulary, before any freeze) must say
    "threshold_found"/"abstain_all" -- never "frozen", which is reserved
    exclusively for the explicit freeze artifact below.
    """
    reference_agent_ids = pd.read_csv(matrix_run_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    _write_evaluation_fixtures(
        matrix_run_dir, "subset", "matched_deployment", ["CAL-001", "CAL-002", "CAL-003"], ["TEST-001"], reference_agent_ids,
    )
    result_dir, data, config = _run_stage_a_and_load_data(menu_run_dir, matrix_run_dir, tmp_path)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=1.0,
    )
    assert analysis["suggested_threshold"]["status"] in ("threshold_found", "abstain_all")
    assert analysis["suggested_threshold"]["status"] != "frozen"

    # After an explicit freeze, the FROZEN ARTIFACT's own status legitimately says "frozen".
    frozen = freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"], maximum_calibration_mae=1.0)
    assert frozen["status"] in ("frozen", "abstain_all")
    # The pre-freeze suggestion is untouched by the freeze action -- re-read it fresh.
    reread = json.loads((analysis["analysis_dir"] / "calibration_analysis.json").read_text(encoding="utf-8"))
    assert reread["suggested_threshold"]["status"] != "frozen"


# --- Matrix-source provenance: frozen snapshot, never re-derived live ------------


def test_matrix_provenance_snapshot_is_recorded_at_compute_time(tmp_path, menu_run_dir, matrix_run_dir):
    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    saved = json.loads((result_dir / "config.json").read_text())
    assert "matrix_provenance_snapshot" in saved
    # The toy matrix fixture's manifest has no data_source field, so the
    # snapshot's own fields are simply None -- but the snapshot dict
    # itself must always be present and structured, never absent.
    assert "data_source" in saved["matrix_provenance_snapshot"]
    assert "data_source_by_split" in saved["matrix_provenance_snapshot"]


def test_historical_result_matrix_source_snapshot_survives_a_later_manifest_change(tmp_path, menu_run_dir, matrix_run_dir):
    """Reproduces the audited bug: compute a result against one manifest's
    data_source, then change the manifest (simulating a later external
    upload replacing an earlier demo bundle for the same run_id), and
    confirm the historical result's OWN saved snapshot is unaffected --
    only a caller re-reading the manifest live would see the new value.
    """
    manifest_path = matrix_run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["data_source"] = "demo_synthetic"
    manifest["data_source_by_split"] = {"reference": "demo_synthetic"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    config = _basic_config(menu_run_dir, matrix_run_dir, tmp_path / "results")
    result_dir = run_experiment(config)
    saved = json.loads((result_dir / "config.json").read_text())
    assert saved["matrix_provenance_snapshot"]["data_source"] == "demo_synthetic"

    # Simulate a later external upload replacing the bundle in place.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["data_source"] = "external"
    manifest["data_source_by_split"] = {"reference": "external"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # The ALREADY-COMPUTED result's own config.json is untouched -- it
    # still, correctly, says demo_synthetic (re-reading the same file
    # fresh, never a cached Python object).
    reread = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
    assert reread["matrix_provenance_snapshot"]["data_source"] == "demo_synthetic"
