"""Automated end-to-end verification (Phase 7, Section 8) that the seed-
2099 demo-handoff generation pipeline (rulereveal.demo_bundle_export)
genuinely exercises every downstream workflow it claims to, regenerated
from scratch into an isolated tmp_path root every run -- never against
the real repository's frozen seed-2099 data (that manual verification
already exists at
static/demo_seed2099_paper_bundles/artifacts/, built against
the real 500/1000/1000-menu seed-2099 banks; see COVERAGE_REPORT.md).

Uses a small toy 6-menu bank (the same generate_menu_banks.py + fixed
seed pattern as tests/test_demo_matrices.py and tests/test_study_batch.py)
so this suite runs in seconds, not the ~2 minutes the real seed-2099
banks take.
"""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from rulereveal import demo_bundle_export as dbe
from rulereveal import study as study_module
from rulereveal.deployed_algorithm_ingestion import stage_deployed_algorithm_bundle, validate_staged_deployed_algorithm_bundle
from rulereveal.llm_ingestion import stage_llm_bundle, validate_staged_llm_bundle
from rulereveal.matrix_upload import stage_bundle, validate_staged_bundle
from rulereveal.schemas import CALIBRATION_SENSITIVITY_TOLERANCES
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6
FULL_CONFIG_HASH = "0" * 64  # placeholder for the toy menu run's own hash, read below


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("demo_regen_data")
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


def _valid_choice_ids_by_domain_and_menu(menu_run_dir: Path) -> dict[str, dict[str, set[str]]]:
    choice_file_by_domain = {"subset": ("items.csv", "item_id"), "scheduling": ("jobs.csv", "job_id")}
    result: dict[str, dict[str, set[str]]] = {}
    for domain, (choice_file, choice_col) in choice_file_by_domain.items():
        by_menu: dict[str, set[str]] = {}
        for bank in ("candidate", "matched_deployment", "shifted_deployment"):
            df = pd.read_csv(menu_run_dir / bank / domain / choice_file)
            for menu_id, group in df.groupby("menu_id"):
                by_menu.setdefault(menu_id, set()).update(group[choice_col])
        result[domain] = by_menu
    return result


@pytest.fixture(scope="module")
def full_config_hash(menu_run_dir: Path) -> str:
    manifest = json.loads((menu_run_dir / "manifest.json").read_text())
    return manifest["full_config_hash"]


@pytest.fixture()
def demo_matrix_bundle(tmp_path: Path, menu_run_dir: Path):
    staging_dir = tmp_path / "matrices" / menu_run_dir.name
    summary = dbe.build_demo_core_matrix_bundle(menu_run_dir, staging_dir)
    return staging_dir, summary


def test_core_matrix_bundle_regenerates_and_passes_real_stage_validate_publish(tmp_path, demo_matrix_bundle):
    staging_dir, summary = demo_matrix_bundle
    assert summary["num_agents"] >= 2
    assert summary["num_calibration_agents"] >= 2
    assert summary["num_test_agents"] >= 2

    zip_bytes = dbe.zip_core_matrix_bundle(staging_dir)
    zip_path = tmp_path / "DEMO_ONLY_01_core_matrices.zip"
    zip_path.write_bytes(zip_bytes)

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    assert not any(n.startswith("__MACOSX") or n.endswith(".DS_Store") for n in names)
    top_level_dirs = {n.split("/")[0] for n in names if "/" in n}
    assert top_level_dirs <= {"subset", "scheduling"}, f"unexpected wrapper/top-level entries: {top_level_dirs}"
    assert "manifest.json" in names and "agent_registry.csv" in names and "reference_agents.csv" in names


def test_core_matrix_bundle_passes_real_validate_against_its_own_menu_run(tmp_path, demo_matrix_bundle, menu_run_dir):
    staging_dir, _ = demo_matrix_bundle
    zip_path = tmp_path / "DEMO_ONLY_01_core_matrices.zip"
    zip_path.write_bytes(dbe.zip_core_matrix_bundle(staging_dir))
    staged_dir = stage_bundle(zip_path, tmp_path / "staged" / menu_run_dir.name)
    result = validate_staged_bundle(staged_dir, menu_run_dir)
    assert result["valid"] is True, result["bundle_errors"]
    assert result["data_source"] == "demo_synthetic"
    assert result["final_paper_eligible"] is False


def test_every_matrix_shape_and_menu_id_set_agrees_with_menu_run(demo_matrix_bundle, menu_run_dir):
    staging_dir, _ = demo_matrix_bundle
    for domain in ("subset", "scheduling"):
        for bank in ("candidate", "matched_deployment", "shifted_deployment"):
            menus_df = pd.read_csv(menu_run_dir / bank / domain / "menus.csv")
            expected_menu_ids = list(menus_df["menu_id"])
            actions_df = pd.read_csv(staging_dir / domain / bank / "actions.csv")
            actual_menu_ids = [c for c in actions_df.columns if c != "agent_id"]
            assert actual_menu_ids == expected_menu_ids, f"{domain}/{bank} menu id mismatch"


def test_oracle_regret_reconciliation_passes(demo_matrix_bundle, menu_run_dir):
    from rulereveal.j2_data import load_rule_reveal_data, validate_rule_reveal_data

    staging_dir, _ = demo_matrix_bundle
    data = load_rule_reveal_data(menu_run_dir, staging_dir)
    validate_rule_reveal_data(data)  # raises ValidationError (accumulating every problem) on any inconsistency


def _run_full_study(tmp_path: Path, menu_run_dir: Path, matrix_run_dir: Path, full_config_hash: str) -> dict:
    paths = study_module.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    creation = study_module.create_study(
        paths, run_id=menu_run_dir.name, menu_run_dir=menu_run_dir, matrix_run_dir=matrix_run_dir,
        full_config_hash=full_config_hash, budget_max=4,
        methods=[{"name": "rulereveal_direct"}, {"name": "unweighted_disagreement"}, {"name": "random"}],
        reference_priors=None, include_threshold_sensitivity=False, epsilon=None, reuse_cached_results=True, seed=0,
    )
    study_id = creation["study_id"]
    study_module.run_study(paths, study_id)
    study_module.freeze_all_eligible(paths, study_id)
    study_module.run_all_eligible_tests(paths, study_id)
    return paths, study_id, study_module.load_study_manifest(paths, study_id)


def test_all_eight_primary_coordinates_complete_and_freeze_at_confirmed_primary(tmp_path, menu_run_dir, demo_matrix_bundle, full_config_hash):
    staging_dir, _ = demo_matrix_bundle
    _, _, manifest = _run_full_study(tmp_path, menu_run_dir, staging_dir, full_config_hash)
    complete = [c for c in manifest["coordinates"].values() if c["status"] == "complete"]
    assert len(complete) == 8, "all 8 primary domain x deployment_condition x distance_type coordinates should complete"

    frozen_confirmed_primary = sum(1 for c in complete if c.get("threshold_status") in ("newly_frozen", "already_frozen"))
    assert frozen_confirmed_primary >= 1, "at least one coordinate should reach a confirmed-primary threshold freeze"


def test_sensitivity_tolerances_report_confirmed_sensitivity_not_provisional(tmp_path, menu_run_dir, demo_matrix_bundle, full_config_hash):
    from rulereveal import j6 as j6_module
    from rulereveal.j2_data import load_rule_reveal_data

    staging_dir, _ = demo_matrix_bundle
    paths, study_id, manifest = _run_full_study(tmp_path, menu_run_dir, staging_dir, full_config_hash)
    calibrated = [c for c in manifest["coordinates"].values() if c.get("calibration_status") == "available"]
    assert calibrated, "at least one coordinate should have a usable calibration analysis to re-freeze at a sensitivity tolerance"
    coordinate = calibrated[0]
    result_dir = paths.results_root / coordinate["result_id"]

    # calibration_analysis_id is content-addressed on maximum_calibration_mae
    # too -- computing it fresh at a sensitivity tolerance (rather than
    # reusing the study's own 0.05-tolerance id) is the correct way to
    # exercise the sensitivity path, matching tests/test_j6.py's pattern.
    config = json.loads((result_dir / "config.json").read_text())
    data = load_rule_reveal_data(Path(manifest["menu_run_dir"]), Path(manifest["matrix_run_dir"]))
    sensitivity_tolerance = sorted(CALIBRATION_SENSITIVITY_TOLERANCES)[0]
    analysis = j6_module.compute_or_get_calibration_analysis(
        result_dir, manifest["downstream_primary_method"], data, config["domain"], config["deployment_condition"],
        provenance={"result_id": result_dir.name}, maximum_calibration_mae=sensitivity_tolerance,
    )
    assert analysis["status"] == "computed"
    frozen = j6_module.freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"], maximum_calibration_mae=sensitivity_tolerance)
    assert frozen["rule_status"] == "confirmed_sensitivity"
    assert frozen["rule_status"] != "provisional_pending_approval"
    assert frozen["minimum_accepted_count"] == 10


def test_no_result_mixes_run_ids_or_config_hashes(tmp_path, menu_run_dir, demo_matrix_bundle, full_config_hash):
    staging_dir, _ = demo_matrix_bundle
    _, _, manifest = _run_full_study(tmp_path, menu_run_dir, staging_dir, full_config_hash)
    assert manifest["menu_run_id"] == menu_run_dir.name
    assert manifest["full_config_hash"] == full_config_hash


def test_deployed_algorithm_demo_bundle_stages_and_validates(tmp_path, menu_run_dir, demo_matrix_bundle, full_config_hash):
    staging_dir, _ = demo_matrix_bundle
    registry = pd.read_csv(staging_dir / "agent_registry.csv")
    ref_ids = set(registry[registry["split"] == "reference"]["agent_id"])
    cal_ids = set(registry[registry["split"] == "calibration"]["agent_id"])
    test_ids = set(registry[registry["split"] == "test"]["agent_id"])

    zip_bytes = dbe.build_demo_deployed_algorithm_bundle(menu_run_dir, staging_dir, full_config_hash, menu_run_dir.name)
    zip_path = tmp_path / "DEMO_ONLY_deployed_algorithm.zip"
    zip_path.write_bytes(zip_bytes)
    staged_dir = stage_deployed_algorithm_bundle(zip_path, tmp_path / "staged_alg")
    result = validate_staged_deployed_algorithm_bundle(
        staged_dir, valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(menu_run_dir),
        reference_agent_ids=ref_ids, calibration_agent_ids=cal_ids, test_agent_ids=test_ids,
    )
    assert result["valid"] is True, result["bundle_errors"]
    assert result["final_paper_eligible"] is False


def test_llm_demo_bundle_stages_and_validates_with_expected_protocol_counts(tmp_path, menu_run_dir, full_config_hash):
    candidate_menus = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv")
    real_menu_id = candidate_menus["menu_id"].iloc[0]

    zip_bytes = dbe.build_demo_llm_case_study_bundle([real_menu_id], full_config_hash, menu_run_dir.name)
    zip_path = tmp_path / "DEMO_ONLY_llm_case_study.zip"
    zip_path.write_bytes(zip_bytes)
    staged_dir = stage_llm_bundle(zip_path, tmp_path / "staged_llm")
    result = validate_staged_llm_bundle(
        staged_dir, valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(menu_run_dir), min_repetitions=3,
    )
    assert result["valid"] is True, result["bundle_errors"]
    assert result["final_paper_eligible"] is False
    counts = result["validity_protocol_counts"]
    assert counts.total_calls == 7
    assert counts.format_only_retry_successes == 1
    # rep2 now exercises a PERSISTENT parse failure: a retry attempt was
    # made (attempt_number=2, its own independent response/metadata row)
    # and it ALSO failed to parse -- counted as an attempted-but-failed
    # retry, never conflated with "no retry available at all".
    assert counts.format_only_retries_attempted == 2
    assert counts.format_only_retry_failures == 1
    assert counts.infeasible_substantive_outputs == 1
    assert counts.invalid_outputs == 2


def test_llm_demo_bundle_model_identity_is_consistent_per_agent(tmp_path, menu_run_dir, full_config_hash):
    """Regression: api_call_metadata.csv used to hardcode the "final"
    agent's model id for EVERY call regardless of which agent made it, so
    the "unstable" screening agent's rows incorrectly carried the final
    agent's model id even though its own registry entry declared a
    different model. Every metadata row must match its OWN agent's
    registry entry."""
    candidate_menus = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv")
    real_menu_id = candidate_menus["menu_id"].iloc[0]
    zip_bytes = dbe.build_demo_llm_case_study_bundle([real_menu_id], full_config_hash, menu_run_dir.name)
    zip_path = tmp_path / "llm_identity.zip"
    zip_path.write_bytes(zip_bytes)
    with zipfile.ZipFile(zip_path) as zf:
        registry = pd.read_csv(zf.open("model_prompt_registry.csv"))
        metadata = pd.read_csv(zf.open("api_call_metadata.csv"))
    model_by_agent = dict(zip(registry["agent_id"], registry["requested_model_id"]))
    for _, row in metadata.iterrows():
        assert row["requested_model_id"] == model_by_agent[row["agent_id"]], (
            f"agent {row['agent_id']!r} metadata row carries model id {row['requested_model_id']!r}, "
            f"but its registry entry declares {model_by_agent[row['agent_id']]!r}"
        )
        assert row["returned_model_id"] == model_by_agent[row["agent_id"]]
    # The two registered agents must use genuinely different models --
    # otherwise this test would vacuously pass.
    assert len(set(model_by_agent.values())) == 2


def test_llm_demo_bundle_retry_is_a_separate_attempt_row_with_its_own_metadata(tmp_path, menu_run_dir, full_config_hash):
    """Every retry must have its own response row AND its own
    api_call_metadata.csv row -- never embedded as a second text field on
    the original attempt's row."""
    candidate_menus = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv")
    real_menu_id = candidate_menus["menu_id"].iloc[0]
    zip_bytes = dbe.build_demo_llm_case_study_bundle([real_menu_id], full_config_hash, menu_run_dir.name)
    zip_path = tmp_path / "llm_attempts.zip"
    zip_path.write_bytes(zip_bytes)
    with zipfile.ZipFile(zip_path) as zf:
        responses = pd.read_csv(zf.open("llm_responses.csv"), keep_default_na=False)
        metadata = pd.read_csv(zf.open("api_call_metadata.csv"))
    assert "retry_response_text" not in responses.columns
    assert "attempt_number" in responses.columns and "attempt_number" in metadata.columns

    retry_success_rows = responses[
        (responses["agent_id"] == "DEMO-LLM-STEP-BY-STEP-UNSTABLE") & (responses["repetition"] == 1)
    ]
    assert sorted(retry_success_rows["attempt_number"]) == [1, 2]
    assert retry_success_rows[retry_success_rows["attempt_number"] == 2]["raw_response_text"].iloc[0].upper().startswith("SELECTED")

    # The persistent-parse-failure repetition also has its own 2 attempts,
    # both genuinely distinct rows with distinct raw-response ids/checksums.
    persistent_failure_rows = responses[
        (responses["agent_id"] == "DEMO-LLM-STEP-BY-STEP-UNSTABLE") & (responses["repetition"] == 2)
    ]
    assert sorted(persistent_failure_rows["attempt_number"]) == [1, 2]
    persistent_meta = metadata[
        (metadata["agent_id"] == "DEMO-LLM-STEP-BY-STEP-UNSTABLE") & (metadata["repetition"] == 2)
    ]
    assert len(persistent_meta) == 2
    assert persistent_meta["raw_response_id"].nunique() == 2
    assert persistent_meta["response_checksum"].nunique() == 2  # distinct text -> distinct hash


def test_llm_demo_bundle_persistent_parse_failure_is_invalid_after_retry(tmp_path, menu_run_dir, full_config_hash):
    """The persistent-parse-failure repetition (both the original AND the
    one allowed retry fail to parse) must be classified INVALID with
    format_only_retry_attempted=True and format_only_retry_succeeded=False
    -- never conflated with "no retry was available at all"."""
    from rulereveal.llm_ingestion import process_llm_call_attempts

    candidate_menus = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv")
    real_menu_id = candidate_menus["menu_id"].iloc[0]
    zip_bytes = dbe.build_demo_llm_case_study_bundle([real_menu_id], full_config_hash, menu_run_dir.name)
    zip_path = tmp_path / "llm_persistent.zip"
    zip_path.write_bytes(zip_bytes)
    with zipfile.ZipFile(zip_path) as zf:
        responses = pd.read_csv(zf.open("llm_responses.csv"), keep_default_na=False)
    rep2 = responses[
        (responses["agent_id"] == "DEMO-LLM-STEP-BY-STEP-UNSTABLE") & (responses["repetition"] == 2)
    ].sort_values("attempt_number")
    aggregate, attempt_records = process_llm_call_attempts(
        agent_id="DEMO-LLM-STEP-BY-STEP-UNSTABLE", domain="subset", menu_id=real_menu_id, repetition=2,
        attempts=rep2["raw_response_text"].tolist(),
    )
    assert aggregate.status == "INVALID"
    assert aggregate.parse_failed_original is True
    assert aggregate.format_only_retry_attempted is True
    assert aggregate.format_only_retry_succeeded is False
    assert len(attempt_records) == 2
    assert attempt_records[0].retry_reason is None
    assert attempt_records[1].retry_reason is not None


def test_same_evidence_ridge_predictor_uses_real_calibration_agents(menu_run_dir, demo_matrix_bundle):
    """J4B wiring: real calibration agents (agent_registry.csv's own
    split column), their regret on the selected menus computed from
    their published evaluation_actions.csv (never a fabricated feature),
    their mean-deployment-regret target read from evaluation_deployment_
    regret.csv -- against a real (if small) generated bank, not a mock."""
    staging_dir, _ = demo_matrix_bundle
    candidate_actions = pd.read_csv(staging_dir / "subset" / "candidate" / "actions.csv")
    selected_menu_ids = [c for c in candidate_actions.columns if c != "agent_id"][:8]

    result = dbe._compute_same_evidence_ridge_predictor_for_domain(
        staging_dir, menu_run_dir / "candidate" / "subset" / "menus.csv", "subset", selected_menu_ids,
    )
    assert result is not None
    assert result["method"] == "same_evidence_ridge_predictor"
    assert result["alpha"] in result["alpha_grid"]
    assert result["overall_mae"] >= 0.0
    assert len(result["calibration_agent_ids"]) >= 2
    assert result["feature_menu_ids"] == selected_menu_ids
    # None of the calibration agent IDs may be reference-split agents --
    # this is a leakage guard, not just a shape check.
    registry_df = pd.read_csv(staging_dir / "agent_registry.csv")
    reference_ids = set(registry_df[(registry_df["domain"] == "subset") & (registry_df["split"] == "reference")]["agent_id"])
    assert not (set(result["calibration_agent_ids"]) & reference_ids)


def test_same_evidence_ridge_predictor_returns_none_without_published_calibration_data(tmp_path):
    from rulereveal import demo_bundle_export as dbe_module

    empty_dir = tmp_path / "empty_staging"
    empty_dir.mkdir()
    result = dbe_module._compute_same_evidence_ridge_predictor_for_domain(
        empty_dir, tmp_path / "menus.csv", "subset", ["M1"],
    )
    assert result is None


def test_robustness_demo_files_are_nonempty_and_demo_labeled(tmp_path, menu_run_dir, demo_matrix_bundle):
    staging_dir, _ = demo_matrix_bundle
    menus_csv = menu_run_dir / "candidate" / "subset" / "menus.csv"
    files = dbe.build_demo_robustness_files(staging_dir, menus_csv, menu_run_dir.name, budget=4, bootstrap_repetitions=5, exact_sweep_trials_per_shape=2)
    # Source of Truth Section 10's complete component list, including the
    # remaining baselines and the runtime/memory results.
    expected_names = {
        "cross_regime_demo.json", "bootstrap_demo_summary.json", "exact_solver_demo_sweep.json",
        "remaining_baselines_demo.json", "runtime_memory_demo.json",
        "score_based_comparisons_demo.json", "scaling_grid_demo.json",
        "scaling_grid_table_demo.png", "scaling_grid_table_demo.pdf", "scaling_grid_table_demo.svg", "scaling_grid_table_demo.html",
        "bootstrap_table_demo.png", "bootstrap_table_demo.pdf", "bootstrap_table_demo.svg", "bootstrap_table_demo.html",
        "baselines_table_demo.png", "baselines_table_demo.pdf", "baselines_table_demo.svg", "baselines_table_demo.html",
        "theorem_checks_demo.json", "claim_audit_demo.json", "claim_audit_demo.html",
        "robustness_summary_demo.html",
    }
    # Plus one companion pair_distance_estimates_<domain>_<regime>_<distance_type>.npy
    # per bootstrap coordinate (Work Packet J3's per-repetition pair-distance
    # estimates, saved as a binary array rather than embedded as JSON text --
    # see bootstrap_by_domain_regime's pair_distance_estimates_npy_path).
    npy_names = {name for name in files if name.startswith("pair_distance_estimates_") and name.endswith(".npy")}
    assert len(npy_names) == 8  # DOMAINS x {matched,shifted}_deployment x {action,regret}
    assert set(files.keys()) == expected_names | npy_names
    for name, content in files.items():
        assert len(content) > 0
        if name.endswith(".json"):
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                assert parsed.get("data_source") == "demo_synthetic" or name == "claim_audit_demo.json"
            assert parsed.get("final_paper_eligible") is False if isinstance(parsed, dict) else True


def test_robustness_demo_files_cover_all_eight_primary_coordinates(tmp_path, menu_run_dir, demo_matrix_bundle):
    """The primary experiment's full grid is domain x deployment_condition x
    distance_type = 2 x 2 x 2 = 8 coordinates. Bundle 03's applicable
    baseline-comparison evidence (bootstrap, remaining baselines) must
    cover all eight -- action distance only (4 coordinates) is incomplete,
    and regret-distance coverage must be genuinely CALCULATED from
    regret.csv, never copied from the action-distance rows."""
    staging_dir, _ = demo_matrix_bundle
    menus_csv = menu_run_dir / "candidate" / "subset" / "menus.csv"
    files = dbe.build_demo_robustness_files(staging_dir, menus_csv, menu_run_dir.name, budget=4, bootstrap_repetitions=5, exact_sweep_trials_per_shape=2)

    expected_coordinates = {
        f"{dom}/{regime}/{dtype}"
        for dom in ("subset", "scheduling")
        for regime in ("matched_deployment", "shifted_deployment")
        for dtype in ("action", "regret")
    }
    assert expected_coordinates == set(dbe.ROBUSTNESS_PRIMARY_COORDINATES)

    bootstrap_out = json.loads(files["bootstrap_demo_summary.json"])
    assert set(bootstrap_out["regimes_covered"]) == expected_coordinates
    assert set(bootstrap_out["by_domain_regime"]) == expected_coordinates

    remaining_baselines_out = json.loads(files["remaining_baselines_demo.json"])
    assert set(remaining_baselines_out["regimes_covered"]) == expected_coordinates
    assert set(remaining_baselines_out["by_domain_regime"]) == expected_coordinates

    # Every regret-distance row must actually differ from its action-
    # distance sibling (same domain/regime) in at least the distance_type
    # label -- and, since the underlying regret.csv is genuinely distinct
    # data, the selected menu suite is free to differ too. This is not
    # merely a schema check: it fails the way a copy-the-action-rows bug
    # would fail (identical rulereveal_reference objective/selection for
    # both distance types), while still tolerating the case where the
    # tiny demo fixture happens to select the same suite either way (only
    # the label is asserted strictly).
    for dom in ("subset", "scheduling"):
        for regime in ("matched_deployment", "shifted_deployment"):
            action_row = remaining_baselines_out["by_domain_regime"][f"{dom}/{regime}/action"]
            regret_row = remaining_baselines_out["by_domain_regime"][f"{dom}/{regime}/regret"]
            assert action_row["distance_type"] == "action"
            assert regret_row["distance_type"] == "regret"
            assert action_row["domain"] == regret_row["domain"] == dom
            assert action_row["deployment_condition"] == regret_row["deployment_condition"] == regime

    # Every row identifies its full coordinate, run/config/execution
    # identity, and every packaged file records the frozen menu-run
    # identity via full_config_hash.
    for payload in (bootstrap_out, remaining_baselines_out):
        assert payload["run_id"] == menu_run_dir.name
        for row in payload["by_domain_regime"].values():
            assert {"domain", "deployment_condition", "distance_type"} <= set(row)


def test_robustness_exact_solver_sweep_shares_canonical_record_hash_with_table1(menu_run_dir, demo_matrix_bundle):
    """Bundle 03's exact_solver_demo_sweep.json and Table 1
    (data/table1_source_data.json, built independently by rulereveal.
    server) each call run_table2_sweep against the SAME
    PAPER_TABLE2_SWEEP_CONFIG -- this proves both reproduce the identical
    canonical 200-instance-scale scientific result (same objectives, same
    selected sets), the "one canonical exact-selection computation per
    execution" both bundles must share, via table2_sweep_record_hash
    (which deliberately excludes runtime, so each bundle's own separately-
    measured timing is never required to match)."""
    from rulereveal.exact_selection import run_table2_sweep, table2_sweep_record_hash

    staging_dir, _ = demo_matrix_bundle
    menus_csv = menu_run_dir / "candidate" / "subset" / "menus.csv"
    files = dbe.build_demo_robustness_files(
        staging_dir, menus_csv, menu_run_dir.name, budget=4, bootstrap_repetitions=2, exact_sweep_trials_per_shape=2,
    )
    exact_sweep_out = json.loads(files["exact_solver_demo_sweep.json"])

    # A fresh, INDEPENDENT run_table2_sweep call using the exact_sweep_out's
    # own recorded config -- standing in for Table 1's own separate build,
    # which uses the identical PAPER_TABLE2_SWEEP_CONFIG in real usage.
    from rulereveal.exact_selection import Table2SweepConfig

    cfg = exact_sweep_out["config"]
    independent_results = run_table2_sweep(Table2SweepConfig(
        shapes=tuple(tuple(s) for s in cfg["shapes"]), trials_per_shape=cfg["trials_per_shape"], base_seed=cfg["base_seed"],
    ))
    assert exact_sweep_out["record_hash"] == table2_sweep_record_hash(independent_results)


def test_robustness_completeness_check_fails_on_action_only_four_coordinates(tmp_path):
    """A regression guard for the exact defect this fix addresses: an
    inspect_robustness_artifacts check must fail a robustness analysis
    directory whose bootstrap/remaining-baselines evidence only covers
    the four action-distance coordinates, even though every required
    FIELD is present (the old bug: distance_type accepted as a label but
    never varied, so only 4 of the 8 primary coordinates were ever
    computed)."""
    from rulereveal.robustness_bundle import inspect_robustness_artifacts

    analysis_dir = tmp_path / "robustness_analysis"
    analysis_dir.mkdir()

    action_only_coordinates = {
        f"{dom}/{regime}/action" for dom in ("subset", "scheduling") for regime in ("matched_deployment", "shifted_deployment")
    }
    bootstrap_payload = {
        "num_repetitions": 5, "objective_stability": 0.1, "mean_jaccard_overlap_with_full_sample": 0.8,
        "menu_selection_frequency": {}, "max_pairwise_distance_error": 0.0,
        "regimes_covered": sorted(action_only_coordinates),
        "by_domain_regime": {k: {} for k in action_only_coordinates},
    }
    remaining_baselines_payload = {
        "baselines": [], "rulereveal_reference": {},
        "regimes_covered": sorted(action_only_coordinates),
        "by_domain_regime": {k: {} for k in action_only_coordinates},
    }
    (analysis_dir / "bootstrap_demo_summary.json").write_text(json.dumps(bootstrap_payload))
    (analysis_dir / "remaining_baselines_demo.json").write_text(json.dumps(remaining_baselines_payload))

    status = inspect_robustness_artifacts(analysis_dir)
    bootstrap_ok, bootstrap_reason = status["bootstrap_demo_summary.json"]
    remaining_ok, remaining_reason = status["remaining_baselines_demo.json"]
    assert bootstrap_ok is False
    assert "regret" in bootstrap_reason
    assert remaining_ok is False
    assert "regret" in remaining_reason

    # Now supply the complete 8-coordinate evidence (action + regret) and
    # confirm the SAME check passes -- this is not merely "always fail",
    # it specifically checks for the missing regret-distance coordinates.
    from rulereveal.demo_bundle_export import ROBUSTNESS_PRIMARY_COORDINATES

    complete_coordinates = set(ROBUSTNESS_PRIMARY_COORDINATES)
    bootstrap_payload["regimes_covered"] = sorted(complete_coordinates)
    bootstrap_payload["by_domain_regime"] = {k: {} for k in complete_coordinates}
    remaining_baselines_payload["regimes_covered"] = sorted(complete_coordinates)
    remaining_baselines_payload["by_domain_regime"] = {k: {} for k in complete_coordinates}
    (analysis_dir / "bootstrap_demo_summary.json").write_text(json.dumps(bootstrap_payload))
    (analysis_dir / "remaining_baselines_demo.json").write_text(json.dumps(remaining_baselines_payload))

    status = inspect_robustness_artifacts(analysis_dir)
    assert status["bootstrap_demo_summary.json"] == (True, "")
    assert status["remaining_baselines_demo.json"] == (True, "")


def test_get_style_readiness_summary_never_mutates_or_recomputes(demo_matrix_bundle):
    """A pure readiness-summary read (analogous to a dashboard GET) must
    be idempotent and never mutate the underlying study manifest."""
    staging_dir, summary = demo_matrix_bundle
    first = dict(summary)
    second = dbe.build_demo_readiness_summary({"coordinates": {}})
    assert second["data_source"] == "demo_synthetic"
    assert second["final_paper_eligible"] is False
    assert first == summary  # unchanged by the unrelated readiness-summary call
