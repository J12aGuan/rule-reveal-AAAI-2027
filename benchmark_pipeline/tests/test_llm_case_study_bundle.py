"""Tests for rulereveal.llm_case_study_bundle: LLM-Case-Study-specific
required components, including the explicit-identity-chain check
("never latest"), and the real quantitative regret/novelty/selective-risk
evaluation across the final selected-menu set.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rulereveal import demo_bundle_export as dbe
from rulereveal.demo_matrices import generate_demo_matrices
from rulereveal.llm_case_study_bundle import (
    UpstreamMainResultsIdentity,
    build_demo_llm_case_study_analysis,
    build_raw_response_manifest,
    load_oracle_action_id_by_domain_and_menu,
    required_llm_case_study_components,
)
from rulereveal.llm_ingestion import stage_llm_bundle, validate_staged_llm_bundle
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6

FULL_IDENTITY = UpstreamMainResultsIdentity(
    result_id="r1", selected_menu_checksum="checksum1", calibration_analysis_id="cal1", frozen_threshold_id="thr1",
)


def _all_present(**overrides):
    base = dict(
        upstream_main_results_ready=True, upstream_identity=FULL_IDENTITY,
        registry_validated=True, stability_screening_complete=True, final_evaluation_complete=True,
        quantitative_evaluation_complete=True,
    )
    base.update(overrides)
    return required_llm_case_study_components(**base)


def test_all_components_present():
    components = _all_present()
    assert all(c.present for c in components)


def test_upstream_identity_fully_recorded():
    assert FULL_IDENTITY.fully_recorded() is True
    assert FULL_IDENTITY.missing_fields() == []


def test_upstream_identity_missing_field_detected():
    identity = UpstreamMainResultsIdentity(result_id="r1", selected_menu_checksum=None, calibration_analysis_id="c1", frozen_threshold_id="t1")
    assert identity.fully_recorded() is False
    assert identity.missing_fields() == ["selected_menu_checksum"]


def test_upstream_identity_none_is_missing():
    components = _all_present(upstream_identity=None)
    identity_component = next(c for c in components if "identity chain" in c.name)
    assert identity_component.present is False
    assert "no upstream Main Results identity" in identity_component.detail


def test_partial_identity_marks_component_missing_with_field_names():
    partial = UpstreamMainResultsIdentity(result_id="r1", selected_menu_checksum="c", calibration_analysis_id=None, frozen_threshold_id=None)
    components = _all_present(upstream_identity=partial)
    identity_component = next(c for c in components if "identity chain" in c.name)
    assert identity_component.present is False
    assert "calibration_analysis_id" in identity_component.detail
    assert "frozen_threshold_id" in identity_component.detail


def test_upstream_not_ready_blocks_only_that_component():
    components = _all_present(upstream_main_results_ready=False, upstream_main_results_detail="Main Results is incomplete")
    upstream_component = next(c for c in components if "upstream Main Results bundle" in c.name)
    assert upstream_component.present is False
    assert upstream_component.detail == "Main Results is incomplete"
    identity_component = next(c for c in components if "identity chain" in c.name)
    assert identity_component.present is True  # identity itself is still fully recorded, independent of readiness


def test_missing_registry_validation_reported():
    components = _all_present(registry_validated=False, registry_detail="2 rows failed validation")
    registry_component = next(c for c in components if "registry validated" in c.name)
    assert registry_component.present is False
    assert registry_component.detail == "2 rows failed validation"


def test_returns_exactly_six_components():
    assert len(_all_present()) == 6


# --- Real quantitative regret/novelty/selective-risk evaluation ------------


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("llm_bundle_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "60606", "--num-menus", str(NUM_MENUS), "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    return [p for p in (data_dir / "runs").iterdir() if p.is_dir()][0]


@pytest.fixture(scope="module")
def matrix_run_dir(tmp_path_factory, menu_run_dir) -> Path:
    matrix_dir = tmp_path_factory.mktemp("llm_bundle_matrices") / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, matrix_dir)
    return matrix_dir


def test_quantitative_evaluation_covers_the_full_selected_menu_set(tmp_path, menu_run_dir, matrix_run_dir):
    """Regression: the LLM 'final evaluation' used to be oracle-match-only
    on a single menu. It must now carry real regret/novelty/selective-risk
    for the stable final agent, evaluated across EVERY menu in the final
    selected-menu set, not just one."""
    candidate_menus = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv", keep_default_na=False)
    selected_menu_ids = candidate_menus["menu_id"].tolist()[:3]
    matched_menus = pd.read_csv(menu_run_dir / "matched_deployment" / "subset" / "menus.csv", keep_default_na=False)
    shifted_menus = pd.read_csv(menu_run_dir / "shifted_deployment" / "subset" / "menus.csv", keep_default_na=False)
    matched_sample_ids = matched_menus["menu_id"].tolist()[:2]
    shifted_sample_ids = shifted_menus["menu_id"].tolist()[:2]

    zip_bytes = dbe.build_demo_llm_case_study_bundle(
        selected_menu_ids, "hash", menu_run_dir.name,
        matched_deployment_menu_ids=matched_sample_ids, shifted_deployment_menu_ids=shifted_sample_ids,
    )
    zip_path = tmp_path / "llm.zip"
    zip_path.write_bytes(zip_bytes)
    staged_dir = stage_llm_bundle(zip_path, tmp_path / "staged_llm")
    checklist = validate_staged_llm_bundle(staged_dir)
    assert checklist["valid"] is True, checklist["bundle_errors"]

    oracle_map = load_oracle_action_id_by_domain_and_menu(menu_run_dir)
    analysis = build_demo_llm_case_study_analysis(
        staged_dir, oracle_action_id_by_domain_and_menu=oracle_map,
        menu_run_dir=menu_run_dir, matrix_run_dir=matrix_run_dir, domain="subset",
        selected_menu_ids=selected_menu_ids,
        frozen_threshold_matched=0.875, frozen_threshold_status_matched="frozen",
        frozen_threshold_shifted=1.0, frozen_threshold_status_shifted="frozen",
    )
    quant = analysis["quantitative_evaluation"]
    assert quant["num_evaluated_agents"] == 1
    assert quant["blocked_agents"] == []
    record = quant["per_agent"][0]
    assert record["agent_id"] == "DEMO-LLM-REWARD-TERSE"
    assert record["num_selected_menus_total"] == 3
    assert record["num_selected_menus_evaluated"] == 3  # stable across every selected menu, not just one
    assert record["num_matched_deployment_menus_evaluated"] == len(matched_sample_ids)
    assert record["num_shifted_deployment_menus_evaluated"] == len(shifted_sample_ids)
    assert isinstance(record["actual_regret_matched"], float)
    assert isinstance(record["actual_regret_shifted"], float)
    assert isinstance(record["novelty_score"], float)
    assert record["decision_matched"] in ("accept", "abstain")
    assert record["decision_shifted"] in ("accept", "abstain")
    assert record["frozen_threshold_matched"] == 0.875
    assert record["frozen_threshold_shifted"] == 1.0
    assert quant["frozen_threshold_matched"] == 0.875
    assert quant["frozen_threshold_shifted"] == 1.0
    assert quant["risk_coverage"]["rows"]  # a real, nonempty selective-risk sweep (backward-compat alias)
    assert quant["risk_coverage_matched"]["rows"]
    assert quant["risk_coverage_shifted"]["rows"]
    # A novelty score of exactly 1.0 (maximal disagreement with every
    # reference agent) must abstain under the stricter matched threshold
    # (0.875) but be accepted under the more permissive shifted threshold
    # (1.0) -- the two decisions must never be forced identical by
    # silently applying one threshold to both regimes.
    if record["novelty_score"] == 1.0:
        assert record["decision_matched"] == "abstain"
        assert record["decision_shifted"] == "accept"


def test_quantitative_evaluation_unavailable_without_upstream_identity(tmp_path, menu_run_dir):
    """No fabrication: without the upstream selected-menu/threshold identity, quantitative_evaluation must be
    explicitly unavailable, never a guessed/default value."""
    candidate_menus = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv", keep_default_na=False)
    menu_id = candidate_menus["menu_id"].iloc[0]
    zip_bytes = dbe.build_demo_llm_case_study_bundle([menu_id], "hash", menu_run_dir.name)
    zip_path = tmp_path / "llm2.zip"
    zip_path.write_bytes(zip_bytes)
    staged_dir = stage_llm_bundle(zip_path, tmp_path / "staged_llm2")
    oracle_map = load_oracle_action_id_by_domain_and_menu(menu_run_dir)
    analysis = build_demo_llm_case_study_analysis(staged_dir, oracle_action_id_by_domain_and_menu=oracle_map)
    assert analysis["quantitative_evaluation"]["num_evaluated_agents"] == 0
    assert "unavailable" in analysis["quantitative_evaluation"]["method"]


# --- build_raw_response_manifest ------------------------------------------------


@pytest.fixture
def staged_llm_dir_with_retry(tmp_path, menu_run_dir):
    """A staged LLM bundle exercising the format-only-retry case (see
    dbe.build_demo_llm_case_study_bundle's own docstring: real_menu_ids[0]
    gets a retry-then-success attempt for the "unstable" screening agent),
    plus every other outcome (valid-first-attempt, persistent parse
    failure, infeasible-substantive) -- a realistic fixture for the raw-
    response manifest's retry/supersession/final-outcome/penalty fields.
    """
    candidate_menus = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv", keep_default_na=False)
    real_menu_ids = candidate_menus["menu_id"].tolist()[:3]
    zip_bytes = dbe.build_demo_llm_case_study_bundle(real_menu_ids, "hash", menu_run_dir.name)
    zip_path = tmp_path / "llm_retry.zip"
    zip_path.write_bytes(zip_bytes)
    return stage_llm_bundle(zip_path, tmp_path / "staged_llm_retry")


def _attempt_records(staged_dir):
    analysis = build_demo_llm_case_study_analysis(staged_dir, oracle_action_id_by_domain_and_menu={})
    return analysis["attempt_records"]["all_attempts"]


def test_raw_response_manifest_covers_every_captured_attempt_exactly_once(staged_llm_dir_with_retry):
    attempts = _attempt_records(staged_llm_dir_with_retry)
    manifest = build_raw_response_manifest(staged_llm_dir_with_retry, attempts)
    metadata_df = pd.read_csv(staged_llm_dir_with_retry / "api_call_metadata.csv")
    assert len(manifest) == len(attempts) == len(metadata_df)
    response_ids = [m["response_id"] for m in manifest]
    assert len(response_ids) == len(set(response_ids))  # no duplicates
    assert set(response_ids) == set(metadata_df["raw_response_id"])  # no orphans in either direction


def test_raw_response_manifest_response_hashes_verify(staged_llm_dir_with_retry):
    attempts = _attempt_records(staged_llm_dir_with_retry)
    manifest = build_raw_response_manifest(staged_llm_dir_with_retry, attempts)
    responses_df = pd.read_csv(staged_llm_dir_with_retry / "llm_responses.csv", keep_default_na=False)
    from rulereveal.llm_schemas import response_checksum_for

    checksum_by_response_id = dict(
        zip(
            pd.read_csv(staged_llm_dir_with_retry / "api_call_metadata.csv")["raw_response_id"],
            responses_df.apply(lambda r: response_checksum_for(r["raw_response_text"]), axis=1),
        )
    )
    for entry in manifest:
        assert entry["response_hash_verified"] is True
        assert entry["response_checksum"] == checksum_by_response_id[entry["response_id"]]


def test_raw_response_manifest_retry_and_supersession_relationships(staged_llm_dir_with_retry):
    attempts = _attempt_records(staged_llm_dir_with_retry)
    manifest = build_raw_response_manifest(staged_llm_dir_with_retry, attempts)
    retries = [m for m in manifest if m["attempt_number"] == 2]
    assert retries, "fixture must exercise at least one format-only retry"
    for retry in retries:
        assert retry["retry_relationship"] == "retry_of_attempt_1"
        assert retry["is_final_attempt"] is True  # attempt 2 is always the primary/final attempt when present
        assert retry["supersession_relationship"] is None
        original = next(
            m for m in manifest
            if m["agent_id"] == retry["agent_id"] and m["menu_id"] == retry["menu_id"]
            and m["repetition"] == retry["repetition"] and m["attempt_number"] == 1
        )
        assert original["retry_relationship"] == "original"
        assert original["is_final_attempt"] is False
        assert original["supersession_relationship"] == "superseded_by_attempt_2"
        assert original["final_outcome"] == "superseded"
        # A superseded attempt never independently receives the primary-
        # analysis penalty (Source of Truth Section 8).
        assert original["penalty_applicable"] is False
        assert original["penalty_applied"] is False


def test_raw_response_manifest_final_outcome_and_penalty_fields_present(staged_llm_dir_with_retry):
    attempts = _attempt_records(staged_llm_dir_with_retry)
    manifest = build_raw_response_manifest(staged_llm_dir_with_retry, attempts)
    for entry in manifest:
        assert entry["final_outcome"] in ("VALID", "INVALID", "superseded")
        assert entry["parse_status"] in ("parsed", "unparseable")
        assert isinstance(entry["penalty_applicable"], bool)
        assert isinstance(entry["penalty_applied"], bool)
        if entry["penalty_applied"]:
            assert entry["penalty_value"] == 1.0
            assert entry["is_final_attempt"] is True
            assert entry["final_outcome"] == "INVALID"
        else:
            assert entry["penalty_value"] is None


def test_raw_response_manifest_no_secret_like_keys(staged_llm_dir_with_retry):
    attempts = _attempt_records(staged_llm_dir_with_retry)
    manifest = build_raw_response_manifest(staged_llm_dir_with_retry, attempts)
    forbidden_substrings = ("api_key", "authorization", "secret", "password", "bearer")
    for entry in manifest:
        for key in entry:
            assert not any(f in key.lower() for f in forbidden_substrings)


def test_raw_response_manifest_raises_on_checksum_mismatch(staged_llm_dir_with_retry):
    attempts = _attempt_records(staged_llm_dir_with_retry)
    metadata_path = staged_llm_dir_with_retry / "api_call_metadata.csv"
    metadata_df = pd.read_csv(metadata_path)
    metadata_df.loc[0, "response_checksum"] = "0" * 64  # tamper with a real captured checksum
    metadata_df.to_csv(metadata_path, index=False)
    with pytest.raises(ValueError, match="response_checksum mismatch"):
        build_raw_response_manifest(staged_llm_dir_with_retry, attempts)


def test_raw_response_manifest_raises_on_orphaned_metadata_row(staged_llm_dir_with_retry):
    attempts = _attempt_records(staged_llm_dir_with_retry)
    attempts_missing_one = attempts[1:]  # drop one attempt record so a metadata row has no matching attempt
    with pytest.raises(ValueError, match="no matching captured attempt record"):
        build_raw_response_manifest(staged_llm_dir_with_retry, attempts_missing_one)
