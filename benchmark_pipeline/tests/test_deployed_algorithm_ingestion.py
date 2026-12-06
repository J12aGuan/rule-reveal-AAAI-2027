"""Tests for rulereveal.deployed_algorithm_ingestion: structural/identity
validation for the deployed-algorithm out-of-library case study registry.
"""

from __future__ import annotations

import json
import zipfile

import pandas as pd
import pytest

from rulereveal.deployed_algorithm_ingestion import (
    DEPLOYED_ALGORITHM_REGISTRY_COLUMNS,
    PAPER_REPORTED_POPULATION_COUNTS,
    deployed_algorithm_bundle_paths,
    population_count_report,
    stage_deployed_algorithm_bundle,
    validate_canonical_actions,
    validate_deployed_algorithm_registry,
    validate_deterministic_repeatability,
    validate_staged_deployed_algorithm_bundle,
)
from rulereveal.zip_staging import BundleSecurityError


def _registry_row(agent_id, domain="subset", deterministic="true", seed="", represented_family="false", population_type="deployed_algorithm"):
    return {
        "algorithm_agent_id": agent_id, "domain": domain, "algorithm_family": "greedy_reward",
        "algorithm_name": "greedy_reward_v1", "algorithm_variant": "default", "implementation_version": "1.0",
        "deterministic": deterministic, "random_seed": seed, "parameter_checksum": "abc123",
        "source_snapshot": "deadbeef", "represented_family": represented_family, "population_type": population_type,
        "source": "unit_test",
    }


def test_valid_registry_has_no_errors():
    df = pd.DataFrame([_registry_row("ALG-1"), _registry_row("ALG-2")])
    errors = validate_deployed_algorithm_registry(
        df, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set(),
    )
    assert errors == []


def test_missing_columns_reported():
    df = pd.DataFrame([{"algorithm_agent_id": "ALG-1"}])
    errors = validate_deployed_algorithm_registry(df, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set())
    assert len(errors) == 1
    assert "missing required column" in errors[0]


def test_duplicate_agent_id_rejected():
    df = pd.DataFrame([_registry_row("ALG-1"), _registry_row("ALG-1")])
    errors = validate_deployed_algorithm_registry(df, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set())
    assert any("duplicate" in e for e in errors)


def test_represented_family_must_be_false():
    df = pd.DataFrame([_registry_row("ALG-1", represented_family="true")])
    errors = validate_deployed_algorithm_registry(df, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set())
    assert any("represented_family must be" in e for e in errors)


def test_population_type_must_be_deployed_algorithm():
    df = pd.DataFrame([_registry_row("ALG-1", population_type="llm")])
    errors = validate_deployed_algorithm_registry(df, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set())
    assert any("population_type must be" in e for e in errors)


def test_population_type_correct_value_has_no_error():
    df = pd.DataFrame([_registry_row("ALG-1", population_type="deployed_algorithm")])
    errors = validate_deployed_algorithm_registry(df, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set())
    assert errors == []


def test_id_collision_with_reference_agents_rejected():
    df = pd.DataFrame([_registry_row("REF-1")])
    errors = validate_deployed_algorithm_registry(
        df, reference_agent_ids={"REF-1"}, calibration_agent_ids=set(), test_agent_ids=set(),
    )
    assert any("collide" in e for e in errors)


def test_id_collision_with_llm_agents_rejected():
    df = pd.DataFrame([_registry_row("SHARED-ID")])
    errors = validate_deployed_algorithm_registry(
        df, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set(), llm_agent_ids={"SHARED-ID"},
    )
    assert any("collide" in e for e in errors)


def test_nondeterministic_agent_requires_seed():
    df = pd.DataFrame([_registry_row("ALG-RAND", deterministic="false", seed="")])
    errors = validate_deployed_algorithm_registry(df, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set())
    assert any("non-deterministic" in e and "random_seed" in e for e in errors)


def test_nondeterministic_agent_with_seed_is_valid():
    df = pd.DataFrame([_registry_row("ALG-RAND", deterministic="false", seed="42")])
    errors = validate_deployed_algorithm_registry(df, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set())
    assert errors == []


def test_population_count_report_flags_mismatch():
    df = pd.DataFrame([_registry_row("ALG-1", domain="subset")])
    report = population_count_report(df)
    assert report["subset"]["ingested_count"] == 1
    assert report["subset"]["paper_reported_count"] == PAPER_REPORTED_POPULATION_COUNTS["subset"]
    assert report["subset"]["matches_paper_reported_count"] is False


def test_population_count_report_never_raises_on_mismatch():
    # Purely informational -- confirm it doesn't raise even when wildly off.
    df = pd.DataFrame([_registry_row(f"ALG-{i}") for i in range(100)])
    report = population_count_report(df)
    assert report["subset"]["ingested_count"] == 100


def test_validate_canonical_actions_accepts_valid_and_rejects_unknown_item():
    valid_choice_ids_by_menu = {"M1": {"item_1", "item_2"}}
    errors = validate_canonical_actions({"M1": "subset:item_1|item_2"}, "subset", valid_choice_ids_by_menu)
    assert errors == []
    errors = validate_canonical_actions({"M1": "subset:item_1|item_99"}, "subset", valid_choice_ids_by_menu)
    assert len(errors) == 1
    assert "M1" in errors[0]


def test_validate_deterministic_repeatability_matching_repeats_ok():
    errors = validate_deterministic_repeatability("ALG-1", True, [{"M1": "subset:item_1"}, {"M1": "subset:item_1"}])
    assert errors == []


def test_validate_deterministic_repeatability_mismatch_rejected():
    errors = validate_deterministic_repeatability("ALG-1", True, [{"M1": "subset:item_1"}, {"M1": "subset:item_2"}])
    assert len(errors) == 1
    assert "ALG-1" in errors[0]


def test_validate_deterministic_repeatability_skipped_for_randomized_agents():
    errors = validate_deterministic_repeatability("ALG-1", False, [{"M1": "subset:item_1"}, {"M1": "subset:item_2"}])
    assert errors == []


def test_validate_deterministic_repeatability_skipped_with_single_repetition():
    errors = validate_deterministic_repeatability("ALG-1", True, [{"M1": "subset:item_1"}])
    assert errors == []


# --- Bundle staging/validation ------------------------------------------------


def _write_deployed_algorithm_bundle_zip(tmp_path, registry_rows, manifest=None, corrupt_extra_path=None):
    zip_path = tmp_path / "bundle.zip"
    registry_csv = pd.DataFrame(registry_rows).to_csv(index=False)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("deployed_algorithm_registry.csv", registry_csv)
        zf.writestr("manifest.json", json.dumps(manifest or {"data_source": "external"}))
        for domain in ("subset", "scheduling"):
            actions_df = pd.DataFrame({"algorithm_agent_id": [r["algorithm_agent_id"] for r in registry_rows]}).set_index("algorithm_agent_id")
            actions_df["M1"] = "subset:item_1" if domain == "subset" else "schedule:job_1"
            for bank_file in ("candidate_actions.csv", "matched_deployment_actions.csv", "shifted_deployment_actions.csv"):
                zf.writestr(f"{domain}/{bank_file}", actions_df.to_csv())
        if corrupt_extra_path:
            zf.writestr(corrupt_extra_path, "malicious content")
    return zip_path


def test_deployed_algorithm_bundle_paths_covers_both_domains():
    paths = deployed_algorithm_bundle_paths()
    assert "deployed_algorithm_registry.csv" in paths
    assert "manifest.json" in paths
    assert "subset/candidate_actions.csv" in paths
    assert "scheduling/shifted_deployment_actions.csv" in paths


def test_stage_deployed_algorithm_bundle_extracts_expected_files(tmp_path):
    zip_path = _write_deployed_algorithm_bundle_zip(tmp_path, [_registry_row("ALG-1")])
    staged = stage_deployed_algorithm_bundle(zip_path, tmp_path / "staged")
    assert (staged / "deployed_algorithm_registry.csv").is_file()
    assert (staged / "subset" / "candidate_actions.csv").is_file()


def test_stage_deployed_algorithm_bundle_rejects_unexpected_path(tmp_path):
    zip_path = _write_deployed_algorithm_bundle_zip(tmp_path, [_registry_row("ALG-1")], corrupt_extra_path="evil.py")
    with pytest.raises(BundleSecurityError):
        stage_deployed_algorithm_bundle(zip_path, tmp_path / "staged")


def test_validate_staged_deployed_algorithm_bundle_valid_bundle(tmp_path):
    zip_path = _write_deployed_algorithm_bundle_zip(tmp_path, [_registry_row("ALG-1")])
    staged = stage_deployed_algorithm_bundle(zip_path, tmp_path / "staged")
    result = validate_staged_deployed_algorithm_bundle(
        staged, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set(),
        valid_choice_ids_by_domain_and_menu={"subset": {"M1": {"item_1"}}, "scheduling": {"M1": {"job_1"}}},
    )
    assert result["valid"] is True
    assert result["data_source"] == "external"
    assert result["final_paper_eligible"] is True
    assert result["population_count_report"] is not None


def test_validate_staged_deployed_algorithm_bundle_missing_registry(tmp_path):
    staged = tmp_path / "staged"
    staged.mkdir()
    result = validate_staged_deployed_algorithm_bundle(staged, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set())
    assert result["valid"] is False
    assert "missing required file" in result["bundle_errors"][0]


def test_validate_staged_deployed_algorithm_bundle_rejects_unknown_item_reference(tmp_path):
    zip_path = _write_deployed_algorithm_bundle_zip(tmp_path, [_registry_row("ALG-1")])
    staged = stage_deployed_algorithm_bundle(zip_path, tmp_path / "staged")
    result = validate_staged_deployed_algorithm_bundle(
        staged, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set(),
        valid_choice_ids_by_domain_and_menu={"subset": {"M1": {"item_99"}}, "scheduling": {"M1": {"job_1"}}},
    )
    assert result["valid"] is False
    assert any("unknown component" in e for e in result["bundle_errors"])


def test_validate_staged_deployed_algorithm_bundle_demo_synthetic_not_paper_eligible(tmp_path):
    zip_path = _write_deployed_algorithm_bundle_zip(tmp_path, [_registry_row("ALG-1")], manifest={"data_source": "demo_synthetic"})
    staged = stage_deployed_algorithm_bundle(zip_path, tmp_path / "staged")
    result = validate_staged_deployed_algorithm_bundle(staged, reference_agent_ids=set(), calibration_agent_ids=set(), test_agent_ids=set())
    assert result["valid"] is True
    assert result["final_paper_eligible"] is False
