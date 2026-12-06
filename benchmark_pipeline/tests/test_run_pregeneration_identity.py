"""Tests for rulereveal.run_pregeneration_identity -- the official,
selected-run-scoped pre-generation identity check, and the checksum-
verified loading of a run's saved detailed pre-generation checklist.

Every test that doesn't need real saved artifacts passes a hand-built
manifest dict directly with run_dir=None (the "no filesystem access at
all" mode) -- proof that identity checks never touch a live configs/*.yaml
file or a client-supplied seed. Tests that need the detailed-checklist
path build a tiny real run_dir under tmp_path instead.
"""

from __future__ import annotations

import json

import pytest

from rulereveal.run_identity import build_run_id
from rulereveal.run_pregeneration_identity import (
    DETAILED_VALIDATION_FILENAME,
    PREGENERATION_ARTIFACT_SCHEMA_VERSION,
    RESOLVED_CONFIG_FILENAME,
    build_pregeneration_artifacts_manifest_entry,
    evaluate_run_pregeneration_identity,
    load_verified_detailed_validation,
)

_FULL_HASH = "8f11d6007bac9374d14de170bfe78e29bce7b9c9907562691d1278b47af1d67e"
_SHORT_HASH = _FULL_HASH[:12]


def _base_manifest(**overrides) -> dict:
    manifest = {
        "run_id": build_run_id(2099, _FULL_HASH),
        "root_seed": 2099,
        "full_config_hash": _FULL_HASH,
        "short_config_hash": _SHORT_HASH,
        "generator_version": "3.0.0",
        "run_schema_version": 2,
        "run_status": "frozen",
        "config_checksums": {
            "configs/subset_generation.yaml": "abc123",
            "configs/scheduling_generation.yaml": "def456",
        },
    }
    manifest.update(overrides)
    return manifest


# --- Identity checks (no run_dir at all) -----------------------------------------


def test_consistent_manifest_is_valid_with_all_checks_passing_or_warning():
    result = evaluate_run_pregeneration_identity(_base_manifest())
    assert result["valid"] is True
    assert result["run_id"] == build_run_id(2099, _FULL_HASH)
    assert result["root_seed"] == 2099
    assert result["full_config_hash"] == _FULL_HASH
    assert result["generator_version"] == "3.0.0"
    assert result["run_status"] == "frozen"
    assert result["detailed_checklist_available"] is False
    assert result["detailed_validation"] is None
    statuses = {c["status"] for c in result["checks"]}
    assert "fail" not in statuses
    # No "pregeneration_artifacts" manifest entry (a legacy/older run, e.g.
    # the real seed_2099 run) -- always honestly reported as unavailable,
    # never silently reconstructed from live configuration.
    detailed = next(c for c in result["checks"] if c["requirement"].startswith("Detailed configuration checklist"))
    assert detailed["status"] == "warn"
    assert detailed["actual"] == "unavailable"


def test_mismatched_root_seed_fails_identity_check():
    manifest = _base_manifest(root_seed=2100)  # run_id still encodes seed 2099
    result = evaluate_run_pregeneration_identity(manifest)
    assert result["valid"] is False
    identity_check = next(c for c in result["checks"] if c["requirement"].startswith("Recorded run ID matches"))
    assert identity_check["status"] == "fail"


def test_mismatched_full_hash_fails_identity_check():
    other_hash = "1" * 64
    manifest = _base_manifest(full_config_hash=other_hash)  # run_id still encodes the original hash
    result = evaluate_run_pregeneration_identity(manifest)
    assert result["valid"] is False


def test_short_hash_not_a_prefix_of_full_hash_fails():
    manifest = _base_manifest(short_config_hash="ffffffffffff")
    result = evaluate_run_pregeneration_identity(manifest)
    assert result["valid"] is False
    prefix_check = next(c for c in result["checks"] if "prefix" in c["requirement"])
    assert prefix_check["status"] == "fail"


def test_missing_config_checksums_warns_but_does_not_fail_and_never_substitutes_live_config():
    manifest = _base_manifest()
    del manifest["config_checksums"]
    result = evaluate_run_pregeneration_identity(manifest)
    assert result["valid"] is True  # missing checksums is a warning, not a failure
    checksum_check = next(c for c in result["checks"] if c["requirement"].startswith("Generation-config file checksums"))
    assert checksum_check["status"] == "warn"
    assert checksum_check["actual"] == "not recorded"


def test_missing_identity_fields_fails_rather_than_guessing():
    result = evaluate_run_pregeneration_identity({"run_id": "seed_1_cfg_aaaaaaaaaaaa"})
    assert result["valid"] is False


def test_function_signature_has_no_seed_or_config_path_parameter():
    """Structural guarantee: the only parameters are `manifest` and
    (optionally) `run_dir` -- there is no seed/config-path parameter at
    all, so this function cannot read a live configs/*.yaml file or any
    client-supplied seed, by construction.
    """
    import inspect

    params = list(inspect.signature(evaluate_run_pregeneration_identity).parameters)
    assert params == ["manifest", "run_dir"]
    assert inspect.signature(evaluate_run_pregeneration_identity).parameters["run_dir"].default is None


# --- Detailed-checklist artifact writer/loader -----------------------------------


def _write_valid_artifacts(run_dir, detailed_validation: dict | None = None) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved_config = {"subset": {"candidate_standard_menus": 250}, "scheduling": {"candidate_standard_menus": 250}}
    if detailed_validation is None:
        detailed_validation = {
            "valid": True, "predicted_run_id": build_run_id(2099, _FULL_HASH), "configuration_hash": _FULL_HASH,
            "checks": [{"requirement": "Seed is a valid integer", "target": "int", "actual": "2099", "status": "pass", "explanation": "ok"}],
            "existing_run": None,
        }
    (run_dir / RESOLVED_CONFIG_FILENAME).write_text(json.dumps(resolved_config), encoding="utf-8")
    (run_dir / DETAILED_VALIDATION_FILENAME).write_text(json.dumps(detailed_validation), encoding="utf-8")
    (run_dir / "pre_generation_validation.pdf").write_bytes(b"%PDF-1.4 fake pdf bytes for test purposes")
    return build_pregeneration_artifacts_manifest_entry(run_dir)


def test_build_pregeneration_artifacts_manifest_entry_records_real_checksums(tmp_path):
    run_dir = tmp_path / "run"
    entry = _write_valid_artifacts(run_dir)
    assert entry["schema_version"] == PREGENERATION_ARTIFACT_SCHEMA_VERSION
    assert set(entry["files"]) == {"resolved_config_json", "validation_json", "validation_pdf"}
    assert set(entry["checksums"]) == {"resolved_config_json", "validation_json", "validation_pdf"}
    # Every checksum is a real SHA-256 hex digest, distinct per file.
    assert len(set(entry["checksums"].values())) == 3
    for checksum in entry["checksums"].values():
        assert len(checksum) == 64
        int(checksum, 16)  # raises if not valid hex


def test_load_verified_detailed_validation_returns_none_when_no_artifacts_entry(tmp_path):
    manifest = _base_manifest()  # no "pregeneration_artifacts" key
    result, checks = load_verified_detailed_validation(tmp_path, manifest)
    assert result is None
    assert checks == []


def test_load_verified_detailed_validation_succeeds_for_intact_artifacts(tmp_path):
    run_dir = tmp_path / "run"
    entry = _write_valid_artifacts(run_dir)
    manifest = _base_manifest(pregeneration_artifacts=entry)
    result, checks = load_verified_detailed_validation(run_dir, manifest)
    assert result is not None
    assert result["configuration_hash"] == _FULL_HASH
    assert len(checks) == 1
    assert checks[0]["status"] == "pass"


@pytest.mark.parametrize("tampered_file", [RESOLVED_CONFIG_FILENAME, DETAILED_VALIDATION_FILENAME, "pre_generation_validation.pdf"])
def test_load_verified_detailed_validation_fails_closed_on_tampering(tmp_path, tampered_file):
    run_dir = tmp_path / "run"
    entry = _write_valid_artifacts(run_dir)
    manifest = _base_manifest(pregeneration_artifacts=entry)

    # Tamper with the file's *content* after its checksum was recorded --
    # simulates someone hand-editing a saved artifact post-generation.
    (run_dir / tampered_file).write_bytes(b"tampered content, does not match recorded checksum")

    result, checks = load_verified_detailed_validation(run_dir, manifest)
    assert result is None
    assert len(checks) == 1
    assert checks[0]["status"] == "fail"
    assert tampered_file in checks[0]["explanation"]


def test_load_verified_detailed_validation_fails_closed_on_missing_file(tmp_path):
    run_dir = tmp_path / "run"
    entry = _write_valid_artifacts(run_dir)
    manifest = _base_manifest(pregeneration_artifacts=entry)
    (run_dir / DETAILED_VALIDATION_FILENAME).unlink()

    result, checks = load_verified_detailed_validation(run_dir, manifest)
    assert result is None
    assert checks[0]["status"] == "fail"
    assert "missing" in checks[0]["explanation"]


def test_load_verified_detailed_validation_fails_closed_on_unparsable_json(tmp_path):
    run_dir = tmp_path / "run"
    entry = _write_valid_artifacts(run_dir)
    manifest = _base_manifest(pregeneration_artifacts=entry)
    # Recompute the checksum entry to match the corrupted (but still
    # checksummed) file, isolating this test to the "parses as JSON" case.
    (run_dir / DETAILED_VALIDATION_FILENAME).write_bytes(b"not valid json {{{")
    entry = build_pregeneration_artifacts_manifest_entry(run_dir)
    manifest = _base_manifest(pregeneration_artifacts=entry)

    result, checks = load_verified_detailed_validation(run_dir, manifest)
    assert result is None
    assert checks[0]["status"] == "fail"


# --- evaluate_run_pregeneration_identity with run_dir -----------------------------


def test_evaluate_with_run_dir_and_intact_artifacts_shows_detailed_checklist(tmp_path):
    run_dir = tmp_path / "run"
    entry = _write_valid_artifacts(run_dir)
    manifest = _base_manifest(pregeneration_artifacts=entry)

    result = evaluate_run_pregeneration_identity(manifest, run_dir=run_dir)
    assert result["valid"] is True
    assert result["detailed_checklist_available"] is True
    assert result["detailed_validation"]["configuration_hash"] == _FULL_HASH
    detailed_row = next(c for c in result["checks"] if c["requirement"].startswith("Detailed configuration checklist"))
    assert detailed_row["status"] == "pass"
    integrity_row = next(c for c in result["checks"] if "integrity verification" in c["requirement"])
    assert integrity_row["status"] == "pass"


def test_evaluate_with_run_dir_and_tampered_artifacts_fails_not_mixed(tmp_path):
    run_dir = tmp_path / "run"
    entry = _write_valid_artifacts(run_dir)
    manifest = _base_manifest(pregeneration_artifacts=entry)
    (run_dir / DETAILED_VALIDATION_FILENAME).write_bytes(b"tampered")

    result = evaluate_run_pregeneration_identity(manifest, run_dir=run_dir)
    assert result["valid"] is False
    assert result["detailed_checklist_available"] is False
    assert result["detailed_validation"] is None
    integrity_row = next(c for c in result["checks"] if "integrity verification" in c["requirement"])
    assert integrity_row["status"] == "fail"
    # Never a second, redundant "unavailable" row alongside the failure.
    detailed_rows = [c for c in result["checks"] if c["requirement"].startswith("Detailed configuration checklist")]
    assert len(detailed_rows) == 0


def test_evaluate_with_artifacts_recorded_but_no_run_dir_given_is_explicit(tmp_path):
    run_dir = tmp_path / "run"
    entry = _write_valid_artifacts(run_dir)
    manifest = _base_manifest(pregeneration_artifacts=entry)

    result = evaluate_run_pregeneration_identity(manifest, run_dir=None)
    assert result["detailed_checklist_available"] is False
    detailed_row = next(c for c in result["checks"] if c["requirement"].startswith("Detailed configuration checklist"))
    assert detailed_row["status"] == "warn"
    assert "not verified in this context" in detailed_row["actual"]
