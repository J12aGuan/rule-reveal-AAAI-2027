"""Tests for rulereveal.generation_runner.generate_run: the in-process,
reusable generation entry point behind both the CLI script and the
dashboard's background generation job.
"""

from __future__ import annotations

import pytest

from rulereveal.generation_runner import GenerationCancelled, generate_run
from rulereveal.validation import ValidationError
from tests.conftest import SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH


def test_generate_run_produces_six_banks_and_never_marks_frozen(tmp_path):
    result = generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=101, output_dir=tmp_path / "data", num_menus=5, skip_previews=True,
    )
    assert result["reused"] is False
    # Freezing is manual, never automatic -- even though this call used a
    # config that would produce a "sample"-style manifest either way, the
    # value must never be "frozen" straight out of generation.
    assert result["run_status"] in ("sample", "generated")
    assert result["run_status"] != "frozen"
    for domain in ("subset", "scheduling"):
        for bank in ("candidate", "matched_deployment", "shifted_deployment"):
            assert result["manifest"]["banks"][domain][bank]["num_menus"] > 0
    assert (result["run_dir"] / "manifest.json").exists()
    assert result["catalog_path"].exists()


def test_generate_run_reports_progress_stages(tmp_path):
    seen = []
    generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=102, output_dir=tmp_path / "data", num_menus=5, skip_previews=True,
        on_stage=seen.append,
    )
    assert "loading_config" in seen
    assert "checking_parity" in seen
    assert "computing_identity" in seen
    assert "generating_banks" in seen
    assert "rebuilding_catalog" in seen
    assert "done" in seen
    assert seen.index("loading_config") < seen.index("generating_banks") < seen.index("done")


def test_generate_run_reuses_existing_valid_run_without_regenerating(tmp_path):
    first = generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=103, output_dir=tmp_path / "data", num_menus=5, skip_previews=True,
    )
    assert first["reused"] is False
    manifest_before = (first["run_dir"] / "manifest.json").read_text(encoding="utf-8")

    second = generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=103, output_dir=tmp_path / "data", num_menus=999,  # ignored when reusing
        skip_previews=True,
    )
    assert second["reused"] is True
    assert second["run_id"] == first["run_id"]
    assert (second["run_dir"] / "manifest.json").read_text(encoding="utf-8") == manifest_before


def test_generate_run_cancelled_before_writing_raises_and_writes_nothing(tmp_path):
    output_dir = tmp_path / "data"
    with pytest.raises(GenerationCancelled):
        generate_run(
            subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
            seed=104, output_dir=output_dir, num_menus=5, skip_previews=True,
            cancel_check=lambda: True,
        )
    assert not (output_dir / "runs").exists() or list((output_dir / "runs").iterdir()) == []


def test_generate_run_parity_failure_leaves_no_partial_run(tmp_path):
    import yaml

    broken_scheduling = tmp_path / "broken_scheduling.yaml"
    data = yaml.safe_load(SCHEDULING_CONFIG_PATH.read_text(encoding="utf-8"))
    data["deployment_template"]["matched_deadline_range"] = [999, 1000]
    broken_scheduling.write_text(yaml.safe_dump(data), encoding="utf-8")

    output_dir = tmp_path / "data"
    with pytest.raises(ValidationError):
        generate_run(
            subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=broken_scheduling,
            seed=105, output_dir=output_dir, num_menus=5, skip_previews=True,
        )
    assert not (output_dir / "runs").exists() or list((output_dir / "runs").iterdir()) == []


def test_generate_run_rebuilds_catalog_to_include_new_run(tmp_path):
    import json

    output_dir = tmp_path / "data"
    result = generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=106, output_dir=output_dir, num_menus=5, skip_previews=True,
    )
    catalog = json.loads(result["catalog_path"].read_text(encoding="utf-8"))
    assert any(r["run_id"] == result["run_id"] for r in catalog["runs"])


# --- Immutable pre-generation artifacts (resolved config / detailed checklist / PDF) ---


def test_generate_run_writes_pregeneration_artifacts_with_verifiable_checksums(tmp_path):
    import json

    from rulereveal.generators.common import sha256_of_file
    from rulereveal.run_pregeneration_identity import (
        DETAILED_VALIDATION_FILENAME,
        DETAILED_VALIDATION_PDF_FILENAME,
        PREGENERATION_ARTIFACT_SCHEMA_VERSION,
        RESOLVED_CONFIG_FILENAME,
    )

    result = generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=201, output_dir=tmp_path / "data", num_menus=5, skip_previews=True,
    )
    run_dir = result["run_dir"]

    for filename in (RESOLVED_CONFIG_FILENAME, DETAILED_VALIDATION_FILENAME, DETAILED_VALIDATION_PDF_FILENAME):
        assert (run_dir / filename).is_file()
    assert (run_dir / DETAILED_VALIDATION_PDF_FILENAME).read_bytes()[:5] == b"%PDF-"

    manifest = result["manifest"]
    artifacts = manifest["pregeneration_artifacts"]
    assert artifacts["schema_version"] == PREGENERATION_ARTIFACT_SCHEMA_VERSION
    for key, rel_path in artifacts["files"].items():
        assert sha256_of_file(run_dir / rel_path) == artifacts["checksums"][key]

    detailed_validation = json.loads((run_dir / DETAILED_VALIDATION_FILENAME).read_text(encoding="utf-8"))
    assert detailed_validation["valid"] is True
    assert detailed_validation["predicted_run_id"] == result["run_id"]
    assert len(detailed_validation["checks"]) > 0


def test_generate_run_pregeneration_artifacts_contain_no_local_absolute_paths(tmp_path):
    result = generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=202, output_dir=tmp_path / "data", num_menus=5, skip_previews=True,
    )
    run_dir = result["run_dir"]
    resolved_text = (run_dir / "resolved_generation_config.json").read_text(encoding="utf-8")
    validation_text = (run_dir / "pre_generation_validation.json").read_text(encoding="utf-8")
    pdf_bytes = (run_dir / "pre_generation_validation.pdf").read_bytes()

    for forbidden in ("/Users/", "/home/", "C:\\", str(SUBSET_CONFIG_PATH.parent.parent)):
        assert forbidden not in resolved_text
        assert forbidden not in validation_text
    assert b"/Users/" not in pdf_bytes
    assert "configs/subset" in validation_text or "configs/scheduling" in validation_text


def test_generate_run_resolved_config_matches_the_configs_actually_used(tmp_path):
    import json

    result = generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=203, output_dir=tmp_path / "data", num_menus=5, skip_previews=True,
    )
    resolved = json.loads((result["run_dir"] / "resolved_generation_config.json").read_text(encoding="utf-8"))
    assert resolved["full_config_hash"] == result["full_config_hash"]
    assert resolved["root_seed"] == 203
    assert resolved["subset"]["oracle_tie_count_threshold"] == pytest.approx(
        __import__("yaml").safe_load(SUBSET_CONFIG_PATH.read_text())["oracle_tie_count_threshold"],
    )


def test_generate_run_reusing_an_existing_run_does_not_rewrite_its_pregeneration_artifacts(tmp_path):
    first = generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=204, output_dir=tmp_path / "data", num_menus=5, skip_previews=True,
    )
    artifact_bytes_before = (first["run_dir"] / "pre_generation_validation.json").read_bytes()

    second = generate_run(
        subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        seed=204, output_dir=tmp_path / "data", num_menus=5, skip_previews=True,
    )
    assert second["reused"] is True
    assert (second["run_dir"] / "pre_generation_validation.json").read_bytes() == artifact_bytes_before
