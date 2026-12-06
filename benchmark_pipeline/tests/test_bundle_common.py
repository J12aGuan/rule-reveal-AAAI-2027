"""Tests for rulereveal.bundle_common: the shared manifest/checksum/ZIP
builder used by all three paper-deliverable bundles.
"""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from rulereveal.bundle_common import (
    BUNDLE_MANIFEST_SCHEMA_VERSION,
    BundleFile,
    build_bundle_manifest,
    build_bundle_zip,
    detect_stale_checksums,
    read_bundle_files,
)
from rulereveal.path_sanitizer import PathSanitizer


def test_read_bundle_files_computes_checksum_and_size(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("agent_id,value\nA,1\n", encoding="utf-8")
    contents, file_list = read_bundle_files([BundleFile("a.csv", p, "label")])
    assert contents == [("a.csv", p.read_bytes())]
    assert file_list[0]["path"] == "a.csv"
    assert file_list[0]["size_bytes"] == len(p.read_bytes())
    assert len(file_list[0]["sha256"]) == 64


def test_read_bundle_files_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        read_bundle_files([BundleFile("missing.csv", tmp_path / "missing.csv")])


def test_detect_stale_checksums_no_change(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("x", encoding="utf-8")
    _, file_list = read_bundle_files([BundleFile("a.csv", p)])
    mismatches = detect_stale_checksums(file_list, [BundleFile("a.csv", p)])
    assert mismatches == []


def test_detect_stale_checksums_detects_content_change(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("x", encoding="utf-8")
    _, file_list = read_bundle_files([BundleFile("a.csv", p)])
    p.write_text("y", encoding="utf-8")  # upstream artifact changed
    mismatches = detect_stale_checksums(file_list, [BundleFile("a.csv", p)])
    assert len(mismatches) == 1
    assert "a.csv" in mismatches[0]


def test_detect_stale_checksums_detects_deleted_file(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("x", encoding="utf-8")
    _, file_list = read_bundle_files([BundleFile("a.csv", p)])
    p.unlink()
    mismatches = detect_stale_checksums(file_list, [BundleFile("a.csv", p)])
    assert "no longer exists" in mismatches[0]


def test_build_bundle_manifest_has_required_fields():
    manifest = build_bundle_manifest(
        bundle_type="main_results", bundle_filename="02_main_results_seed2099.zip",
        run_id="seed_2099_cfg_8f11d6007bac", full_config_hash="abc123",
        matrix_bundle_id="bundle-1", matrix_bundle_checksums={"reference": "deadbeef"},
        source_snapshot="snapshot-checksum", analysis_implementation_version="3",
        upstream_ids={"result_id": "r1"}, file_list=[{"path": "x.csv", "sha256": "a" * 64, "size_bytes": 10}],
        data_source="demo_synthetic", final_paper_eligible=False,
        readiness="blocked", blocking_reasons=["matrices are demo_synthetic"],
        artifact_class="official", official_result=True,
        analysis_complete=False, demo_ready=False, official_ready=False, paper_eligible=False,
    )
    assert manifest["bundle_schema_version"] == BUNDLE_MANIFEST_SCHEMA_VERSION
    assert manifest["bundle_type"] == "main_results"
    assert manifest["run_id"] == "seed_2099_cfg_8f11d6007bac"
    assert manifest["readiness"] == "blocked"
    assert manifest["final_paper_eligible"] is False
    assert "created_at" in manifest
    assert "generation_timestamp" in manifest
    assert manifest["artifact_class"] == "official"
    assert manifest["official_result"] is True
    assert manifest["source_snapshot"] == "snapshot-checksum"
    assert "code_commit" not in manifest


def test_build_bundle_zip_contains_manifest_readme_and_contents(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    contents, file_list = read_bundle_files([BundleFile("data.csv", p)])
    manifest = build_bundle_manifest(
        bundle_type="main_results", bundle_filename="02_main_results_seed2099.zip",
        run_id="seed_2099_cfg_8f11d6007bac", full_config_hash="abc123",
        matrix_bundle_id="bundle-1", matrix_bundle_checksums=None,
        source_snapshot=None, analysis_implementation_version="3",
        upstream_ids={}, file_list=file_list,
        data_source="external", final_paper_eligible=True,
        readiness="ready", blocking_reasons=[],
        artifact_class="official", official_result=True,
        analysis_complete=True, demo_ready=False, official_ready=True, paper_eligible=True,
    )
    zip_bytes = build_bundle_zip(manifest=manifest, contents=contents, readme_lines=["Hello README"])
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert names == {"data.csv", "manifest.json", "README.md", "contents.json"}
        assert zf.read("README.md").decode("utf-8") == "Hello README"
        manifest_out = json.loads(zf.read("manifest.json"))
        assert manifest_out["run_id"] == "seed_2099_cfg_8f11d6007bac"
        contents_out = json.loads(zf.read("contents.json"))
        assert contents_out["included"] == ["data.csv"]
        assert contents_out["file_count"] == 1


def test_build_bundle_zip_sanitizes_manifest_and_readme(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("a\n", encoding="utf-8")
    contents, file_list = read_bundle_files([BundleFile("data.csv", p)])
    secret_path = str(tmp_path)
    manifest = build_bundle_manifest(
        bundle_type="robustness", bundle_filename="03_robustness_seed2099.zip",
        run_id="seed_2099_cfg_8f11d6007bac", full_config_hash="abc123",
        matrix_bundle_id=None, matrix_bundle_checksums=None,
        source_snapshot=None, analysis_implementation_version="3",
        upstream_ids={"note": secret_path}, file_list=file_list,
        data_source="demo_synthetic", final_paper_eligible=False,
        readiness="blocked", blocking_reasons=[f"see {secret_path}"],
        artifact_class="demo", official_result=False,
        analysis_complete=False, demo_ready=False, official_ready=False, paper_eligible=False,
    )
    sanitizer = PathSanitizer(repo_root=tmp_path)
    zip_bytes = build_bundle_zip(
        manifest=manifest, contents=contents, readme_lines=[f"local path: {secret_path}"], sanitizer=sanitizer,
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        readme_text = zf.read("README.md").decode("utf-8")
        manifest_text = zf.read("manifest.json").decode("utf-8")
        assert secret_path not in readme_text
        assert secret_path not in manifest_text
