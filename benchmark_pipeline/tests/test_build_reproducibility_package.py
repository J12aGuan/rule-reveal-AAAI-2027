"""Tests for scripts/build_reproducibility_package.py and its shared
rulereveal.reproducibility_package module: assembling the one immutable
reproducibility package (Work Packet J10) from four already-built bundle
zips (Official or Demo track).
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rulereveal.reproducibility_package import BUNDLE_TYPE_ORDER, build_reproducibility_package  # noqa: E402

_SCRIPT_PATH = REPO_ROOT / "scripts" / "build_reproducibility_package.py"
_spec = importlib.util.spec_from_file_location("build_reproducibility_package_script", _SCRIPT_PATH)
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
build_from_bundles_dir = _module.build_from_bundles_dir


def _fake_bundle_zip_bytes(*, manifest: dict, extra_files: dict[str, bytes] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        for name, data in (extra_files or {}).items():
            zf.writestr(name, data)
    return buffer.getvalue()


def _fake_official_bundle_bytes() -> dict[str, bytes]:
    core = _fake_bundle_zip_bytes(manifest={
        "run_id": "seed_2099_cfg_8f11d6007bac", "matrix_bundle_id": "abc123",
        "source_snapshot": "deadbeef", "menu_bank_hash": "menuhash", "agent_registry_hash": "registryhash",
    })
    robustness = _fake_bundle_zip_bytes(
        manifest={"run_id": "seed_2099_cfg_8f11d6007bac"},
        extra_files={
            "claim_audit.json": json.dumps([{"claim_id": "x", "status": "pass"}]).encode(),
            "claim_audit.html": b"<html>claims</html>",
            "scaling_grid.json": json.dumps({
                "hardware": {"platform": "test-platform"},
                "software_environment": {"python_version": "3.14.0"},
            }).encode(),
        },
    )
    main_results = _fake_bundle_zip_bytes(manifest={"run_id": "seed_2099_cfg_8f11d6007bac"})
    llm_case_study = _fake_bundle_zip_bytes(manifest={"run_id": "seed_2099_cfg_8f11d6007bac"})
    return {
        "core_matrices": core, "main_results": main_results,
        "robustness": robustness, "llm_case_study": llm_case_study,
    }


def _fake_demo_bundle_bytes() -> dict[str, bytes]:
    core = _fake_bundle_zip_bytes(manifest={
        "run_id": "seed_2099_cfg_8f11d6007bac", "matrix_bundle_id": "demo123",
        "source_snapshot": "deadbeef", "menu_bank_hash": "menuhash", "agent_registry_hash": "registryhash",
    })
    robustness = _fake_bundle_zip_bytes(
        manifest={"run_id": "seed_2099_cfg_8f11d6007bac"},
        extra_files={
            "claim_audit_demo.json": json.dumps([{"claim_id": "x", "status": "pass"}]).encode(),
            "claim_audit_demo.html": b"<html>demo claims</html>",
            "scaling_grid_demo.json": json.dumps({"hardware": {"platform": "test-platform"}}).encode(),
        },
    )
    main_results = _fake_bundle_zip_bytes(manifest={"run_id": "seed_2099_cfg_8f11d6007bac"})
    llm_case_study = _fake_bundle_zip_bytes(manifest={"run_id": "seed_2099_cfg_8f11d6007bac"})
    return {
        "core_matrices": core, "main_results": main_results,
        "robustness": robustness, "llm_case_study": llm_case_study,
    }


@pytest.fixture()
def bundles_dir(tmp_path) -> Path:
    bundle_bytes = _fake_official_bundle_bytes()
    d = tmp_path / "Output"
    d.mkdir()
    filenames = {
        "core_matrices": "01_core_matrices_seed2099.zip", "main_results": "02_main_results_seed2099.zip",
        "robustness": "03_robustness_seed2099.zip", "llm_case_study": "04_llm_case_study_seed2099.zip",
    }
    for bundle_type, filename in filenames.items():
        (d / filename).write_bytes(bundle_bytes[bundle_type])
    return d


# --- Shared bytes-based function (rulereveal.reproducibility_package) -----

def test_build_reproducibility_package_contains_all_four_bundles_unchanged():
    bundle_bytes = _fake_official_bundle_bytes()
    package_bytes = build_reproducibility_package(bundle_bytes, official=True)
    zf = zipfile.ZipFile(io.BytesIO(package_bytes))
    names = set(zf.namelist())
    for bundle_type, filename in zip(
        BUNDLE_TYPE_ORDER,
        ("01_core_matrices_seed2099.zip", "02_main_results_seed2099.zip",
         "03_robustness_seed2099.zip", "04_llm_case_study_seed2099.zip"),
    ):
        assert filename in names
        assert zf.read(filename) == bundle_bytes[bundle_type]


def test_build_reproducibility_package_manifest_carries_identity_and_checksums():
    bundle_bytes = _fake_official_bundle_bytes()
    package_bytes = build_reproducibility_package(bundle_bytes, official=True)
    zf = zipfile.ZipFile(io.BytesIO(package_bytes))
    manifest = json.loads(zf.read("MANIFEST.json"))
    assert manifest["run_id"] == "seed_2099_cfg_8f11d6007bac"
    assert manifest["matrix_bundle_id"] == "abc123"
    assert manifest["source_snapshot"] == "deadbeef"
    assert "code_commit" not in manifest
    assert manifest["menu_bank_hash"] == "menuhash"
    assert manifest["agent_registry_hash"] == "registryhash"
    assert manifest["hardware"] == {"platform": "test-platform"}
    assert manifest["artifact_class"] == "official"
    assert manifest["official_result"] is True
    assert len(manifest["bundles"]) == 4
    for name, entry in manifest["bundles"].items():
        assert entry["sha256"] == hashlib.sha256(zf.read(name)).hexdigest()


def test_build_reproducibility_package_includes_claim_ledger_verbatim():
    bundle_bytes = _fake_official_bundle_bytes()
    package_bytes = build_reproducibility_package(bundle_bytes, official=True)
    zf = zipfile.ZipFile(io.BytesIO(package_bytes))
    ledger = json.loads(zf.read("CLAIM_LEDGER.json"))
    assert ledger == [{"claim_id": "x", "status": "pass"}]
    assert b"claims" in zf.read("CLAIM_LEDGER.html")


def test_build_reproducibility_package_includes_repro_docs_and_checklist():
    bundle_bytes = _fake_official_bundle_bytes()
    package_bytes = build_reproducibility_package(bundle_bytes, official=True)
    zf = zipfile.ZipFile(io.BytesIO(package_bytes))
    names = set(zf.namelist())
    assert "REPRODUCE.md" in names
    assert "AAAI_CHECKLIST.md" in names
    assert "requirements-frozen.txt" in names
    reproduce_text = zf.read("REPRODUCE.md").decode()
    assert "seed_2099_cfg_8f11d6007bac" in reproduce_text
    assert "abc123" in reproduce_text
    assert "source_snapshot: `deadbeef`" in reproduce_text
    assert "code_commit" not in reproduce_text


def test_build_reproducibility_package_never_surfaces_a_legacy_code_commit():
    """A core manifest persisted before the source-snapshot change carries
    only a legacy code_commit key -- a publicly resolvable repository commit
    id that must NEVER surface in the package: the field reads as absent."""
    bundle_bytes = _fake_official_bundle_bytes()
    core = json.loads(zipfile.ZipFile(io.BytesIO(bundle_bytes["core_matrices"])).read("manifest.json"))
    del core["source_snapshot"]
    core["code_commit"] = "1234567890abcdef1234567890abcdef12345678"
    bundle_bytes["core_matrices"] = _fake_bundle_zip_bytes(manifest=core)
    package_bytes = build_reproducibility_package(bundle_bytes, official=True)
    zf = zipfile.ZipFile(io.BytesIO(package_bytes))
    manifest = json.loads(zf.read("MANIFEST.json"))
    assert manifest["source_snapshot"] is None
    assert "code_commit" not in manifest
    assert "1234567890abcdef1234567890abcdef12345678" not in zf.read("MANIFEST.json").decode()
    assert "1234567890abcdef1234567890abcdef12345678" not in zf.read("REPRODUCE.md").decode()


def test_build_reproducibility_package_raises_on_missing_bundle_type():
    bundle_bytes = _fake_official_bundle_bytes()
    del bundle_bytes["llm_case_study"]
    with pytest.raises(ValueError, match="llm_case_study"):
        build_reproducibility_package(bundle_bytes, official=True)


def test_build_reproducibility_package_demo_track_labels_everything_demo():
    bundle_bytes = _fake_demo_bundle_bytes()
    package_bytes = build_reproducibility_package(bundle_bytes, official=False)
    zf = zipfile.ZipFile(io.BytesIO(package_bytes))
    names = set(zf.namelist())
    assert "DEMO_ONLY_01_core_matrices_seed2099.zip" in names
    assert "DEMO_ONLY_04_llm_case_study_seed2099.zip" in names
    manifest = json.loads(zf.read("MANIFEST.json"))
    assert manifest["artifact_class"] == "demo"
    assert manifest["official_result"] is False
    assert manifest["paper_eligible"] is False
    assert manifest["bundle_filename"] == "DEMO_ONLY_06_reproducibility_package_seed2099.zip"
    ledger = json.loads(zf.read("CLAIM_LEDGER.json"))
    assert ledger == [{"claim_id": "x", "status": "pass"}]
    checklist_text = zf.read("AAAI_CHECKLIST.md").decode()
    assert "DEMO" in checklist_text
    assert "NOT paper eligible" in checklist_text


# --- Disk-reading CLI wrapper (scripts/build_reproducibility_package.py) --

def test_build_from_bundles_dir_matches_shared_function(bundles_dir):
    package_bytes = build_from_bundles_dir(bundles_dir)
    zf = zipfile.ZipFile(io.BytesIO(package_bytes))
    for bundle_name in (
        "01_core_matrices_seed2099.zip", "02_main_results_seed2099.zip",
        "03_robustness_seed2099.zip", "04_llm_case_study_seed2099.zip",
    ):
        assert zf.read(bundle_name) == (bundles_dir / bundle_name).read_bytes()
    manifest = json.loads(zf.read("MANIFEST.json"))
    assert manifest["run_id"] == "seed_2099_cfg_8f11d6007bac"
    assert manifest["artifact_class"] == "official"


def test_build_from_bundles_dir_raises_on_missing_bundle(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="01_core_matrices_seed2099.zip"):
        build_from_bundles_dir(empty_dir)
