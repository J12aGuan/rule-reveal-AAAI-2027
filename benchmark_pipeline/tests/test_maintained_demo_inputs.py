"""The three maintained static DEMO_ONLY Agent Data input ZIPs, their
provenance, and the download endpoints that stream them verbatim -- plus
the guarantee that no runtime Agent Data generator/endpoint remains.

Downloading a maintained Demo input ZIP must be a pure byte stream: it
never synthesizes, exports, stages, validates, publishes, or analyzes
anything, and creates no files. Missing files are a clear error, never
silently regenerated.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rulereveal.server import (
    MAINTAINED_DEMO_INPUT_FILENAMES,
    ServerPaths,
    create_app,
)
from tests.conftest import REPO_ROOT
from tests.test_server import menu_run_dir, server_env  # noqa: F401

CANONICAL_RUN_ID = "seed_2099_cfg_8f11d6007bac"
CANONICAL_FULL_HASH = "8f11d6007bac9374d14de170bfe78e29bce7b9c9907562691d1278b47af1d67e"
MAINTAINED_DIR = REPO_ROOT / "static" / "demo_data" / CANONICAL_RUN_ID
DATA_ROOT = REPO_ROOT / "data" / "generated"

POPULATIONS = ["core", "deployed_algorithm", "llm_case_study"]


def _real_app() -> TestClient:
    """App bound to the real repo roots so it resolves the frozen seed-2099
    run and streams the real maintained static ZIPs."""
    paths = ServerPaths(
        data_root=DATA_ROOT,
        matrices_root=REPO_ROOT / "matrices",
        results_root=REPO_ROOT / "results" / "j6",
    )
    return TestClient(create_app(paths))


# The lean reviewer package ships without the maintained demo fixtures (and
# without a pre-generated data/generated run) -- the demo track is a
# development convenience, never part of paper reproduction. Tests that read
# the real repository fixtures skip cleanly in that state; every other test
# here builds its own toy fixtures in tmp_path.
requires_repo_demo_fixtures = pytest.mark.skipif(
    not (MAINTAINED_DIR.is_dir() and (DATA_ROOT / "runs" / CANONICAL_RUN_ID).is_dir()),
    reason="repository demo fixtures / frozen run not present (lean reviewer package)",
)


# --- 1. Existence -----------------------------------------------------------

@requires_repo_demo_fixtures
def test_all_three_maintained_static_zips_exist():
    for population in POPULATIONS:
        path = MAINTAINED_DIR / MAINTAINED_DEMO_INPUT_FILENAMES[population]
        assert path.is_file(), f"maintained demo ZIP missing: {path}"
        assert path.stat().st_size > 0


def test_maintained_filenames_are_demo_only_and_seed2099():
    for population in POPULATIONS:
        name = MAINTAINED_DEMO_INPUT_FILENAMES[population]
        assert name.startswith("DEMO_ONLY_")
        assert name.endswith("_seed2099.zip")
    assert MAINTAINED_DEMO_INPUT_FILENAMES["core"] == "DEMO_ONLY_01_core_matrices_seed2099.zip"


# --- 2. Provenance ----------------------------------------------------------

@requires_repo_demo_fixtures
@pytest.mark.parametrize("population", POPULATIONS)
def test_maintained_zip_carries_demo_only_provenance(population):
    path = MAINTAINED_DIR / MAINTAINED_DEMO_INPUT_FILENAMES[population]
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["artifact_class"] == "demo_input"
    assert manifest["data_source"] == "demo_synthetic"
    assert manifest["paper_eligible"] is False
    assert manifest["not_paper_eligible"] is True
    assert manifest["official_result"] is False
    assert manifest["run_id"] == CANONICAL_RUN_ID
    assert manifest["full_config_hash"] == CANONICAL_FULL_HASH
    assert manifest["dataset_id"]
    assert manifest["schema_version"]
    assert manifest["population_type"]
    assert manifest["deterministic"] is True
    assert "DEMO_ONLY" in manifest["demo_warning"]
    # File checksums cover every non-manifest file in the bundle.
    checksums = manifest["demo_input_file_checksums"]
    assert set(checksums) == {n for n in names if n != "manifest.json"}


# --- 3-6. Download streams the maintained bytes with no side effects --------

@requires_repo_demo_fixtures
@pytest.mark.parametrize(
    "population,url_segment",
    [
        ("core", "matrix-upload"),
        ("deployed_algorithm", "deployed-algorithm-upload"),
        ("llm_case_study", "llm-case-study-upload"),
    ],
)
def test_download_bytes_exactly_equal_maintained_file(population, url_segment):
    client = _real_app()
    maintained = (MAINTAINED_DIR / MAINTAINED_DEMO_INPUT_FILENAMES[population]).read_bytes()
    resp = client.get(f"/api/runs/{CANONICAL_RUN_ID}/{url_segment}/demo-download")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert MAINTAINED_DEMO_INPUT_FILENAMES[population] in resp.headers["content-disposition"]
    assert resp.content == maintained  # byte-for-byte, no regeneration


def test_download_creates_no_files_and_does_not_publish(tmp_path, menu_run_dir):
    from tests.test_server import write_maintained_demo_zips

    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"  # deliberately never created
    demo_data_root = tmp_path / "demo_data"
    write_maintained_demo_zips(menu_run_dir, demo_data_root)
    paths = ServerPaths(
        data_root=data_root, matrices_root=matrices_root,
        results_root=tmp_path / "results", demo_data_root=demo_data_root,
    )
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    for url_segment in ("matrix-upload", "deployed-algorithm-upload", "llm-case-study-upload"):
        resp = client.get(f"/api/runs/{run_id}/{url_segment}/demo-download")
        assert resp.status_code == 200

    # Nothing was staged, validated, published, or analyzed.
    assert not matrices_root.exists()
    assert not (paths.deployed_algorithms_root / run_id).exists()
    assert not (paths.llm_case_study_root / run_id).exists()
    # The maintained files are unchanged (no in-place mutation).
    for population in POPULATIONS:
        assert (demo_data_root / run_id / MAINTAINED_DEMO_INPUT_FILENAMES[population]).is_file()


def test_downloaded_zip_still_passes_the_real_stage_validate_workflow(server_env):
    # A maintained Demo ZIP gets no validation bypass -- it goes through the
    # exact same stage/validate path as external data.
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/deployed-algorithm-upload/demo-download")
    assert resp.status_code == 200
    stage = client.post(
        f"/api/runs/{run_id}/deployed-algorithm-upload/stage",
        files={"file": ("d.zip", io.BytesIO(resp.content), "application/zip")},
    ).json()
    assert stage["valid"] is True
    assert stage["data_source"] == "demo_synthetic"
    assert stage["final_paper_eligible"] is False


# --- No runtime generator remains -------------------------------------------

def test_runtime_generate_demo_matrices_endpoint_is_gone(server_env):
    client, run_id, _ = server_env
    resp = client.post(f"/api/runs/{run_id}/generate-demo-matrices", json={"confirm": True})
    assert resp.status_code in (404, 405)


def test_runtime_regenerate_demo_matrices_endpoint_is_gone(server_env):
    client, run_id, _ = server_env
    resp = client.post(f"/api/runs/{run_id}/regenerate-demo-matrices", json={"confirm": True})
    assert resp.status_code in (404, 405)


def test_missing_maintained_zip_is_clear_error(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(
        data_root=data_root, matrices_root=tmp_path / "matrices",
        results_root=tmp_path / "results", demo_data_root=tmp_path / "empty",
    )
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}/matrix-upload/demo-download")
    assert resp.status_code == 500
    assert "missing" in resp.json()["detail"].lower()
