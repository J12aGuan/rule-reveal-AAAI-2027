"""Tests for the dashboard's clean-extraction reproduction API:

* GET  /api/runs/{run_id}/reproduction/status
* POST /api/runs/{run_id}/seed-package/persist        (freeze-gated)
* POST /api/runs/{run_id}/generated-input/produce      (dependency-gated)
* GET  /api/runs/{run_id}/paper-bundles/tie-validation/readiness
* the 409 scientific-input-mismatch contract on bundle 07 endpoints
* the Reproduce tab / bundle 07 card markup being served

All offline, against throwaway tmp roots (the autouse conftest fixture
already isolates RULEREVEAL_ARTIFACT_ROOT per test).
"""

from __future__ import annotations

import io
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rulereveal.server import ServerPaths, create_app
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"


@pytest.fixture(scope="module")
def toy_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("repro_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir),
            "--seed", "911",
            "--num-menus", "5",
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture()
def client(toy_run_dir, tmp_path):
    # artifact_root passed EXPLICITLY (not resolved from the environment):
    # tests that publish fixture artifacts must always agree with the store
    # the server under test uses, and neither may ever touch a real store.
    paths = ServerPaths(
        data_root=toy_run_dir.parent.parent,
        matrices_root=tmp_path / "matrices",
        results_root=tmp_path / "results",
        artifact_root=tmp_path / "store",
    )
    return TestClient(create_app(paths)), toy_run_dir.name, paths


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buffer.getvalue()


def test_reproduction_status_reports_empty_store_and_workspace_run(client):
    c, run_id, _ = client
    body = c.get(f"/api/runs/{run_id}/reproduction/status").json()
    assert body["workspace_run"]["present"] is True
    assert body["workspace_run"]["run_status"] in ("generated", "sample")  # --num-menus toy runs are "sample"
    assert body["store"]["seed"]["seed_package.zip"]["present"] is False
    assert all(not v["present"] for v in body["store"]["generated_input"].values())
    assert all(not v["present"] for v in body["store"]["output"].values())
    assert body["witness_binding"]["status"] == "inputs_missing"
    assert "seed_package" in body["witness_binding"]["missing"]
    assert body["latest_completed_study"] is None
    assert body["active_jobs"] == {}


def test_seed_persist_requires_frozen_run(client):
    c, run_id, _ = client
    resp = c.post(f"/api/runs/{run_id}/seed-package/persist")
    assert resp.status_code == 409
    assert "not frozen" in resp.json()["detail"]


def test_seed_persist_unknown_run_is_404(client):
    c, _, _ = client
    resp = c.post("/api/runs/seed_1_cfg_000000000000/seed-package/persist")
    assert resp.status_code == 404


def test_produce_requires_persisted_seed(client):
    c, run_id, _ = client
    resp = c.post(f"/api/runs/{run_id}/generated-input/produce", json={"component": "core"})
    assert resp.status_code == 409
    assert "Seed package is not persisted" in resp.json()["detail"]


def test_produce_rejects_unknown_component(client):
    c, run_id, _ = client
    resp = c.post(f"/api/runs/{run_id}/generated-input/produce", json={"component": "everything"})
    assert resp.status_code == 422


def test_produce_llm_requires_preserved_collected_input(client):
    c, run_id, paths = client
    store = paths.artifact_store
    store.publish_bytes("Seed", run_id, "seed_package.zip", _zip_bytes({f"{run_id}/manifest.json": b"{}"}))
    resp = c.post(f"/api/runs/{run_id}/generated-input/produce", json={"component": "llm"})
    assert resp.status_code == 409
    assert "Collected_Input" in resp.json()["detail"]


def test_tie_validation_readiness_reports_missing_inputs(client):
    c, run_id, _ = client
    body = c.get(f"/api/runs/{run_id}/paper-bundles/tie-validation/readiness").json()
    assert body["binding"]["status"] == "inputs_missing"
    assert body["stored"] is False and body["summary"] is None


def test_tie_validation_download_409_when_inputs_missing(client):
    c, run_id, _ = client
    resp = c.get(f"/api/runs/{run_id}/paper-bundles/tie-validation/download")
    assert resp.status_code == 409
    assert "not ready" in str(resp.json()["detail"])


def test_tie_validation_mismatch_is_its_own_409_class(client, monkeypatch):
    """A scientific-input mismatch must surface as error_class
    scientific_input_mismatch (an input-compatibility rejection), never as a
    generic not-ready message or a 500."""
    from rulereveal import scientific_fingerprint as sf

    c, run_id, paths = client
    store = paths.artifact_store
    store.publish_bytes("Seed", run_id, "seed_package.zip", _zip_bytes({f"{run_id}/manifest.json": b"{}"}))
    store.publish_bytes("Generated_Input", run_id, "01_core_tie_structure.zip",
                        _zip_bytes({"tie_structure.json": b"{}"}))

    def _raise(*args, **kwargs):
        raise sf.ScientificInputMismatchError(
            [{"component": "seed_scientific_fingerprint", "expected": "a" * 64, "actual": "b" * 64}]
        )

    monkeypatch.setattr(sf, "verify_binding", _raise)
    readiness = c.get(f"/api/runs/{run_id}/paper-bundles/tie-validation/readiness").json()
    assert readiness["binding"]["status"] == "scientific_input_mismatch"
    assert readiness["binding"]["mismatches"][0]["component"] == "seed_scientific_fingerprint"

    resp = c.get(f"/api/runs/{run_id}/paper-bundles/tie-validation/download")
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["error_class"] == "scientific_input_mismatch"
    assert "never" in detail["message"] and "reused" in detail["message"]


def test_dashboard_page_serves_reproduce_tab_and_bundle07_card(client):
    c, _, _ = client
    html = c.get("/").text
    for needle in (
        'id="tab-reproduce"',
        'id="tab-btn-reproduce"',
        'id="deliverable-card-tie_validation"',
        'id="repro-produce-core-btn"',
        "Core Tie-Realization Validation",
    ):
        assert needle in html, f"dashboard page lacks {needle}"


def test_reproduction_status_invalid_run_id_is_400(client):
    c, _, _ = client
    assert c.get("/api/runs/not-a-run/reproduction/status").status_code == 400
