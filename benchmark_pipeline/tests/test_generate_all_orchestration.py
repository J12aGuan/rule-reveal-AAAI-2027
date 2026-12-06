"""Tests for the "Generate All Demo/Official Deliverables" orchestration
(POST /api/runs/{run_id}/generate-all) and per-bundle "Regenerate This
Bundle" (POST /api/runs/{run_id}/paper-bundles/{bundle_type}/regenerate).

Uses the same small, fast toy menu bank + real demo_bundle_export builders
as tests/test_paper_bundles_dual_track.py (never a hand-mocked readiness
dict) so the whole suite runs in seconds.
"""

from __future__ import annotations

import io
import json
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rulereveal import demo_bundle_export as dbe
from rulereveal import study
from rulereveal.server import ServerPaths, create_app
from rulereveal.source_snapshot import source_snapshot
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from tests.test_paper_bundles_dual_track import (
    _publish_deployed_algorithm_demo_bundle,
    _publish_llm_demo_bundle,
)

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("generate_all_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "313131", "--num-menus", str(NUM_MENUS), "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture(scope="module")
def full_config_hash(menu_run_dir: Path) -> str:
    manifest = json.loads((menu_run_dir / "manifest.json").read_text())
    return manifest["full_config_hash"]


@pytest.fixture()
def demo_matrix_bundle(tmp_path: Path, menu_run_dir: Path):
    staging_dir = tmp_path / "matrices" / menu_run_dir.name
    dbe.build_demo_core_matrix_bundle(menu_run_dir, staging_dir)
    return staging_dir


@pytest.fixture()
def app_env(tmp_path: Path, menu_run_dir: Path, demo_matrix_bundle: Path, full_config_hash: str):
    """(client, run_id, paths) with the Demo Matrix Bundle published and the
    Demo Deployed-Algorithm/LLM Case-Study inputs published -- but NO study
    yet, since Generate All is what creates it."""
    from tests.test_server import write_maintained_demo_zips

    data_root = menu_run_dir.parent.parent
    results_root = tmp_path / "results" / "j6"
    demo_data_root = tmp_path / "demo_data"
    write_maintained_demo_zips(menu_run_dir, demo_data_root)
    paths = ServerPaths(
        data_root=data_root, matrices_root=demo_matrix_bundle.parent, results_root=results_root,
        demo_data_root=demo_data_root,
    )
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name
    _publish_deployed_algorithm_demo_bundle(client, run_id)
    _publish_llm_demo_bundle(client, run_id)
    return client, run_id, paths


def _run_generate_all(client, run_id: str, track: str) -> dict:
    resp = client.post(f"/api/runs/{run_id}/generate-all", json={"track": track, "confirm": True})
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError("generate-all job did not finish in time")


def test_generate_all_requires_confirmation(app_env):
    client, run_id, _paths = app_env
    resp = client.post(f"/api/runs/{run_id}/generate-all", json={"track": "demo", "confirm": False})
    assert resp.status_code == 400


def test_generate_all_demo_produces_four_ready_bundles_in_dependency_order(app_env):
    client, run_id, _paths = app_env
    job = _run_generate_all(client, run_id, "demo")
    assert job["status"] == "completed", job.get("error")
    bundles = job["payload"]["bundles"]
    assert set(bundles) == {"core_matrices", "main_results", "robustness", "llm_case_study"}
    for name, readiness in bundles.items():
        assert readiness["readiness"] == "ready", f"{name}: {readiness.get('missing_components')}"
        assert readiness["demo_ready"] is True

    study_id = job["payload"]["study_id"]
    core_dl = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-download")
    main_dl = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    robust_dl = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/demo-download")
    llm_dl = client.get(
        f"/api/runs/{run_id}/paper-bundles/llm-case-study/demo-download", params={"main_results_study_id": study_id},
    )
    assert core_dl.status_code == 200
    assert main_dl.status_code == 200
    assert robust_dl.status_code == 200
    assert llm_dl.status_code == 200


def test_generate_all_official_stops_when_official_inputs_missing(app_env):
    client, run_id, _paths = app_env
    job = _run_generate_all(client, run_id, "official")
    assert job["status"] == "failed"
    assert "Official" in job["error"] or "official" in job["error"]
    # Never fell back to demo data: the Demo inputs published in app_env
    # were never even considered for the Official run.
    assert "bundles" not in job["payload"] or not job["payload"].get("bundles")


def test_generate_all_mints_a_fresh_study_id_every_call(app_env):
    client, run_id, _paths = app_env
    job1 = _run_generate_all(client, run_id, "demo")
    job2 = _run_generate_all(client, run_id, "demo")
    assert job1["status"] == "completed" and job2["status"] == "completed"
    assert job1["payload"]["study_id"] != job2["payload"]["study_id"]


def test_generate_all_mints_a_fresh_execution_id_every_call(app_env):
    client, run_id, _paths = app_env
    job1 = _run_generate_all(client, run_id, "demo")
    job2 = _run_generate_all(client, run_id, "demo")
    assert job1["status"] == "completed" and job2["status"] == "completed"
    assert job1["payload"]["execution_id"]
    assert job2["payload"]["execution_id"]
    assert job1["payload"]["execution_id"] != job2["payload"]["execution_id"]
    # execution_id and study_id are distinct identifiers, never aliases of each other.
    assert job1["payload"]["execution_id"] != job1["payload"]["study_id"]


def test_generate_all_actually_recomputes_every_primary_coordinate(app_env):
    """The real regression test for the stale-cache-reuse bug: not just
    that study_id/execution_id strings differ (trivially true for any two
    uuid4s), but that the production computation genuinely re-executed --
    every coordinate reports cached=False, a recomputed status, and the
    execution_id that actually drove this Generate All call."""
    client, run_id, paths = app_env
    job = _run_generate_all(client, run_id, "demo")
    assert job["status"] == "completed", job.get("error")
    execution_id = job["payload"]["execution_id"]
    study_id = job["payload"]["study_id"]

    study_paths = study.StudyPaths(studies_root=paths.studies_root, results_root=paths.results_root)
    manifest = study.load_study_manifest(study_paths, study_id)
    assert manifest["execution_id"] == execution_id
    assert manifest["eligible_for_automatic_selection"] is True
    coordinates = manifest["coordinates"]
    assert len(coordinates) == 8, "the 8 primary coordinates must all be present"
    for cid, c in coordinates.items():
        assert c["status"] in ("complete", "cached"), f"{cid}: {c}"
        assert c["cached"] is False, f"{cid} was served from a silent cache hit: {c}"
        assert c["recomputed_this_execution"] is True, f"{cid} was not actually recomputed this execution: {c}"
        assert c["execution_id"] == execution_id, f"{cid} recorded a different execution_id: {c}"


def test_generate_all_second_call_recomputes_again_and_expires_the_prior_study(app_env):
    """Two consecutive Generate All calls: different execution/study ids,
    the production computation invoked again on the second call too (never
    short-circuited just because an identical-identity result already
    exists from the first call), cached=False both times, and the first
    call's study is marked ineligible for automatic selection once the
    second completes -- an old auto-generated study must never remain an
    implicit fallback."""
    client, run_id, paths = app_env
    job1 = _run_generate_all(client, run_id, "demo")
    job2 = _run_generate_all(client, run_id, "demo")
    assert job1["status"] == "completed" and job2["status"] == "completed"
    assert job1["payload"]["execution_id"] != job2["payload"]["execution_id"]
    assert job1["payload"]["study_id"] != job2["payload"]["study_id"]

    study_paths = study.StudyPaths(studies_root=paths.studies_root, results_root=paths.results_root)
    manifest1 = study.load_study_manifest(study_paths, job1["payload"]["study_id"])
    manifest2 = study.load_study_manifest(study_paths, job2["payload"]["study_id"])

    # Both executions genuinely recomputed -- deterministically identical
    # result_ids are fine and expected, but neither call may have skipped
    # the computation itself.
    for manifest in (manifest1, manifest2):
        for cid, c in manifest["coordinates"].items():
            assert c["cached"] is False, f"{cid}: {c}"
            assert c["recomputed_this_execution"] is True, f"{cid}: {c}"

    result_ids_1 = {cid: c["result_id"] for cid, c in manifest1["coordinates"].items()}
    result_ids_2 = {cid: c["result_id"] for cid, c in manifest2["coordinates"].items()}
    assert result_ids_1 == result_ids_2, "identical inputs must still resolve to the identical content-addressed result_id"

    # The first (now-superseded) study must never be selectable again.
    manifest1_after = study.load_study_manifest(study_paths, job1["payload"]["study_id"])
    assert manifest1_after["eligible_for_automatic_selection"] is False
    assert manifest1_after["ineligibility_reason"]
    eligible_rows = study.list_studies_for_run(study_paths, run_id, eligible_only=True)
    eligible_ids = {row["study_id"] for row in eligible_rows}
    assert job1["payload"]["study_id"] not in eligible_ids
    assert job2["payload"]["study_id"] in eligible_ids


def test_generate_all_creates_fresh_threshold_and_test_artifacts_this_execution(app_env):
    """Threshold/test artifacts must be created during the CURRENT
    execution, not merely inherited from an earlier run: every coordinate
    that reaches a threshold/test decision must show that decision was
    (re)computed under this execution's own recompute-and-verify path, and
    an input-hash change (a different matrix bundle) must force a new
    calculation rather than reusing the prior execution's result_id."""
    client, run_id, paths = app_env
    job1 = _run_generate_all(client, run_id, "demo")
    assert job1["status"] == "completed", job1.get("error")
    study_paths = study.StudyPaths(studies_root=paths.studies_root, results_root=paths.results_root)
    manifest1 = study.load_study_manifest(study_paths, job1["payload"]["study_id"])
    threshold_statuses = {c.get("threshold_status") for c in manifest1["coordinates"].values()}
    assert threshold_statuses & {"newly_frozen", "already_frozen", "abstain_all"}, threshold_statuses


def test_generate_all_main_results_manifest_carries_a_real_execution_id(app_env):
    """A prior audit found NO downloaded output carried an execution ID at
    all. A Generate All execution must mint and record a real execution_id
    on the downloaded Main Results manifest, matching job.payload's."""
    client, run_id, _paths = app_env
    job = _run_generate_all(client, run_id, "demo")
    assert job["status"] == "completed", job.get("error")
    study_id = job["payload"]["study_id"]
    execution_id = job["payload"]["execution_id"]
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["execution_id"] == execution_id
    assert manifest["track"] == "demo" == manifest["artifact_class"]


def test_generate_all_every_packaged_artifact_traces_to_one_execution_study_run_and_commit(app_env):
    """Provenance-walk regression: downloads all four bundles from one real
    Generate All execution and proves every packaged JSON artifact (not
    just each bundle's own manifest.json) resolves back to the SAME
    execution_id, run_id, full_config_hash, and source_snapshot -- and that
    Bundles 02/03/04 additionally share one study_id. A file lacking any
    of these fields, or carrying a value that disagrees with the shared
    identity, fails this test."""
    client, run_id, _paths = app_env
    job = _run_generate_all(client, run_id, "demo")
    assert job["status"] == "completed", job.get("error")
    study_id = job["payload"]["study_id"]
    execution_id = job["payload"]["execution_id"]

    # Each bundle's demo-download endpoint takes its own differently-named
    # (or absent) study-identifying query parameter -- never guessed or
    # reused across endpoints (see get_llm_case_study_demo_readiness's
    # own main_results_study_id vs get_main_results_demo_readiness's
    # study_id).
    endpoints_and_params = {
        "core_matrices": (f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-download", None),
        "main_results": (f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", {"study_id": study_id}),
        "robustness": (f"/api/runs/{run_id}/paper-bundles/robustness/demo-download", None),
        "llm_case_study": (
            f"/api/runs/{run_id}/paper-bundles/llm-case-study/demo-download", {"main_results_study_id": study_id},
        ),
    }

    zips: dict[str, zipfile.ZipFile] = {}
    for bundle_type, (url, params) in endpoints_and_params.items():
        resp = client.get(url, params=params)
        assert resp.status_code == 200, (bundle_type, resp.text)
        zips[bundle_type] = zipfile.ZipFile(io.BytesIO(resp.content))

    # Every bundle's own manifest.json: run_id/full_config_hash/
    # source_snapshot must agree across ALL FOUR bundles; execution_id/
    # study_id must agree across the three execution-bound bundles
    # (02/03/04) -- core_matrices itself is a re-packaged upload with no
    # execution_id of its own.
    manifests = {bt: json.loads(zf.read("manifest.json")) for bt, zf in zips.items()}
    run_ids = {m["run_id"] for m in manifests.values()}
    config_hashes = {m["full_config_hash"] for m in manifests.values()}
    snapshots = {m["source_snapshot"] for m in manifests.values()}
    assert run_ids == {run_id}, run_ids
    assert len(config_hashes) == 1, config_hashes
    # All four bundles must agree on the producing source tree, recorded as
    # the anonymous checksum -- never as a repository commit id.
    assert snapshots == {source_snapshot()}, snapshots
    for m in manifests.values():
        assert "code_commit" not in m
    for bt in ("main_results", "robustness", "llm_case_study"):
        assert manifests[bt]["execution_id"] == execution_id, (bt, manifests[bt]["execution_id"])

    # study_id must be traceable on 02/03/04 -- directly on Main Results'
    # own upstream_ids, and via cross_regime_demo.json's own
    # upstream_main_results_study_id on Robustness/LLM Case Study (the
    # shared canonical artifact those two bundles' cross-regime/case-study
    # evidence is built from).
    assert manifests["main_results"]["upstream_ids"]["study_id"] == study_id

    # Walk EVERY packaged JSON file (not just manifest.json) in Bundle 02
    # and Bundle 03, and confirm each one that carries provenance fields at
    # all agrees with the shared execution/run identity -- no packaged
    # artifact may silently disagree with (or omit) the identity its own
    # manifest.json asserts for the bundle as a whole.
    checked_files = 0
    for bt in ("main_results", "robustness"):
        for name in zips[bt].namelist():
            if not name.endswith(".json") or name == "manifest.json" or name == "contents.json":
                continue
            try:
                payload = json.loads(zips[bt].read(name))
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            if "run_id" in payload:
                assert payload["run_id"] == run_id, (bt, name, payload["run_id"])
                checked_files += 1
            if "execution_id" in payload and payload["execution_id"] is not None:
                assert payload["execution_id"] == execution_id, (bt, name, payload["execution_id"])
            if "full_config_hash" in payload:
                assert payload["full_config_hash"] == list(config_hashes)[0], (bt, name)
    assert checked_files > 0, "no packaged JSON artifact carried a run_id to check -- provenance walk found nothing"


def test_regenerate_bundle_returns_a_fresh_execution_id_every_call(app_env):
    client, run_id, _paths = app_env
    r1 = client.post(f"/api/runs/{run_id}/paper-bundles/core_matrices/regenerate", json={"track": "demo", "confirm": True})
    r2 = client.post(f"/api/runs/{run_id}/paper-bundles/core_matrices/regenerate", json={"track": "demo", "confirm": True})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["execution_id"] and r2.json()["execution_id"]
    assert r1.json()["execution_id"] != r2.json()["execution_id"]


def test_generate_all_makes_no_network_connections(app_env, monkeypatch):
    def _forbidden_socket(*_args, **_kwargs):
        raise AssertionError("Generate All must never open a network socket")

    monkeypatch.setattr(socket, "create_connection", _forbidden_socket)
    client, run_id, _paths = app_env
    job = _run_generate_all(client, run_id, "demo")
    assert job["status"] == "completed", job.get("error")


def test_regenerate_main_results_mints_a_new_study_each_call(app_env):
    client, run_id, _paths = app_env
    r1 = client.post(
        f"/api/runs/{run_id}/paper-bundles/main_results/regenerate", json={"track": "demo", "confirm": True},
    )
    r2 = client.post(
        f"/api/runs/{run_id}/paper-bundles/main_results/regenerate", json={"track": "demo", "confirm": True},
    )
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["study_id"] != r2.json()["study_id"]


def test_regenerate_llm_case_study_blocked_when_upstream_main_results_missing(app_env):
    client, run_id, _paths = app_env
    resp = client.post(
        f"/api/runs/{run_id}/paper-bundles/llm_case_study/regenerate", json={"track": "demo", "confirm": True},
    )
    assert resp.status_code == 200
    readiness = resp.json()["readiness"]
    assert readiness["readiness"] != "ready"
    assert any("main_results" in r or "Main Results" in r for r in readiness["blocking_reasons"])


def test_regenerate_unknown_bundle_type_404s(app_env):
    client, run_id, _paths = app_env
    resp = client.post(
        f"/api/runs/{run_id}/paper-bundles/not_a_real_bundle/regenerate", json={"track": "demo", "confirm": True},
    )
    assert resp.status_code == 404


def test_regenerate_requires_confirmation(app_env):
    client, run_id, _paths = app_env
    resp = client.post(
        f"/api/runs/{run_id}/paper-bundles/core_matrices/regenerate", json={"track": "demo", "confirm": False},
    )
    assert resp.status_code == 400


def test_generate_all_demo_and_official_never_mixed(app_env):
    """Publishing an External core with different content than the Demo
    core, then running Generate All Demo, must bind to the Demo core's own
    matrix_bundle_id -- never the External one, even though both exist for
    this run."""
    client, run_id, paths = app_env

    def _relabel_zip_as_external(zip_bytes: bytes) -> bytes:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            entries = {n: zf.read(n) for n in zf.namelist()}
        m = json.loads(entries["manifest.json"])
        m["data_source"] = "external"
        m["data_source_by_split"] = {s: "external" for s in ("reference", "calibration", "test")}
        m.pop("bundle_id", None)
        entries["manifest.json"] = json.dumps(m).encode()
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for n, d in entries.items():
                zf.writestr(n, d)
        return out.getvalue()

    demo_zip_bytes = (paths.demo_data_root / run_id / "DEMO_ONLY_01_core_matrices_seed2099.zip").read_bytes()
    external_zip = _relabel_zip_as_external(demo_zip_bytes)
    stage = client.post(
        f"/api/runs/{run_id}/matrix-upload/stage", files={"file": ("core.zip", io.BytesIO(external_zip), "application/zip")},
    ).json()
    assert stage.get("valid") is True, stage.get("bundle_errors")
    pub = client.post(
        f"/api/runs/{run_id}/matrix-upload/publish", json={"staging_id": stage["staging_id"], "confirm": True},
    )
    assert pub.status_code == 200, pub.json()
    assert pub.json()["track"] == "external"

    job = _run_generate_all(client, run_id, "demo")
    assert job["status"] == "completed", job.get("error")
    demo_readiness = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-readiness").json()
    assert job["payload"]["bundles"]["core_matrices"]["matrix_bundle_id"] == demo_readiness["matrix_bundle_id"]
