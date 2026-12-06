"""Server-level tests for the study (batch experiment grid) workflow:
POST /api/studies through the full lifecycle -- create, progress, retry,
resume, cancel, freeze-all, run-all-tests, cross-configuration summary,
and the study download package -- exercised via FastAPI's TestClient
against isolated tmp_path roots (never the real repository data).

Uses toy matrices (tests/toy_matrices.py) with a calibration registry
large enough (>= the confirmed minimum accepted-calibration-agent count,
10) to exercise real (non-abstain-all) freezes in most tests, plus test-
agent data so run-all-tests has something concrete to evaluate.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rulereveal import study as study_module
from rulereveal.server import ServerPaths, create_app
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from tests.toy_matrices import (
    write_toy_agent_registry,
    write_toy_evaluation_actions,
    write_toy_evaluation_deployment_regret,
    write_toy_matrices,
)

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6
NUM_AGENTS = 4
CALIBRATION_AGENT_IDS = [f"CAL-{i:03d}" for i in range(12)]  # >= MIN_ACCEPTED_CALIBRATION_COUNT (10)
TEST_AGENT_IDS = [f"TEST-{i:03d}" for i in range(5)]


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("study_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir),
            "--seed", "7171",
            "--num-menus", str(NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


def _write_full_matrix_bundle(menu_run_dir: Path, matrix_dir: Path, *, seed: int = 21) -> None:
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=seed)
    reference_agent_ids = (
        pd.read_csv(matrix_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    )
    write_toy_agent_registry(matrix_dir, reference_agent_ids, CALIBRATION_AGENT_IDS, TEST_AGENT_IDS)
    evaluation_agents = CALIBRATION_AGENT_IDS + TEST_AGENT_IDS
    for domain in ("subset", "scheduling"):
        write_toy_evaluation_actions(matrix_dir, domain, evaluation_agents, seed=seed)
        for deployment_condition in ("matched_deployment", "shifted_deployment"):
            write_toy_evaluation_deployment_regret(matrix_dir, domain, deployment_condition, evaluation_agents, seed=seed)


@pytest.fixture()
def study_env(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    _write_full_matrix_bundle(menu_run_dir, matrices_root / menu_run_dir.name)
    results_root = tmp_path / "results"
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=results_root)
    app = create_app(paths)
    client = TestClient(app)
    return client, menu_run_dir.name, paths


def _create_study(client: TestClient, run_id: str, **overrides) -> str:
    body = {
        "run_id": run_id, "methods": [{"name": "rulereveal_direct"}],
        "include_threshold_sensitivity": False, "reuse_cached_results": True,
    }
    body.update(overrides)
    resp = client.post("/api/studies", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["study_id"]


def _wait_for_study(client: TestClient, study_id: str, timeout: float = 240.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/studies/{study_id}")
        assert resp.status_code == 200, resp.text
        manifest = resp.json()
        if manifest["status"] not in ("queued", "running"):
            return manifest
        time.sleep(0.2)
    raise TimeoutError(f"study {study_id} did not reach a terminal state within {timeout}s")


# =============================================================================
# End-to-end: 8/8, caching, exactly-once coordinates, budget=8 for primary
# =============================================================================


def test_full_primary_grid_reaches_eight_of_eight_complete(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id)  # default budget_max = 8 (the confirmed primary)
    manifest = _wait_for_study(client, study_id)
    assert manifest["status"] == "complete"
    assert manifest["budget_max"] == 8
    assert len(manifest["coordinates"]) == 8
    assert all(c["status"] in ("complete", "cached") for c in manifest["coordinates"].values())
    assert all(c["result_id"] for c in manifest["coordinates"].values())
    # every coordinate appears exactly once
    assert len(set(manifest["coordinates"].keys())) == 8


def test_every_coordinate_result_id_is_distinct(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    manifest = _wait_for_study(client, study_id)
    result_ids = {c["result_id"] for c in manifest["coordinates"].values()}
    assert len(result_ids) == 8
    coords = list(manifest["coordinates"].values())
    resp_a = client.get(f"/api/results/{coords[0]['result_id']}")
    resp_b = client.get(f"/api/results/{coords[1]['result_id']}")
    assert resp_a.json()["config"]["domain"] == coords[0]["domain"]
    assert resp_b.json()["config"]["domain"] == coords[1]["domain"]


def test_cached_and_newly_computed_coexist_across_studies(study_env):
    client, run_id, paths = study_env
    first_id = _create_study(client, run_id, budget_max=4)
    first_manifest = _wait_for_study(client, first_id)
    assert all(not c["cached"] for c in first_manifest["coordinates"].values())

    second_id = _create_study(client, run_id, budget_max=4)
    second_manifest = _wait_for_study(client, second_id)
    assert second_manifest["status"] == "complete"
    # identical grid/inputs -> every coordinate reused from the first study's results
    assert all(c["cached"] for c in second_manifest["coordinates"].values())
    first_result_ids = {c["result_id"] for c in first_manifest["coordinates"].values()}
    second_result_ids = {c["result_id"] for c in second_manifest["coordinates"].values()}
    assert first_result_ids == second_result_ids


def test_changing_the_uploaded_matrix_bundle_changes_the_downstream_result(study_env, menu_run_dir):
    """Regression: a changed uploaded input must never silently return an
    older cached study's result. Republishing the matrix bundle with
    genuinely different content (a different toy-matrix seed) for the
    SAME run_id must produce a DIFFERENT result_id per coordinate -- not
    a reuse of the first study's results, which are keyed by content
    (see rulereveal.j6.compute_expected_result_dir: matrix file checksums
    are part of the identity)."""
    client, run_id, paths = study_env
    first_id = _create_study(client, run_id, budget_max=4)
    first_manifest = _wait_for_study(client, first_id)
    assert first_manifest["status"] == "complete"
    first_result_ids = {c["result_id"] for c in first_manifest["coordinates"].values()}

    # Republish the SAME run_id's matrix bundle with different content.
    _write_full_matrix_bundle(menu_run_dir, paths.matrices_root / run_id, seed=999)

    second_id = _create_study(client, run_id, budget_max=4)
    second_manifest = _wait_for_study(client, second_id)
    assert second_manifest["status"] == "complete"
    assert all(not c["cached"] for c in second_manifest["coordinates"].values()), (
        "changed matrix content must never be reported as a cache hit against the old content"
    )
    second_result_ids = {c["result_id"] for c in second_manifest["coordinates"].values()}
    assert first_result_ids.isdisjoint(second_result_ids), (
        "changing the uploaded matrix bundle must produce entirely new, non-overlapping result identities"
    )


def test_create_study_with_threshold_sensitivity_produces_sixteen_coordinates(study_env):
    client, run_id, paths = study_env
    resp = client.post("/api/studies", json={
        "run_id": run_id, "methods": [{"name": "rulereveal_direct"}], "budget_max": 4,
        "include_threshold_sensitivity": True, "epsilon": 0.1, "reuse_cached_results": True,
    })
    assert resp.status_code == 200
    assert resp.json()["coordinate_count"] == 16


def test_create_study_requires_epsilon_when_sensitivity_enabled(study_env):
    client, run_id, paths = study_env
    resp = client.post("/api/studies", json={
        "run_id": run_id, "methods": [{"name": "rulereveal_direct"}], "include_threshold_sensitivity": True,
    })
    assert resp.status_code == 400


def test_create_study_rejects_priors_for_wrong_agent_set(study_env):
    client, run_id, paths = study_env
    resp = client.post("/api/studies", json={
        "run_id": run_id, "methods": [{"name": "rulereveal_direct"}],
        "reference_priors": {"NOT-A-REAL-AGENT": 1.0},
    })
    assert resp.status_code == 422


# =============================================================================
# Concurrency regression: two coordinates finishing "simultaneously" must
# not lose either update (single-writer coordinator design).
# =============================================================================


def test_concurrent_coordinate_completions_do_not_lose_manifest_updates(study_env, monkeypatch):
    client, run_id, paths = study_env
    barrier = threading.Barrier(2)
    original = study_module._execute_coordinate
    counter_lock = threading.Lock()
    counter = {"n": 0}

    def _synced(*args, **kwargs):
        outcome = original(*args, **kwargs)
        with counter_lock:
            counter["n"] += 1
            should_wait = counter["n"] <= 2
        if should_wait:
            barrier.wait(timeout=60)
        return outcome

    monkeypatch.setattr(study_module, "_execute_coordinate", _synced)
    study_id = _create_study(client, run_id, budget_max=4)
    manifest = _wait_for_study(client, study_id, timeout=300.0)
    assert manifest["status"] == "complete"
    assert len(manifest["coordinates"]) == 8
    assert all(c["status"] in ("complete", "cached") and c["result_id"] for c in manifest["coordinates"].values())


# =============================================================================
# Failure isolation, retry, resume, cancel
# =============================================================================


def test_one_coordinate_failure_does_not_discard_the_rest(study_env, monkeypatch):
    client, run_id, paths = study_env
    original = study_module._execute_coordinate
    victim_key = ("scheduling", "shifted_deployment", "regret")

    def _flaky(coordinate, **kwargs):
        if (coordinate["domain"], coordinate["deployment_condition"], coordinate["distance_type"]) == victim_key:
            raise RuntimeError(f"simulated coordinate failure at {paths.results_root / 'secret'}")
        return original(coordinate, **kwargs)

    monkeypatch.setattr(study_module, "_execute_coordinate", _flaky)
    study_id = _create_study(client, run_id, budget_max=4)
    manifest = _wait_for_study(client, study_id, timeout=300.0)

    assert manifest["status"] == "partially_complete"
    statuses = {cid: c["status"] for cid, c in manifest["coordinates"].items()}
    failed = [cid for cid, s in statuses.items() if s == "failed"]
    assert len(failed) == 1
    assert failed[0] == "scheduling|shifted_deployment|regret|graded"
    assert sum(1 for s in statuses.values() if s in ("complete", "cached")) == 7

    failed_error = manifest["coordinates"][failed[0]]["error"]
    assert failed_error == "internal error while computing this coordinate -- see server logs"
    assert str(paths.results_root) not in (failed_error or "")
    assert "secret" not in (failed_error or "")


def test_retry_recomputes_only_failed_coordinate_and_reaches_complete(study_env, monkeypatch):
    client, run_id, paths = study_env
    original = study_module._execute_coordinate
    victim_key = ("scheduling", "shifted_deployment", "regret")
    should_fail = {"value": True}

    def _flaky(coordinate, **kwargs):
        if should_fail["value"] and (coordinate["domain"], coordinate["deployment_condition"], coordinate["distance_type"]) == victim_key:
            raise RuntimeError("simulated coordinate failure")
        return original(coordinate, **kwargs)

    monkeypatch.setattr(study_module, "_execute_coordinate", _flaky)
    study_id = _create_study(client, run_id, budget_max=4)
    manifest = _wait_for_study(client, study_id, timeout=300.0)
    assert manifest["status"] == "partially_complete"
    completed_result_ids = {
        cid: c["result_id"] for cid, c in manifest["coordinates"].items() if c["status"] in ("complete", "cached")
    }

    should_fail["value"] = False  # let the retry succeed
    retry_resp = client.post(f"/api/studies/{study_id}/retry", json={})
    assert retry_resp.status_code == 200
    recovered = _wait_for_study(client, study_id, timeout=300.0)
    assert recovered["status"] == "complete"
    victim_id = "scheduling|shifted_deployment|regret|graded"
    assert recovered["coordinates"][victim_id]["status"] in ("complete", "cached")
    assert recovered["coordinates"][victim_id]["retries"] == 1
    assert len(recovered["coordinates"][victim_id]["retry_history"]) == 1
    assert recovered["coordinates"][victim_id]["retry_history"][0]["previous_status"] == "failed"
    # siblings that were already complete must be completely untouched
    for cid, rid in completed_result_ids.items():
        assert recovered["coordinates"][cid]["result_id"] == rid


def test_retry_never_touches_complete_or_cached_coordinates(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    manifest = _wait_for_study(client, study_id)
    assert manifest["status"] == "complete"
    before = {cid: c["result_id"] for cid, c in manifest["coordinates"].items()}
    retry_resp = client.post(f"/api/studies/{study_id}/retry", json={})
    assert retry_resp.status_code == 200
    after = retry_resp.json()["coordinates"]
    for cid, result_id in before.items():
        assert after[cid]["status"] in ("complete", "cached")
        assert after[cid]["result_id"] == result_id
        assert after[cid]["retries"] == 0


def test_resume_recovers_an_orphaned_running_coordinate(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    manifest = _wait_for_study(client, study_id)
    assert manifest["status"] == "complete"

    study_paths = study_module.StudyPaths(studies_root=paths.studies_root, results_root=paths.results_root)
    raw = study_module.load_study_manifest(study_paths, study_id)
    victim_cid = next(iter(raw["coordinates"]))
    original_result_id = raw["coordinates"][victim_cid]["result_id"]
    raw["coordinates"][victim_cid]["status"] = "running"
    raw["status"] = "running"
    raw["completed_at"] = None
    study_module.save_study_manifest(study_paths, raw)

    resp = client.post(f"/api/studies/{study_id}/resume")
    assert resp.status_code == 200
    recovered = _wait_for_study(client, study_id, timeout=300.0)
    assert recovered["coordinates"][victim_cid]["status"] in ("complete", "cached")
    assert recovered["coordinates"][victim_cid]["result_id"] == original_result_id
    assert recovered["status"] == "complete"


def test_cancel_reaches_a_clean_terminal_state_without_stuck_coordinates(study_env, monkeypatch):
    client, run_id, paths = study_env
    original = study_module._execute_coordinate
    started = threading.Event()

    def _delayed(coordinate, **kwargs):
        started.set()
        time.sleep(0.3)
        return original(coordinate, **kwargs)

    monkeypatch.setattr(study_module, "_execute_coordinate", _delayed)
    study_id = _create_study(client, run_id, budget_max=4)
    assert started.wait(timeout=10)
    cancel_resp = client.post(f"/api/studies/{study_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["cancel_requested"] is True

    manifest = _wait_for_study(client, study_id, timeout=300.0)
    assert manifest["cancel_requested"] is True
    statuses = {c["status"] for c in manifest["coordinates"].values()}
    assert statuses <= {"cancelled", "complete", "cached", "failed", "blocked"}
    assert "cancelled" in statuses
    assert manifest["status"] in ("cancelled", "partially_complete")


# =============================================================================
# Stale / missing matrix bundle
# =============================================================================


def test_missing_matrix_file_blocks_the_whole_study_with_a_clear_reason_not_a_crash(study_env):
    """rulereveal.j2_data.load_rule_reveal_data validates the matrix bundle
    holistically (every domain/bank together, out of this feature's scope
    to change -- see docs/J2_DATA_CONTRACT.md), so a file missing for ONE
    domain/bank makes every coordinate's data load fail, not just that
    domain's. What matters for spec #4 is that the STUDY never crashes or
    fails outright -- every coordinate is still individually marked
    blocked with a specific, sanitized reason (never a raw exception).
    See test_execute_coordinate_blocks_on_matrix_checksum_mismatch below
    for the genuinely domain-scoped case: a matrix file that CHANGED
    (rather than went missing) for one domain only blocks that domain,
    since loading itself still succeeds there.
    """
    client, run_id, paths = study_env
    actions_path = paths.matrices_root / run_id / "scheduling" / "candidate" / "actions.csv"
    actions_path.unlink()

    study_id = _create_study(client, run_id, budget_max=4)
    manifest = _wait_for_study(client, study_id, timeout=300.0)

    assert len(manifest["coordinates"]) == 8
    assert all(c["status"] == "blocked" for c in manifest["coordinates"].values())
    assert all(c["error"] for c in manifest["coordinates"].values())
    assert all(str(paths.results_root) not in c["error"] for c in manifest["coordinates"].values())
    assert manifest["status"] == "blocked"


def test_execute_coordinate_blocks_on_matrix_checksum_mismatch(study_env):
    client, run_id, paths = study_env
    from rulereveal import run_catalog

    record = run_catalog.discover_runs(paths.data_root / "runs")[0]
    matrix_dir = paths.matrices_root / run_id
    coordinate = {
        "domain": "subset", "deployment_condition": "matched_deployment", "distance_type": "action",
        "mode": "graded", "epsilon": None,
    }
    wrong_checksums = {
        "subset|matched_deployment": {
            "candidate_actions_csv": "0" * 64, "candidate_regret_csv": "0" * 64,
            "deployment_actions_csv": "0" * 64, "deployment_regret_csv": "0" * 64,
        },
    }
    outcome = study_module._execute_coordinate(
        coordinate, menu_run_dir=record.run_dir, matrix_run_dir=matrix_dir, results_root=paths.results_root,
        budget_max=4, methods=[{"name": "rulereveal_direct"}], reference_priors=None, seed=0,
        reuse_cached_results=True, matrix_checksums_by_domain=wrong_checksums,
        downstream_primary_method="rulereveal_direct", cancel_check=lambda: False,
    )
    assert outcome.status == "blocked"
    assert "changed since the study was created" in outcome.error
    assert str(paths.results_root) not in outcome.error


# =============================================================================
# Explorer read-only guarantee
# =============================================================================


def test_calibration_compute_if_missing_false_never_computes_for_a_never_calibrated_method(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4, methods=[{"name": "rulereveal_direct"}, {"name": "random"}])
    manifest = _wait_for_study(client, study_id, timeout=300.0)
    coord = next(c for c in manifest["coordinates"].values() if c["status"] in ("complete", "cached"))
    result_id = coord["result_id"]

    resp = client.get(f"/api/results/{result_id}/calibration?method=random&compute_if_missing=false")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "not_computed"
    result_dir = paths.results_root / result_id
    analysis_dir = result_dir / "calibration" / body["calibration_analysis_id"]
    assert not analysis_dir.exists()

    # rulereveal_direct WAS already calibrated automatically by the batch
    # workflow -- compute_if_missing=false must still return it (cache hit,
    # not a fresh computation).
    resp2 = client.get(f"/api/results/{result_id}/calibration?method=rulereveal_direct&compute_if_missing=false")
    assert resp2.status_code == 200
    assert resp2.json()["status"] == "computed"


# =============================================================================
# Cross-configuration summary
# =============================================================================


def test_study_summary_matches_json_csv_and_underlying_result_files(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)

    json_resp = client.get(f"/api/studies/{study_id}/summary")
    assert json_resp.status_code == 200
    rows = json_resp.json()["rows"]
    assert len(rows) == 8

    csv_resp = client.get(f"/api/studies/{study_id}/summary.csv")
    assert csv_resp.status_code == 200
    csv_rows = pd.read_csv(io.StringIO(csv_resp.text)).to_dict("records")
    assert len(csv_rows) == 8

    for row in rows:
        matching_csv = next(r for r in csv_rows if r["coordinate_id"] == row["coordinate_id"])
        assert matching_csv["result_id"] == row["result_id"]
        assert matching_csv["rulereveal_direct_menus_selected"] == row["rulereveal_direct_menus_selected"]

        result_dir = paths.results_root / row["result_id"]
        method_summary = pd.read_csv(result_dir / "method_summary.csv")
        primary = method_summary[method_summary["method"] == "rulereveal_direct"].iloc[0]
        assert row["rulereveal_direct_menus_selected"] == int(primary["num_selected"])
        assert row["final_normalized_weighted_coverage"] == pytest.approx(float(primary["final_normalized_weighted_coverage"]))


def test_provenance_never_marked_final_paper_eligible_for_unlabeled_toy_bundle(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)
    rows = client.get(f"/api/studies/{study_id}/summary").json()["rows"]
    assert rows
    for row in rows:
        assert row["final_paper_eligible"] is False
        assert row["matrix_data_source"] is None


def test_progress_csv_download(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=2)
    _wait_for_study(client, study_id, timeout=300.0)
    resp = client.get(f"/api/studies/{study_id}/progress.csv")
    assert resp.status_code == 200
    rows = pd.read_csv(io.StringIO(resp.text))
    assert len(rows) == 8
    assert "status" in rows.columns


def test_list_studies_endpoint_includes_created_study(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=2)
    resp = client.get("/api/studies")
    assert resp.status_code == 200
    listed = resp.json()["studies"]
    assert any(s["study_id"] == study_id for s in listed)


# =============================================================================
# Freeze-all / run-all-tests
# =============================================================================


def test_freeze_all_requires_confirmation(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)
    resp = client.post(f"/api/studies/{study_id}/freeze-all", json={"confirm": False})
    assert resp.status_code == 400


def test_run_all_tests_blocked_before_any_freeze(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)
    resp = client.post(f"/api/studies/{study_id}/run-all-tests", json={"confirm": True})
    assert resp.status_code == 200
    manifest = resp.json()
    for c in manifest["coordinates"].values():
        assert c["test_status"] == "unavailable"
        assert c["test_evaluation_id"] is None


def test_freeze_all_freezes_only_the_confirmed_primary_tolerance(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)

    freeze_resp = client.post(f"/api/studies/{study_id}/freeze-all", json={"confirm": True})
    assert freeze_resp.status_code == 200
    manifest = freeze_resp.json()

    threshold_statuses = {c["threshold_status"] for c in manifest["coordinates"].values()}
    assert threshold_statuses <= {"newly_frozen", "already_frozen", "abstain_all"}
    assert "unavailable" not in threshold_statuses
    assert "stale" not in threshold_statuses
    assert "failed" not in threshold_statuses

    for c in manifest["coordinates"].values():
        assert c["frozen_threshold_id"]
        result_dir = paths.results_root / c["result_id"]
        threshold_payload = json.loads((
            result_dir / "calibration" / c["calibration_analysis_id"] / "thresholds"
            / c["frozen_threshold_id"] / "abstention_threshold.json"
        ).read_text(encoding="utf-8"))
        assert threshold_payload["maximum_calibration_mae"] == pytest.approx(0.05)
        assert threshold_payload["rule_status"] == "confirmed_primary"
        assert threshold_payload["minimum_accepted_count"] == 10


def test_freeze_all_is_idempotent(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)
    first = client.post(f"/api/studies/{study_id}/freeze-all", json={"confirm": True}).json()
    second = client.post(f"/api/studies/{study_id}/freeze-all", json={"confirm": True}).json()
    for cid in first["coordinates"]:
        assert first["coordinates"][cid]["frozen_threshold_id"] == second["coordinates"][cid]["frozen_threshold_id"]
    already = {c["threshold_status"] for c in second["coordinates"].values()}
    assert already <= {"already_frozen", "abstain_all"}


def test_freeze_all_then_run_all_tests_happy_path(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)
    client.post(f"/api/studies/{study_id}/freeze-all", json={"confirm": True})

    resp = client.post(f"/api/studies/{study_id}/run-all-tests", json={"confirm": True})
    assert resp.status_code == 200
    manifest = resp.json()
    for c in manifest["coordinates"].values():
        assert c["test_status"] == "complete"
        assert c["test_evaluation_id"] is not None


def test_run_all_tests_requires_confirmation(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)
    client.post(f"/api/studies/{study_id}/freeze-all", json={"confirm": True})
    resp = client.post(f"/api/studies/{study_id}/run-all-tests", json={"confirm": False})
    assert resp.status_code == 400


def test_run_all_tests_blocks_a_stale_threshold(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)
    freeze_manifest = client.post(f"/api/studies/{study_id}/freeze-all", json={"confirm": True}).json()

    # Simulate staleness the same way a real change would: unfreeze one
    # coordinate's threshold on the underlying result directly, so the
    # study's own recorded frozen_threshold_id is no longer active there.
    victim_cid = next(iter(freeze_manifest["coordinates"]))
    victim = freeze_manifest["coordinates"][victim_cid]
    unfreeze_resp = client.post(
        f"/api/results/{victim['result_id']}/calibration/{victim['calibration_analysis_id']}/unfreeze-threshold",
        json={"confirm": True},
    )
    assert unfreeze_resp.status_code == 200

    test_resp = client.post(f"/api/studies/{study_id}/run-all-tests", json={"confirm": True})
    assert test_resp.status_code == 200
    manifest = test_resp.json()
    assert manifest["coordinates"][victim_cid]["test_status"] == "unavailable"
    assert manifest["coordinates"][victim_cid]["test_evaluation_id"] is None
    # every other coordinate is unaffected
    others_ok = [
        c["test_status"] == "complete" for cid, c in manifest["coordinates"].items() if cid != victim_cid
    ]
    assert all(others_ok)


# =============================================================================
# Study download package: identity chain, no ambiguous "latest"
# =============================================================================


def test_download_study_package_contents_match_manifest_recorded_ids(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)
    client.post(f"/api/studies/{study_id}/freeze-all", json={"confirm": True})
    manifest = client.get(f"/api/studies/{study_id}").json()

    resp = client.get(f"/api/studies/{study_id}/download")
    assert resp.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    names = set(zf.namelist())
    for required in ("study_manifest.json", "study_summary.csv", "README.txt", "contents.json"):
        assert required in names

    contents = json.loads(zf.read("contents.json"))
    assert contents["study_id"] == study_id

    for cid, c in manifest["coordinates"].items():
        folder = study_module.coordinate_zip_folder(cid)
        if c["status"] in ("complete", "cached"):
            expected = f"results/{folder}/config.json"
            assert expected in names
            assert expected in contents["included"]
            if c.get("frozen_threshold_id"):
                threshold_arc = f"results/{folder}/threshold/abstention_threshold.json"
                assert threshold_arc in names
                assert threshold_arc in contents["included"]

    saved_manifest = json.loads(zf.read("study_manifest.json"))
    assert saved_manifest["study_id"] == study_id


def test_download_study_package_before_freeze_excludes_threshold_artifacts(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=4)
    _wait_for_study(client, study_id, timeout=300.0)
    resp = client.get(f"/api/studies/{study_id}/download")
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    names = zf.namelist()
    assert not any("/threshold/" in n for n in names)
    assert not any("/test/" in n for n in names)


# =============================================================================
# Path / ID security validation
# =============================================================================


def test_malformed_study_id_rejected(study_env):
    client, run_id, paths = study_env
    resp = client.get("/api/studies/not-a-uuid")
    assert resp.status_code == 400


def test_path_traversal_study_id_rejected(study_env):
    client, run_id, paths = study_env
    resp = client.get("/api/studies/..%2F..%2Fetc%2Fpasswd")
    assert resp.status_code in (400, 404)


def test_unknown_study_id_returns_404(study_env):
    client, run_id, paths = study_env
    resp = client.get(f"/api/studies/{uuid.uuid4()}")
    assert resp.status_code == 404


def test_unknown_coordinate_id_rejected(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=2)
    resp = client.post(f"/api/studies/{study_id}/coordinates/not-a-real-coordinate/retry")
    assert resp.status_code == 404


def test_retry_rejects_unknown_coordinate_ids_in_bulk_body(study_env):
    client, run_id, paths = study_env
    study_id = _create_study(client, run_id, budget_max=2)
    resp = client.post(f"/api/studies/{study_id}/retry", json={"coordinate_ids": ["not-a-real-coordinate"]})
    assert resp.status_code == 400


# =============================================================================
# Single-result freeze/test-evaluation endpoints still work after the
# rulereveal.study refactor (shared core, same behavior/status codes).
# =============================================================================


def test_single_result_freeze_and_test_evaluation_endpoints_still_work(study_env):
    client, run_id, paths = study_env
    body = {
        "run_id": run_id, "domain": "subset", "deployment_condition": "matched_deployment",
        "distance_type": "action", "mode": "graded", "budget_max": 4, "seed": 0,
        "methods": [{"name": "rulereveal_direct"}],
    }
    resp = client.post("/api/run-required-stages", json=body)
    assert resp.status_code == 200
    if resp.json()["status"] == "cached":
        result_id = resp.json()["result_id"]
    else:
        job_id = resp.json()["job_id"]
        deadline = time.monotonic() + 60
        result_id = None
        while time.monotonic() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] == "completed":
                result_id = job["result_id"]
                break
            time.sleep(0.1)
        assert result_id is not None, "job did not complete in time"

    calib = client.get(f"/api/results/{result_id}/calibration?method=rulereveal_direct").json()
    assert calib["status"] == "computed"

    reject_resp = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={
            "method": "rulereveal_direct", "calibration_analysis_id": calib["calibration_analysis_id"],
            "maximum_calibration_mae": 0.10, "confirm": True,
        },
    )
    assert reject_resp.status_code == 400  # non-primary tolerance still rejected after the refactor

    freeze_resp = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calib["calibration_analysis_id"], "confirm": True},
    )
    assert freeze_resp.status_code == 200
    frozen = freeze_resp.json()
    assert "threshold_dir" not in frozen

    test_resp = client.post(
        f"/api/results/{result_id}/calibration/{calib['calibration_analysis_id']}"
        f"/threshold/{frozen['frozen_threshold_id']}/run-test-evaluation",
        json={"method": "rulereveal_direct", "confirm": True},
    )
    assert test_resp.status_code == 200
    assert test_resp.json()["status"] == "computed"
