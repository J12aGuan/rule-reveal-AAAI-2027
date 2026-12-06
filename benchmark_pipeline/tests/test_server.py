"""Tests for src/rulereveal/server.py: the local FastAPI dashboard API.

Uses FastAPI's TestClient against an app built with create_app(), pointed
at isolated tmp_path roots (never the real repository data/matrices/results
directories) -- see ServerPaths.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import zipfile
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rulereveal.j6 import BUDGET_CURVE_MAX
from rulereveal.server import ServerPaths, create_app
from rulereveal.source_snapshot import source_snapshot
from rulereveal.visualization import PREVIEW_SPECS
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from tests.toy_matrices import write_toy_matrices

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 5
NUM_AGENTS = 4


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("server_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir),
            "--seed", "909",
            "--num-menus", str(NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


def write_maintained_demo_zips(menu_run_dir, demo_data_root):
    """Populate a tmp demo_data_root/<run_id>/ with the three maintained
    static DEMO_ONLY input ZIPs, built from the (toy) menu run via the
    offline builders -- the same artifacts scripts/build_static_demo_zips.py
    produces against the real seed-2099 banks. Lets the static-streaming
    download endpoints be exercised with fast toy data.
    """
    import json as _json

    from rulereveal.demo_bundle_export import (
        build_demo_core_matrix_bundle,
        build_demo_deployed_algorithm_bundle,
        build_demo_llm_case_study_bundle,
        zip_core_matrix_bundle,
    )
    from rulereveal.server import MAINTAINED_DEMO_INPUT_FILENAMES

    run_id = menu_run_dir.name
    full_config_hash = _json.loads((menu_run_dir / "manifest.json").read_text())["full_config_hash"]
    out_dir = Path(demo_data_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    core_staging = Path(demo_data_root) / f".build-{run_id}" / run_id
    build_demo_core_matrix_bundle(menu_run_dir, core_staging)
    (out_dir / MAINTAINED_DEMO_INPUT_FILENAMES["core"]).write_bytes(zip_core_matrix_bundle(core_staging))
    (out_dir / MAINTAINED_DEMO_INPUT_FILENAMES["deployed_algorithm"]).write_bytes(
        build_demo_deployed_algorithm_bundle(menu_run_dir, core_staging, full_config_hash, run_id)
    )
    menus = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv", keep_default_na=False)
    matched_menus = pd.read_csv(menu_run_dir / "matched_deployment" / "subset" / "menus.csv", keep_default_na=False)
    shifted_menus = pd.read_csv(menu_run_dir / "shifted_deployment" / "subset" / "menus.csv", keep_default_na=False)
    (out_dir / MAINTAINED_DEMO_INPUT_FILENAMES["llm_case_study"]).write_bytes(
        build_demo_llm_case_study_bundle(
            [menus["menu_id"].iloc[0]], full_config_hash, run_id,
            matched_deployment_menu_ids=matched_menus["menu_id"].tolist()[:2],
            shifted_deployment_menu_ids=shifted_menus["menu_id"].tolist()[:2],
        )
    )
    return out_dir


@pytest.fixture()
def server_env(tmp_path, menu_run_dir):
    """(client, run_id) -- data_root points at menu_run_dir's parent's
    parent (so data_root/runs/<run_id> resolves correctly), matrices_root
    contains a freshly written toy matrix export, results_root is empty.
    demo_data_root is populated with the three maintained static DEMO_ONLY
    input ZIPs (built from the toy banks).
    """
    data_root = menu_run_dir.parent.parent  # .../data (contains runs/)
    matrices_root = tmp_path / "matrices"
    write_toy_matrices(menu_run_dir, matrices_root / menu_run_dir.name, num_agents=NUM_AGENTS, seed=21)
    results_root = tmp_path / "results"
    demo_data_root = tmp_path / "demo_data"
    write_maintained_demo_zips(menu_run_dir, demo_data_root)

    paths = ServerPaths(
        data_root=data_root, matrices_root=matrices_root, results_root=results_root,
        demo_data_root=demo_data_root,
    )
    app = create_app(paths)
    client = TestClient(app)
    return client, menu_run_dir.name, paths


def _basic_body(run_id: str, **overrides) -> dict:
    body = {
        "run_id": run_id, "domain": "subset", "deployment_condition": "matched_deployment",
        "distance_type": "regret", "mode": "graded", "budget_max": 4, "seed": 1,
        "methods": [{"name": "rulereveal_direct"}],
    }
    body.update(overrides)
    return body


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        data = resp.json()
        if data["status"] in ("completed", "failed", "cancelled"):
            return data
        time.sleep(0.05)
    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")


# --- /api/runs ----------------------------------------------------------------


def test_version_endpoint_reports_build_identity_without_local_paths(server_env):
    """A read-only, no-run-required health/version endpoint so an operator
    can tell whether the running server process picked up a code change
    -- reports only versions/timestamps, never a local filesystem path or
    secret.
    """
    from rulereveal.j6 import ANALYSIS_IMPLEMENTATION_VERSION
    from rulereveal.generators.common import GENERATOR_VERSION
    from rulereveal import __version__ as rulereveal_version

    client, _, _ = server_env
    resp = client.get("/api/version")
    assert resp.status_code == 200
    body = resp.json()
    assert body["application_version"] == rulereveal_version
    assert body["analysis_implementation_version"] == ANALYSIS_IMPLEMENTATION_VERSION
    assert body["generator_version"] == GENERATOR_VERSION
    assert "process_started_at" in body
    assert "git_commit" not in body
    assert body["source_snapshot"] == source_snapshot()
    serialized = json.dumps(body)
    assert "/Users/" not in serialized and "/home/" not in serialized


def test_list_runs_includes_generated_run(server_env):
    client, run_id, _ = server_env
    resp = client.get("/api/runs")
    assert resp.status_code == 200
    run_ids = [r["run_id"] for r in resp.json()]
    assert run_id in run_ids


def test_get_run_returns_manifest(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["manifest"]["run_id"] == run_id
    assert body["matrices_available"] is True


def test_get_run_rejects_invalid_run_id_format(server_env):
    client, _, _ = server_env
    resp = client.get("/api/runs/not-a-valid-run-id")
    assert resp.status_code == 400


def test_get_run_rejects_path_traversal_attempt(server_env):
    client, _, _ = server_env
    resp = client.get("/api/runs/..%2F..%2Fetc%2Fpasswd")
    assert resp.status_code in (400, 404)


def test_get_run_404_for_unknown_valid_shaped_run_id(server_env):
    client, _, _ = server_env
    resp = client.get("/api/runs/seed_1_cfg_000000000000")
    assert resp.status_code == 404


def test_get_run_without_matrices_reports_unavailable(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "no_matrices_here", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}")
    assert resp.status_code == 200
    assert resp.json()["matrices_available"] is False


# --- /api/validate-configuration -------------------------------------------------


def test_validate_configuration_accepts_valid_config(server_env):
    client, run_id, _ = server_env
    resp = client.post("/api/validate-configuration", json=_basic_body(run_id))
    assert resp.status_code == 200
    assert resp.json()["valid"] is True


def test_validate_configuration_rejects_missing_matrices(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "no_matrices_here", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.post("/api/validate-configuration", json=_basic_body(menu_run_dir.name))
    assert resp.status_code == 404  # "awaiting compatible agent matrices"


def test_validate_configuration_rejects_bad_domain_enum(server_env):
    client, run_id, _ = server_env
    body = _basic_body(run_id)
    body["domain"] = "not_a_domain"
    resp = client.post("/api/validate-configuration", json=body)
    assert resp.status_code == 422  # pydantic literal validation


def test_validate_configuration_threshold_mode_requires_epsilon(server_env):
    client, run_id, _ = server_env
    resp = client.post("/api/validate-configuration", json=_basic_body(run_id, mode="threshold"))
    assert resp.status_code == 422


# --- /api/run-required-stages + jobs -----------------------------------------------


def test_run_required_stages_completes_and_result_is_fetchable(server_env):
    client, run_id, _ = server_env
    resp = client.post("/api/run-required-stages", json=_basic_body(run_id))
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "job"
    job = _wait_for_job(client, body["job_id"])
    assert job["status"] == "completed"
    assert job["result_id"] is not None

    result_resp = client.get(f"/api/results/{job['result_id']}")
    assert result_resp.status_code == 200
    assert result_resp.json()["config"]["run_id"] == run_id


def test_run_required_stages_second_identical_call_hits_cache(server_env):
    client, run_id, _ = server_env
    first = client.post("/api/run-required-stages", json=_basic_body(run_id))
    job = _wait_for_job(client, first.json()["job_id"])
    assert job["status"] == "completed"

    second = client.post("/api/run-required-stages", json=_basic_body(run_id))
    assert second.status_code == 200
    assert second.json()["status"] == "cached"
    assert second.json()["result_id"] == job["result_id"]


def test_run_required_stages_dedups_concurrent_identical_requests(server_env):
    client, run_id, _ = server_env
    body = _basic_body(run_id, methods=[{"name": "random", "num_repetitions": 20}])
    first = client.post("/api/run-required-stages", json=body)
    second = client.post("/api/run-required-stages", json=body)
    assert first.json()["status"] == "job"
    # Second request either hit the same in-flight job, or (if the first
    # already finished) got a cache hit -- both are correct dedup outcomes,
    # never a second independent job for byte-identical input.
    assert second.json()["status"] in ("job", "cached")
    if second.json()["status"] == "job":
        assert second.json()["job_id"] == first.json()["job_id"]
    _wait_for_job(client, first.json()["job_id"])


def test_run_required_stages_missing_run_returns_404(server_env):
    client, _, _ = server_env
    resp = client.post("/api/run-required-stages", json=_basic_body("seed_1_cfg_000000000000"))
    assert resp.status_code == 404


def test_get_job_404_for_unknown_job(server_env):
    client, _, _ = server_env
    resp = client.get("/api/jobs/not-a-real-job-id")
    assert resp.status_code == 404


def test_cancel_job_marks_cancelled_and_never_publishes(server_env):
    client, run_id, paths = server_env
    body = _basic_body(run_id, methods=[{"name": "rulereveal_direct"}, {"name": "unweighted_disagreement"}], seed=999)
    resp = client.post("/api/run-required-stages", json=body)
    job_id = resp.json()["job_id"]
    cancel_resp = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel_resp.status_code == 200

    job = _wait_for_job(client, job_id)
    # Either it finished before the cancel signal was observed (a real race,
    # acceptable), or it was actually cancelled -- but never "failed".
    assert job["status"] in ("completed", "cancelled")


def test_cancel_unknown_job_404(server_env):
    client, _, _ = server_env
    resp = client.post("/api/jobs/not-a-real-job-id/cancel")
    assert resp.status_code == 404


def test_cancel_already_completed_job_is_a_no_op(server_env):
    client, run_id, _ = server_env
    resp = client.post("/api/run-required-stages", json=_basic_body(run_id, seed=555))
    job = _wait_for_job(client, resp.json()["job_id"])
    assert job["status"] == "completed"
    cancel_resp = client.post(f"/api/jobs/{resp.json()['job_id']}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["cancel_requested"] is False


# --- /api/results/* ---------------------------------------------------------------


def _run_to_completion(client: TestClient, run_id: str, **overrides) -> str:
    resp = client.post("/api/run-required-stages", json=_basic_body(run_id, **overrides))
    if resp.json()["status"] == "cached":
        return resp.json()["result_id"]
    job = _wait_for_job(client, resp.json()["job_id"])
    assert job["status"] == "completed", job
    return job["result_id"]


def test_get_result_404_for_unknown_result_id(server_env):
    client, _, _ = server_env
    resp = client.get("/api/results/does/not/exist")
    assert resp.status_code == 404


def test_get_result_rejects_path_traversal(server_env):
    client, _, _ = server_env
    resp = client.get("/api/results/..%2F..%2F..%2Fetc%2Fpasswd")
    assert resp.status_code in (400, 404)


def test_get_result_budget_returns_matching_row(server_env):
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=2)
    resp = client.get(f"/api/results/{result_id}/budget/2")
    assert resp.status_code == 200
    rows = resp.json()
    assert all(r["budget"] == 2 for r in rows)


def test_get_result_budget_out_of_range_404(server_env):
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=3)
    resp = client.get(f"/api/results/{result_id}/budget/9999")
    assert resp.status_code == 404


def test_novelty_and_risk_coverage_endpoints_removed(server_env):
    """The legacy Stage-A-level /novelty and /risk-coverage endpoints (over
    the always-empty flat heldout_predictions.csv/novelty_scores.csv/
    risk_coverage.csv files) are removed entirely -- the current workflow's
    calibration/test novelty analysis lives under
    /api/results/{id}/calibration instead.
    """
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=4)
    assert client.get(f"/api/results/{result_id}/novelty").status_code == 404
    assert client.get(f"/api/results/{result_id}/risk-coverage").status_code == 404


# --- /api/results/*: budget/stopping-reason/trace/provenance (Run RuleReveal audit fix) ------


def test_run_required_stages_distinct_budgets_get_distinct_result_ids(server_env):
    client, run_id, _ = server_env
    ids = set()
    for budget in (1, 4, 8):
        result_id = _run_to_completion(client, run_id, budget_max=budget, seed=42)
        ids.add(result_id)
    assert len(ids) == 3


def test_method_summary_reports_num_selected_not_raw_budget(server_env):
    """The dashboard must derive "menus actually selected" from num_selected,
    never from the requested budget -- this asserts the API value a
    correctly-fixed dashboard would read is actually the true count, not
    the requested budget, when RuleReveal saturates after one menu.
    rulereveal_direct's own requested_budget_max is BUDGET_CURVE_MAX (it
    is one of the three methods always extended for budget-curve
    reporting -- see rulereveal.j6._BUDGET_CURVE_EXTENDED_METHODS), never
    the outer config budget_max of 8 passed here.
    """
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, budget_max=8, methods=[{"name": "rulereveal_direct"}])
    resp = client.get(f"/api/results/{result_id}")
    summary = resp.json()["method_summary"][0]
    assert summary["requested_budget_max"] == BUDGET_CURVE_MAX
    assert summary["num_selected"] == 1
    assert summary["num_selected"] != summary["requested_budget_max"]
    assert summary["stopping_reason"] == "zero_marginal_gain"


def test_get_result_includes_provenance_source_snapshot_and_matrix_data_source(server_env):
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=6)
    body = client.get(f"/api/results/{result_id}").json()
    assert body["provenance"] is not None
    assert "input_hash" in body["provenance"]
    assert "agent_prior_checksum" in body["provenance"]
    assert body["source_snapshot"] == source_snapshot()
    assert "git_commit" not in body
    assert body["matrix_data_source"] in (None, "demo_synthetic", "external")


def test_get_result_never_surfaces_a_legacy_git_commit(server_env):
    """An old result dir carrying only git_commit.txt (a publicly resolvable
    repository commit id) must read back with source_snapshot absent -- the
    legacy value must never surface through the API."""
    client, run_id, paths = server_env
    result_id = _run_to_completion(client, run_id, seed=61)
    result_dir = paths.results_root / result_id
    (result_dir / "source_snapshot.txt").unlink()
    legacy = "1234567890abcdef1234567890abcdef12345678"
    (result_dir / "git_commit.txt").write_text(legacy, encoding="utf-8")
    body = client.get(f"/api/results/{result_id}").json()
    assert body["source_snapshot"] is None
    assert legacy not in json.dumps(body)


def test_get_result_selection_trace_computed(server_env):
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, budget_max=8, methods=[{"name": "rulereveal_direct"}], seed=7)
    resp = client.get(f"/api/results/{result_id}/selection-trace")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "computed"
    assert len(body["records"]) == 1
    assert body["records"][0]["is_final_step"] is True
    assert body["records"][0]["stopping_reason"] == "zero_marginal_gain"


def test_get_result_selection_trace_not_recorded_for_unmigratable_older_result(server_env, tmp_path):
    """A result missing selection_trace.csv is normally auto-migrated on
    read (see _safe_result_dir -> ensure_current_format_result) as long as
    budget_curve.csv/config.json survive. This simulates a result that
    genuinely cannot be migrated (budget_curve.csv also gone) -- the
    endpoint must still degrade gracefully, never 500, never fabricate one.
    """
    client, run_id, paths = server_env
    result_id = _run_to_completion(client, run_id, seed=8)
    result_dir = paths.results_root / result_id
    (result_dir / "selection_trace.csv").unlink()
    (result_dir / "budget_curve.csv").unlink()
    resp = client.get(f"/api/results/{result_id}/selection-trace")
    assert resp.status_code == 200
    assert resp.json()["status"] == "not_recorded"


def test_get_result_handles_unmigratable_older_result_missing_new_summary_columns(server_env):
    """Simulates a result computed before stopping_reason/requested_budget_max/
    final_step existed, where migration is also impossible (budget_curve.csv
    gone too) -- the dashboard-facing endpoint must still return 200 (pandas
    simply omits the missing keys), never crash, never invent a reason.
    """
    client, run_id, paths = server_env
    result_id = _run_to_completion(client, run_id, seed=9)
    result_dir = paths.results_root / result_id
    summary_path = result_dir / "method_summary.csv"
    df = pd.read_csv(summary_path)
    df = df[["method", "num_selected", "runtime_seconds", "final_weighted_pair_coverage"]]
    df.to_csv(summary_path, index=False)
    (result_dir / "selection_trace.csv").unlink()
    (result_dir / "budget_curve.csv").unlink()
    resp = client.get(f"/api/results/{result_id}")
    assert resp.status_code == 200
    summary = resp.json()["method_summary"][0]
    assert "stopping_reason" not in summary


def test_download_result_file_returns_csv_with_correct_content_type(server_env):
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=10)
    resp = client.get(f"/api/results/{result_id}/download/selected_menus.csv")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
    assert "attachment" in resp.headers["content-disposition"]
    assert "selected_menus.csv" in resp.headers["content-disposition"]


def test_download_result_file_bytes_match_saved_artifact(server_env):
    client, run_id, paths = server_env
    result_id = _run_to_completion(client, run_id, seed=11)
    resp = client.get(f"/api/results/{result_id}/download/method_summary.csv")
    assert resp.status_code == 200
    on_disk = (paths.results_root / result_id / "method_summary.csv").read_bytes()
    assert resp.content == on_disk


def test_download_result_config_json_is_sanitized_of_local_paths(server_env):
    """config.json is the one exception to byte-for-byte passthrough: the
    downloaded/exported copy has menu_run_dir/matrix_run_dir (this
    machine's local absolute paths) removed, while the on-disk
    authoritative file keeps them unchanged for internal use.
    """
    client, run_id, paths = server_env
    result_id = _run_to_completion(client, run_id, seed=12)
    resp = client.get(f"/api/results/{result_id}/download/config.json")
    assert resp.status_code == 200
    downloaded = json.loads(resp.content)
    assert "menu_run_dir" not in downloaded
    assert "matrix_run_dir" not in downloaded
    on_disk = json.loads((paths.results_root / result_id / "config.json").read_text())
    assert "menu_run_dir" in on_disk
    assert "matrix_run_dir" in on_disk
    assert downloaded["run_id"] == on_disk["run_id"]


def test_download_selected_menus_csv_includes_candidate_condition(server_env):
    """The downloaded package must be independently interpretable without
    the dashboard -- selected_menus.csv alone (not just the on-screen
    table, which separately joins this in via /api/runs/.../menus/...)
    must carry the candidate_condition (standard/stress) column.
    """
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=13)
    resp = client.get(f"/api/results/{result_id}/download/selected_menus.csv")
    assert resp.status_code == 200
    df = pd.read_csv(io.BytesIO(resp.content))
    assert "candidate_condition" in df.columns
    assert not df.empty
    assert df["candidate_condition"].isin(["standard", "stress"]).all()


def test_download_result_file_rejects_unknown_filename(server_env):
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=12)
    resp = client.get(f"/api/results/{result_id}/download/not_a_real_file.csv")
    assert resp.status_code == 400


def test_download_result_file_rejects_path_traversal(server_env):
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=13)
    resp = client.get(f"/api/results/{result_id}/download/%2e%2e%2f%2e%2e%2fserver.py")
    assert resp.status_code in (400, 404)


def test_download_result_file_404_for_missing_optional_file(server_env):
    """A result missing selection_trace.csv (with budget_curve.csv also
    gone, so it cannot be auto-migrated on read) must 404, not crash, when
    its individual-file download is requested.
    """
    client, run_id, paths = server_env
    result_id = _run_to_completion(client, run_id, seed=14)
    result_dir = paths.results_root / result_id
    (result_dir / "selection_trace.csv").unlink()
    (result_dir / "budget_curve.csv").unlink()
    resp = client.get(f"/api/results/{result_id}/download/selection_trace.csv")
    assert resp.status_code == 404


def test_download_result_file_404_for_unknown_result_id(server_env):
    client, _, _ = server_env
    resp = client.get("/api/results/does/not/exist/download/config.json")
    assert resp.status_code == 404


def test_download_all_returns_zip_with_expected_members(server_env):
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, budget_max=4, seed=15)
    resp = client.get(f"/api/results/{result_id}/download-all")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    names = set(zf.namelist())
    for required in ("selected_menus.csv", "selection_trace.csv", "budget_curve.csv", "method_summary.csv",
                     "config.json", "provenance.json", "runtime.json", "memory.json", "README.txt", "contents.json"):
        assert required in names, required


def test_download_all_readme_notes_unavailable_optional_files(server_env):
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=16)
    resp = client.get(f"/api/results/{result_id}/download-all")
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    contents = json.loads(zf.read("contents.json"))
    # novelty/heldout files are always written (empty-with-headers when not
    # computed for this run), so nothing should be missing for a fresh result.
    assert contents["result_id"] == result_id
    assert set(contents["included"]) >= {"selected_menus.csv", "selection_trace.csv", "config.json"}


def test_download_all_config_matches_api_config(server_env):
    """The ZIP must contain the same authoritative config.json the API
    returns -- never a re-derived or re-serialized copy.
    """
    client, run_id, _ = server_env
    result_id = _run_to_completion(client, run_id, seed=17)
    api_config = client.get(f"/api/results/{result_id}").json()["config"]
    zf = zipfile.ZipFile(io.BytesIO(client.get(f"/api/results/{result_id}/download-all").content))
    zip_config = json.loads(zf.read("config.json"))
    assert zip_config == api_config


def test_download_all_rejects_path_traversal(server_env):
    client, _, _ = server_env
    resp = client.get("/api/results/..%2F..%2F..%2Fetc/download-all")
    assert resp.status_code == 400


def test_download_all_404_for_unknown_result_id(server_env):
    client, _, _ = server_env
    resp = client.get("/api/results/does/not/exist/download-all")
    assert resp.status_code == 404


def test_changing_primary_method_changes_stopping_reason_in_method_summary(server_env):
    """Different methods in the same result can have different stopping
    reasons -- method_summary.csv (what the dashboard's primary-method
    switch reads) must reflect that per-method, not a single shared value.
    """
    client, run_id, _ = server_env
    result_id = _run_to_completion(
        client, run_id, budget_max=3, methods=[{"name": "rulereveal_direct"}, {"name": "kcenter"}], seed=18,
    )
    summary = {row["method"]: row for row in client.get(f"/api/results/{result_id}").json()["method_summary"]}
    assert summary["rulereveal_direct"]["stopping_reason"] == "zero_marginal_gain"
    assert summary["kcenter"]["stopping_reason"] == "budget_reached"
    assert summary["rulereveal_direct"]["num_selected"] != summary["kcenter"]["num_selected"]


# --- Cache/schema-upgrade: reusing a result computed before stopping_reason existed ----------


def _downgrade_result_to_old_format(paths: ServerPaths, result_id: str, drop_curve: bool = False) -> None:
    """Rewrite an on-disk result directory to look exactly like one produced
    before method_summary.csv gained requested_budget_max/final_step/
    stopping_reason and before selection_trace.csv existed -- the same
    "old cached result" shape a real pre-upgrade run would have left behind.
    """
    result_dir = paths.results_root / result_id
    summary_path = result_dir / "method_summary.csv"
    df = pd.read_csv(summary_path)
    df[["method", "num_selected", "runtime_seconds", "final_weighted_pair_coverage"]].to_csv(summary_path, index=False)

    # Old code stored random's OWN concrete, single-selection curve in
    # budget_curve.csv (never a cross-repetition mean, unlike current code
    # -- see rulereveal.j6._mean_budget_curve_rows). Patch random's rows
    # back to concrete per-step picks (from this same result's own
    # selection_trace.csv, before it is deleted below) so this synthetic
    # "old" directory is a faithful stand-in for real old-code output.
    curve_path = result_dir / "budget_curve.csv"
    trace_path = result_dir / "selection_trace.csv"
    if curve_path.exists() and trace_path.exists():
        curve_df = pd.read_csv(curve_path)
        trace_df = pd.read_csv(trace_path)
        random_trace = trace_df[trace_df["method"] == "random"]
        if not random_trace.empty:
            menu_id_by_step = dict(zip(random_trace["step"], random_trace["menu_id"]))
            menu_index_by_step = dict(zip(random_trace["step"], random_trace["menu_index"]))
            mask = curve_df["method"] == "random"
            curve_df.loc[mask, "menu_id"] = curve_df.loc[mask, "budget"].map(menu_id_by_step)
            curve_df.loc[mask, "menu_index"] = curve_df.loc[mask, "budget"].map(menu_index_by_step)
            curve_df.to_csv(curve_path, index=False)

    (result_dir / "selection_trace.csv").unlink()
    if drop_curve:
        (result_dir / "budget_curve.csv").unlink()


def test_rerun_on_old_format_result_migrates_in_place_not_recompute(server_env):
    client, run_id, paths = server_env
    body = _basic_body(run_id, budget_max=8, methods=[{"name": "rulereveal_direct"}])
    result_id = _run_to_completion(client, run_id, **{k: v for k, v in body.items() if k != "run_id"})
    _downgrade_result_to_old_format(paths, result_id)

    # "Re-run with current configuration" against the identical config.
    resp = client.post("/api/run-required-stages", json=body)
    assert resp.status_code == 200
    assert resp.json()["status"] == "cached", "a migratable old result must not trigger a wasted full recompute"
    assert resp.json()["result_id"] == result_id, "migration upgrades in place -- the result identity does not change"

    summary = client.get(f"/api/results/{result_id}").json()["method_summary"]
    assert all(row["stopping_reason"] for row in summary), "every method must have a real stopping reason post-migration"
    assert client.get(f"/api/results/{result_id}/selection-trace").json()["status"] == "computed"


def test_rerun_on_unmigratable_old_result_triggers_real_recompute(server_env):
    client, run_id, paths = server_env
    body = _basic_body(run_id, budget_max=8, methods=[{"name": "rulereveal_direct"}])
    result_id = _run_to_completion(client, run_id, **{k: v for k, v in body.items() if k != "run_id"})
    _downgrade_result_to_old_format(paths, result_id, drop_curve=True)

    resp = client.post("/api/run-required-stages", json=body)
    assert resp.status_code == 200
    assert resp.json()["status"] == "job", "must never claim 'cached' for a result that could not be safely migrated"
    job = _wait_for_job(client, resp.json()["job_id"])
    assert job["status"] == "completed"
    assert job["result_id"] == result_id  # same deterministic identity, freshly recomputed

    summary = client.get(f"/api/results/{result_id}").json()["method_summary"]
    assert all(row["stopping_reason"] for row in summary)
    assert client.get(f"/api/results/{result_id}/selection-trace").json()["status"] == "computed"


def test_loading_old_format_result_directly_also_migrates(server_env):
    """Not just the rerun button -- simply fetching an old-format result by
    ID (e.g. a bookmarked link) must also see it upgraded, since
    _safe_result_dir attempts the same migration on every read.
    """
    client, run_id, paths = server_env
    result_id = _run_to_completion(client, run_id, budget_max=8, methods=[{"name": "rulereveal_direct"}])
    _downgrade_result_to_old_format(paths, result_id)

    resp = client.get(f"/api/results/{result_id}")
    summary = resp.json()["method_summary"][0]
    assert summary["stopping_reason"] == "zero_marginal_gain"
    assert client.get(f"/api/results/{result_id}/selection-trace").json()["status"] == "computed"


def test_every_method_gets_its_own_correct_reason_after_migration(server_env):
    client, run_id, paths = server_env
    result_id = _run_to_completion(
        client, run_id, budget_max=3,
        methods=[{"name": "rulereveal_direct"}, {"name": "kcenter"}, {"name": "random", "num_repetitions": 2}],
    )
    _downgrade_result_to_old_format(paths, result_id)
    client.post("/api/run-required-stages", json=_basic_body(
        run_id, budget_max=3, methods=[{"name": "rulereveal_direct"}, {"name": "kcenter"}, {"name": "random", "num_repetitions": 2}],
    ))
    summary = {row["method"]: row["stopping_reason"] for row in client.get(f"/api/results/{result_id}").json()["method_summary"]}
    assert summary["rulereveal_direct"] == "zero_marginal_gain"
    assert summary["kcenter"] == "budget_reached"
    assert summary["random"] == "budget_reached"


def test_dashboard_result_id_consistent_across_metrics_and_download_after_migration(server_env):
    """The method-comparison table's final_weighted_pair_coverage (read from
    GET /api/results/{id}) must match the downloaded method_summary.csv for
    that exact same result_id, including after an in-place migration.
    """
    client, run_id, paths = server_env
    result_id = _run_to_completion(client, run_id, budget_max=8, methods=[{"name": "rulereveal_direct"}])
    _downgrade_result_to_old_format(paths, result_id)
    client.post("/api/run-required-stages", json=_basic_body(run_id, budget_max=8, methods=[{"name": "rulereveal_direct"}]))

    api_summary = client.get(f"/api/results/{result_id}").json()["method_summary"][0]
    downloaded = client.get(f"/api/results/{result_id}/download/method_summary.csv")
    csv_summary = pd.read_csv(StringIO(downloaded.text)).iloc[0]
    assert csv_summary["final_weighted_pair_coverage"] == pytest.approx(api_summary["final_weighted_pair_coverage"])
    assert csv_summary["stopping_reason"] == api_summary["stopping_reason"]
    assert csv_summary["requested_budget_max"] == api_summary["requested_budget_max"]


def test_dashboard_html_fmtnum_clamps_negative_zero():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert 'formatted.startsWith("-") && Number(formatted) === 0' in html


def test_dashboard_html_renames_unweighted_coverage_count_column():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "Cumulative agent pairs covered" in html
    assert "<th>Cumulative unweighted coverage</th>" not in html


def test_dashboard_html_method_comparison_budget_has_fallback():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "fallbackBudgetMax" in html


# --- Local-only default -----------------------------------------------------------


# --- Dashboard HTML: accessibility structure + "no authoritative JS math" --------


def test_dashboard_page_served_at_root(server_env):
    client, _, _ = server_env
    resp = client.get("/")
    assert resp.status_code == 200
    assert "RuleReveal Experiment Dashboard" in resp.text
    assert "<!DOCTYPE html>" in resp.text


def test_dashboard_html_has_accessible_tab_structure():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert 'role="tablist"' in html
    assert 'role="tab"' in html
    assert 'role="tabpanel"' in html
    assert "aria-selected" in html
    assert "aria-controls" in html
    assert "aria-labelledby" in html
    assert 'aria-live="polite"' in html


def test_dashboard_html_labels_every_form_control():
    from rulereveal.server import DASHBOARD_HTML_PATH
    import re

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    select_ids = re.findall(r'<select id="([^"]+)"', html)
    input_ids = re.findall(r'<input type="(?:number|range)" id="([^"]+)"', html)
    for control_id in select_ids + input_ids:
        assert f'for="{control_id}"' in html, f"{control_id} has no associated <label for=...>"


def test_dashboard_html_never_computes_coverage_or_regret_itself():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    # The dashboard must only fetch already-computed values and render them
    # (toFixed for display formatting is fine) -- it must never independently
    # sum weights, compute distances, or implement a selection algorithm.
    forbidden_patterns = ["function rulereveal_greedy", "function computeCoverage", "function selectMenus", "eval(", "new Function("]
    for pattern in forbidden_patterns:
        assert pattern not in html


def test_dashboard_html_escapes_user_visible_values():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "function escapeHtml" in html
    assert "escapeHtml(" in html


def test_dashboard_html_marks_stale_on_config_change():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "markStale" in html


def test_dashboard_html_has_novelty_disclaimer():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "empirical confidence signal" in html


def test_dashboard_html_never_shows_requested_budget_as_selected_count():
    """Regression guard for the audited bug: the metric card must never be
    built from row.budget (the inspected/requested budget) -- it must come
    from method_summary's num_selected instead.
    """
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert '"Selected menus", row ? row.budget' not in html
    assert "Menus actually selected" in html
    assert "summary.num_selected" in html


def test_dashboard_html_explains_stopping_reason_and_saturation():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "humanizeStoppingReason" in html
    assert "no remaining menu added new pair coverage" in html
    assert "budget is a maximum, not a requirement" in html


def test_dashboard_html_renamed_extend_button():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "Run / extend with current configuration" not in html
    assert "Re-run with current configuration" in html


def test_dashboard_html_stale_budget_message_does_not_claim_partial_reuse():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "nothing if within the cached range" not in html
    assert "always performs a full recomputation" in html


def test_dashboard_html_has_download_controls():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert 'data-download-file="selected_menus.csv"' in html
    assert 'data-download-file="selection_trace.csv"' in html
    assert 'data-download-file="budget_curve.csv"' in html
    assert "download-chart-svg-btn" in html
    assert "download-chart-png-btn" in html
    assert "data-download-all" in html
    assert "Download Complete Result Package" in html


def test_dashboard_html_has_exact_optimum_note():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "Exact-optimum comparison is not implemented in this build" in html


def test_dashboard_html_has_no_legacy_held_out_section():
    """The legacy 'Held-out novelty and abstention (legacy)' Stage-A-level
    card, its always-empty flat CSV download links, and its loadNovelty
    JS function are removed entirely (not hidden/collapsed) -- the
    current workflow uses only the reference/calibration/test analysis
    below, which has its own (non-legacy) novelty display.
    """
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "novelty-card" not in html
    assert "loadNovelty" not in html
    assert "(legacy)" not in html
    assert 'data-download-file="heldout_predictions.csv"' not in html
    assert 'data-download-file="novelty_scores.csv"' not in html
    assert 'data-download-file="risk_coverage.csv"' not in html


def test_dashboard_html_has_provenance_panel():
    from rulereveal.server import DASHBOARD_HTML_PATH

    html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert "Technical details and provenance" in html
    assert "renderProvenancePanel" in html
    assert "not a guarantee" in html


def test_serve_dashboard_defaults_to_localhost(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("serve_dashboard", REPO_ROOT / "scripts" / "serve_dashboard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    monkeypatch.setattr(sys, "argv", ["serve_dashboard.py"])
    args = module._parse_args()
    assert args.host == "127.0.0.1"
    assert args.port == 8000


# --- Menu-detail endpoints ------------------------------------------------------


def test_list_bank_menus_returns_all_menus_in_order(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/menus/subset/candidate")
    assert resp.status_code == 200
    body = resp.json()
    assert body["domain"] == "subset"
    assert body["bank"] == "candidate"
    assert body["num_menus"] == len(body["menus"])
    assert body["num_menus"] > 0
    indices = [m["bank_menu_index"] for m in body["menus"]]
    assert indices == sorted(indices)


def test_list_bank_menus_candidate_menus_have_blank_base_menu_id(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/menus/subset/candidate")
    for m in resp.json()["menus"]:
        assert m["base_menu_id"] == ""
        assert m["candidate_condition"] in ("standard", "stress")


def test_list_bank_menus_deployment_menus_have_base_menu_id(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/menus/subset/matched_deployment")
    for m in resp.json()["menus"]:
        assert m["base_menu_id"] != ""
        assert m["candidate_condition"] == ""


def test_list_bank_menus_rejects_invalid_domain(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/menus/not_a_domain/candidate")
    assert resp.status_code == 400


def test_list_bank_menus_rejects_invalid_bank(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/menus/subset/not_a_bank")
    assert resp.status_code == 400


def test_list_bank_menus_quality_counts_accepted_correctly(server_env):
    # Regression test: pandas infers an all-"True"/"False" CSV column as
    # bool dtype, so comparing it to the string "True" always silently
    # evaluates to False -- this must count real accepted rows, not zero.
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/menus/subset/candidate")
    quality = resp.json()["quality"]
    assert quality is not None
    assert quality["accepted_count"] > 0
    assert quality["accepted_count"] == resp.json()["num_menus"]


def test_list_bank_menus_rejects_unknown_run(server_env):
    client, _, _ = server_env
    resp = client.get("/api/runs/seed_1_cfg_000000000000/menus/subset/candidate")
    assert resp.status_code == 404


def test_get_menu_detail_subset_has_items_and_complementarities(server_env):
    client, run_id, _ = server_env
    listing = client.get(f"/api/runs/{run_id}/menus/subset/candidate").json()
    menu_id = listing["menus"][0]["menu_id"]
    resp = client.get(f"/api/runs/{run_id}/menus/subset/candidate/{menu_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["menu"]["menu_id"] == menu_id
    assert "items" in body and len(body["items"]) > 0
    assert "complementarities" in body
    assert "jobs" not in body
    assert body["paired"] is None  # candidate menus are never paired


def test_get_menu_detail_scheduling_has_jobs_not_items(server_env):
    client, run_id, _ = server_env
    listing = client.get(f"/api/runs/{run_id}/menus/scheduling/candidate").json()
    menu_id = listing["menus"][0]["menu_id"]
    resp = client.get(f"/api/runs/{run_id}/menus/scheduling/candidate/{menu_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert "jobs" in body and len(body["jobs"]) > 0
    assert "items" not in body


def test_get_menu_detail_includes_oracle_summary(server_env):
    client, run_id, _ = server_env
    listing = client.get(f"/api/runs/{run_id}/menus/subset/candidate").json()
    menu_id = listing["menus"][0]["menu_id"]
    body = client.get(f"/api/runs/{run_id}/menus/subset/candidate/{menu_id}").json()
    assert body["oracle"] is not None
    assert body["oracle"]["menu_id"] == menu_id
    assert "oracle_action_id" in body["oracle"]
    assert "best_feasible_utility" in body["oracle"]


def test_get_menu_detail_deployment_menu_includes_paired_sibling(server_env):
    client, run_id, _ = server_env
    listing = client.get(f"/api/runs/{run_id}/menus/subset/matched_deployment").json()
    menu_id = listing["menus"][0]["menu_id"]
    body = client.get(f"/api/runs/{run_id}/menus/subset/matched_deployment/{menu_id}").json()
    assert body["paired"] is not None
    assert body["paired"]["bank"] == "shifted_deployment"
    assert body["paired"]["menu"]["base_menu_id"] == body["menu"]["base_menu_id"]
    # The paired sibling's own "paired" field must not recurse back.
    assert body["paired"]["paired"] is None


def test_get_menu_detail_paired_differs_only_in_shifted_variable(server_env):
    client, run_id, _ = server_env
    listing = client.get(f"/api/runs/{run_id}/menus/subset/matched_deployment").json()
    menu_id = listing["menus"][0]["menu_id"]
    body = client.get(f"/api/runs/{run_id}/menus/subset/matched_deployment/{menu_id}").json()
    matched_items = {i["item_id"]: i for i in body["items"]}
    shifted_items = {i["item_id"]: i for i in body["paired"]["items"]}
    assert set(matched_items) == set(shifted_items)
    any_risk_differs = False
    for item_id, matched_item in matched_items.items():
        shifted_item = shifted_items[item_id]
        assert matched_item["reward"] == shifted_item["reward"]
        assert matched_item["cost"] == shifted_item["cost"]
        assert matched_item["category"] == shifted_item["category"]
        if matched_item["risk"] != shifted_item["risk"]:
            any_risk_differs = True
    # matched_risk_range [0.05, 0.40] and shifted_risk_range [0.20, 0.60] barely
    # overlap, so at least one item's risk differing is expected in practice.
    assert any_risk_differs


def test_get_menu_detail_unknown_menu_id_404(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/menus/subset/candidate/NOT-A-REAL-MENU")
    assert resp.status_code == 404


def test_get_menu_detail_rejects_path_traversal_menu_id(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/menus/subset/candidate/..%2F..%2Fetc%2Fpasswd")
    assert resp.status_code in (400, 404)


def test_get_menu_detail_rejects_invalid_domain_or_bank(server_env):
    client, run_id, _ = server_env
    assert client.get(f"/api/runs/{run_id}/menus/bogus/candidate/X").status_code == 400
    assert client.get(f"/api/runs/{run_id}/menus/subset/bogus/X").status_code == 400


# --- Agent data endpoint --------------------------------------------------------


def test_get_run_agents_matrices_available(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/agents")
    assert resp.status_code == 200
    body = resp.json()
    assert body["matrices_available"] is True
    assert body["num_reference_agents"] == NUM_AGENTS
    assert len(body["reference_agents"]) == NUM_AGENTS
    assert body["has_agent_registry"] is False
    assert body["num_calibration_agents"] is None
    assert body["num_test_agents"] is None


def test_get_run_agents_purposeful_empty_state_without_matrices(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "no_matrices_here", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}/agents")
    assert resp.status_code == 200  # not a generic error -- a purposeful, renderable "unavailable" state
    assert resp.json() == {"matrices_available": False, "matrix_status": "no_matrix_folder"}


def test_get_run_agents_with_registry_reports_calibration_and_test_split(server_env, tmp_path):
    from tests.toy_matrices import write_toy_agent_registry

    client, run_id, paths = server_env
    matrix_dir = paths.matrices_root / run_id
    agent_ids = [a["agent_id"] for a in client.get(f"/api/runs/{run_id}/agents").json()["reference_agents"]]
    write_toy_agent_registry(
        matrix_dir, agent_ids, calibration_agent_ids=["CAL-001", "CAL-002"], test_agent_ids=["TEST-001"],
    )

    resp = client.get(f"/api/runs/{run_id}/agents").json()
    assert resp["has_agent_registry"] is True
    assert resp["num_calibration_agents"] == 2
    assert resp["num_test_agents"] == 1
    by_split = resp["num_represented_family_by_split"]
    outside_by_split = resp["num_outside_family_by_split"]
    assert by_split["calibration"] + outside_by_split["calibration"] == 2
    assert by_split["test"] + outside_by_split["test"] == 1


def test_get_run_agents_matrix_availability_covers_all_six_banks(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/agents").json()
    assert len(resp["matrix_availability"]) == 6
    assert all(entry["actions"] and entry["regret"] for entry in resp["matrix_availability"])
    assert all(not entry["raw_regret"] for entry in resp["matrix_availability"])


def test_get_run_agents_rejects_invalid_run_id(server_env):
    client, _, _ = server_env
    resp = client.get("/api/runs/not-a-valid-run-id/agents")
    assert resp.status_code == 400


# --- Static preview routing ---------------------------------------------------


@pytest.fixture()
def server_env_with_previews(tmp_path, menu_run_dir):
    """Like server_env, but also generates real HTML previews for the run
    and points previews_root at them, so the static-preview route is
    exercised against real, catalog-driven files (never a client-supplied
    path).
    """
    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    write_toy_matrices(menu_run_dir, matrices_root / menu_run_dir.name, num_agents=NUM_AGENTS, seed=21)
    results_root = tmp_path / "results"
    previews_root = tmp_path / "previews"

    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "preview_menu_banks.py"),
            "--data-dir", str(data_root), "--output-dir", str(previews_root),
            "--run-id", menu_run_dir.name, "--menus-per-bank", "3",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    paths = ServerPaths(
        data_root=data_root, matrices_root=matrices_root, results_root=results_root, previews_root=previews_root,
    )
    client = TestClient(create_app(paths))
    return client, menu_run_dir.name


def test_static_preview_served_for_known_run_and_key(server_env_with_previews):
    client, run_id = server_env_with_previews
    resp = client.get(f"/api/previews/{run_id}/candidate_subset")
    assert resp.status_code == 200
    assert "<html>" in resp.text or "<!doctype html>" in resp.text.lower()


def test_static_preview_rejects_unknown_file_key(server_env_with_previews):
    client, run_id = server_env_with_previews
    resp = client.get(f"/api/previews/{run_id}/not_a_real_key")
    assert resp.status_code == 400


def test_static_preview_rejects_invalid_run_id(server_env_with_previews):
    client, _ = server_env_with_previews
    resp = client.get("/api/previews/not-a-valid-run-id/candidate_subset")
    assert resp.status_code == 400


def test_static_preview_404_for_uncataloged_run(server_env_with_previews):
    client, _ = server_env_with_previews
    resp = client.get("/api/previews/seed_1_cfg_000000000000/candidate_subset")
    assert resp.status_code == 404


def test_static_preview_disabled_when_previews_root_is_none(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/previews/{run_id}/candidate_subset")
    assert resp.status_code == 404  # route not registered at all


def test_static_preview_rejects_path_traversal_in_file_key(server_env_with_previews):
    client, run_id = server_env_with_previews
    resp = client.get(f"/api/previews/{run_id}/..%2F..%2F..%2Fetc%2Fpasswd")
    assert resp.status_code in (400, 404)


# --- Deterministic, server-generated preview PDF export ------------------------
# (Never depends on previews_root -- reads a run's bank CSVs directly, so it
# works with the plain `server_env` fixture, which has no static previews
# configured at all. See rulereveal.menu_preview_pdf.)


def test_preview_pdf_available_even_without_static_previews_configured(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/previews/{run_id}/candidate_subset/pdf")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content[:5] == b"%PDF-"
    assert f'filename="{run_id}-candidate_subset-preview.pdf"' in resp.headers["content-disposition"]


def test_preview_pdf_rejects_invalid_run_id(server_env):
    client, _, _ = server_env
    resp = client.get("/api/previews/not-a-valid-run-id/candidate_subset/pdf")
    assert resp.status_code == 400


def test_preview_pdf_404_for_unknown_run(server_env):
    client, _, _ = server_env
    resp = client.get("/api/previews/seed_1_cfg_000000000000/candidate_subset/pdf")
    assert resp.status_code == 404


def test_preview_pdf_rejects_unknown_file_key(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/previews/{run_id}/not_a_real_key/pdf")
    assert resp.status_code == 400


def test_preview_pdf_covers_all_six_bank_domain_combinations(server_env):
    client, run_id, _ = server_env
    for bank, domain, _filename, _title, _subtitle in PREVIEW_SPECS:
        resp = client.get(f"/api/previews/{run_id}/{bank}_{domain}/pdf")
        assert resp.status_code == 200, (bank, domain)
        assert resp.content[:5] == b"%PDF-"


# --- Redesign: HTML structure, responsiveness, empty states, badges ------------


def _dashboard_html() -> str:
    from rulereveal.server import DASHBOARD_HTML_PATH

    return DASHBOARD_HTML_PATH.read_text(encoding="utf-8")


def test_dashboard_html_well_formed_tags():
    from html.parser import HTMLParser

    void_elements = {
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
        "param", "source", "track", "wbr",
    }

    class _Checker(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack = []
            self.mismatches = []

        def handle_starttag(self, tag, attrs):
            if tag not in void_elements:
                self.stack.append(tag)

        def handle_endtag(self, tag):
            if self.stack and self.stack[-1] == tag:
                self.stack.pop()
            else:
                self.mismatches.append(tag)

    checker = _Checker()
    checker.feed(_dashboard_html())
    assert checker.mismatches == []
    assert checker.stack == []


def test_dashboard_css_braces_balanced():
    import re

    css = re.search(r"<style>(.*?)</style>", _dashboard_html(), re.DOTALL).group(1)
    assert css.count("{") == css.count("}")
    assert css.count("{") > 0


def test_dashboard_has_responsive_media_queries():
    html = _dashboard_html()
    assert "@media (max-width: 900px)" in html
    assert "@media (max-width: 600px)" in html
    assert "overflow-x" in html


def test_dashboard_has_reduced_motion_support():
    assert "prefers-reduced-motion" in _dashboard_html()


def test_dashboard_run_status_badges_cover_frozen_provisional_missing():
    html = _dashboard_html()
    assert "Frozen (final-compatible)" in html
    assert "Provisional sample" in html
    assert "Matrices missing" in html
    assert "Matrices available" in html


def test_dashboard_agent_empty_state_is_the_em_dash_count_cards():
    """The verbose "no compatible agent matrices" empty state was replaced by
    the three em-dash count cards plus the empty Demo/External slot cards
    (see test_dashboard_upload_sections.py). The header badge still says
    "Matrices missing", so the state itself is still reported."""
    html = _dashboard_html()
    assert "No compatible agent matrices are available for this frozen menu run." not in html
    assert "Menu inspection is available, but RuleReveal experiments cannot run" not in html
    assert "Matrices missing" in html
    assert "function renderAgentCountCardsHtml(" in html
    assert "No data to delete" in html


def test_dashboard_analysis_empty_state_checklist_present():
    html = _dashboard_html()
    assert "No result yet" in html
    assert "Setup checklist" in html or "checklist" in html.lower()


def test_dashboard_prior_editor_has_uniform_reset_normalize_and_validation():
    html = _dashboard_html()
    for marker in ("prior-uniform-btn", "prior-reset-btn", "prior-normalize-btn", "updatePriorSum", "prior-validation"):
        assert marker in html
    assert "never silently normalized" in html.lower() or "never silently" in html.lower()


def test_dashboard_stale_panel_explains_change_and_impact():
    html = _dashboard_html()
    assert "STALE_FIELD_IMPACT" in html
    assert "Apply and recompute" in html


def test_dashboard_has_modal_with_focus_trap_and_escape_close():
    html = _dashboard_html()
    assert "modalKeydownHandler" in html
    assert "Escape" in html
    assert "aria-modal=\"true\"" in html
    assert "focusable" in html  # focus-trap implementation marker


def test_dashboard_modal_supports_prev_next_navigation():
    html = _dashboard_html()
    assert "modal-prev-btn" in html
    assert "modal-next-btn" in html
    assert "previewNav" in html


def test_dashboard_bank_cards_have_preview_and_full_preview_actions():
    html = _dashboard_html()
    assert "data-preview-bank" in html
    assert "data-open-full-preview" in html
    assert "openBankPreview" in html


def test_dashboard_bank_cards_have_deterministic_pdf_download_action():
    # The reliable, non-browser-print PDF export -- see
    # rulereveal.menu_preview_pdf and GET /api/previews/{run_id}/{file_key}/pdf.
    html = _dashboard_html()
    assert "data-download-preview-pdf" in html
    assert "/pdf`" in html
    assert "Download PDF (server-generated)" in html


def test_dashboard_menu_detail_uses_human_readable_labels_not_raw_columns():
    html = _dashboard_html()
    assert "<th>Item</th>" in html
    assert "<th>Job</th>" in html
    assert "<th>Processing time</th>" in html
    assert "<th>Setup family</th>" in html
    assert "<th>Deadline</th>" in html
    assert "<th>Lateness penalty</th>" in html
    assert "<th>Item 1</th>" in html
    assert "<th>Item 2</th>" in html


def test_dashboard_menu_detail_shows_pairing_rows_for_deployment_menus():
    html = _dashboard_html()
    assert "Base menu ID" in html
    assert "Paired sibling menu ID" in html
    assert "Shift variable" in html
    # Function-level guard: pairing rows are gated on base_menu_id being
    # present, which candidate menus never have.
    assert "isPaired" in html


def test_dashboard_selected_menu_rows_have_preview_action():
    html = _dashboard_html()
    assert "data-preview-menu-id" in html
    assert "openMenuPreviewById" in html


def test_dashboard_static_preview_labeled_read_only():
    html = _dashboard_html()
    assert "read-only" in html.lower()


def test_dashboard_selected_menus_table_header_is_sticky():
    html = _dashboard_html()
    assert "position: sticky" in html


def test_dashboard_chart_has_legend_and_uncertainty_band_and_no_forced_difference_claim():
    html = _dashboard_html()
    # The legend is embedded directly in the chart's own SVG (so an
    # exported/downloaded chart file is self-contained) rather than
    # duplicated in a separate HTML element beside it -- see
    # renderChart's legendItemsSvg.
    assert "legendItemsSvg" in html
    assert "ci_lower" in html and "ci_upper" in html
    assert "not expected to differ" in html or "not expected to" in html


def test_dashboard_chart_legend_is_not_duplicated_outside_the_svg():
    html = _dashboard_html()
    assert "chart-legend" not in html


def test_dashboard_tooltips_present_for_key_concepts():
    html = _dashboard_html()
    for concept in ("priors", "pair weights", "risk", "deadlines"):
        assert concept.lower() in html.lower()
    assert html.count("tooltip-icon") >= 5


def test_dashboard_never_implements_authoritative_computation():
    html = _dashboard_html()
    forbidden = [
        "function rulereveal_greedy", "function computeCoverage", "function buildPairWeights",
        "function computeRegret", "eval(", "new Function(",
    ]
    for pattern in forbidden:
        assert pattern not in html
    # The chart only ever maps already-fetched numeric fields to pixel
    # coordinates (xScale/yScale) -- it must never derive
    # weighted_pair_coverage or similar from raw menu/action data itself.
    assert "weighted_pair_coverage" in html
    assert "r.weighted_pair_coverage || 0" in html or "r.weighted_pair_coverage" in html


# --- Validation presentation redesign: PDF downloads, grouping, accessibility ----


def test_dashboard_pdf_download_buttons_present_and_txt_download_removed():
    html = _dashboard_html()
    # Draft (Generate tab) download is explicitly labeled per the
    # draft-vs-selected-run separation -- never the generic
    # "Download Pre-generation Validation PDF" label, which could be
    # mistaken for the selected run's official report.
    assert "Download Draft Validation for Proposed Seed" in html
    assert "Download Pre-generation Validation PDF" not in html
    # Official, selected-run-scoped downloads (Validate & Preview tab).
    assert "Download Selected Run Pre-generation Validation PDF" in html
    assert "Download Selected Run Post-generation Validation PDF" in html
    assert 'id="download-pregeneration-pdf-btn"' in html
    assert 'id="download-selected-run-pregeneration-pdf-btn"' in html
    assert 'id="download-postgeneration-pdf-btn"' in html
    # The old client-side TXT export must be fully gone, not just relabeled.
    assert "}-validation-report.txt`" not in html
    assert "download-report-btn" not in html
    # The matrix-bundle-checklist panel and its TXT export went away with the
    # data-upload simplification (see test_dashboard_upload_sections.py); the
    # server-side checklist/validation it rendered is untouched.
    assert 'id="download-matrix-checklist-btn"' not in html
    assert "}-matrix-validation-report.txt`" not in html


def test_dashboard_pdf_buttons_hit_the_pdf_endpoints():
    html = _dashboard_html()
    assert "/api/validate-generation-config/pdf" in html
    assert "/pre-generation-validation/pdf" in html
    assert "/requirements/pdf" in html


def test_dashboard_draft_panel_never_calls_itself_the_selected_runs_report():
    html = _dashboard_html()
    assert "This is a proposed-run check. It is not the validation report for the selected existing run." in html
    assert "Draft pre-generation validation for proposed seed" in html


def test_dashboard_validate_tab_labels_the_selected_run_explicitly():
    html = _dashboard_html()
    assert 'id="validate-selected-run-id"' in html
    assert "Selected existing run:" in html


def test_dashboard_validation_report_renderers_present():
    html = _dashboard_html()
    for fn in (
        "renderValidationSummaryHtml", "renderNeedsAttentionHtml", "renderChecksTableHtml",
        "renderGroupedSectionsHtml", "renderSixBankOverviewHtml", "renderOracleComparisonHtml",
        "renderPregenerationReportHtml", "renderRequirementsReportHtml", "statusPillHtml",
    ):
        assert f"function {fn}" in html


def test_dashboard_status_pill_has_symbol_and_text_for_every_status():
    # Status must never be communicated by color alone -- every status has
    # both a plain-language label and a distinct symbol.
    html = _dashboard_html()
    assert "STATUS_META" in html
    for status in ("pass", "warn", "fail"):
        assert f"{status}:" in html
    assert "status-symbol" in html


def test_dashboard_needs_attention_rendered_before_grouped_sections():
    html = _dashboard_html()
    for fn in ("renderPregenerationReportHtml", "renderRequirementsReportHtml"):
        start = html.index(f"function {fn}")
        end = html.index("\n}", start)
        body = html[start:end]
        assert body.index("renderNeedsAttentionHtml") < body.index("renderGroupedSectionsHtml")


def test_dashboard_sections_use_native_details_summary_and_collapse_only_when_passing():
    html = _dashboard_html()
    assert "validation-section" in html
    # Sections render as native <details>/<summary> -- keyboard-operable and
    # expose expand/collapse state to assistive tech without extra ARIA
    # wiring -- and only auto-expand when they contain a failure/warning.
    assert 's.all_pass ? "" : " open"' in html


def test_dashboard_six_bank_overview_and_oracle_comparison_markers_present():
    html = _dashboard_html()
    assert "Six-bank overview" in html
    assert "Oracle action-size balance" in html


def test_dashboard_technical_details_disclosure_present_for_every_check():
    html = _dashboard_html()
    assert "tech-details" in html
    assert "Technical details" in html


def test_dashboard_evaluation_targets_explain_read_only_and_confirmed_defaults():
    html = _dashboard_html()
    assert "never modify" in html.lower() or "never modifies" in html.lower()
    assert "confirmed default" in html.lower()


def test_dashboard_freeze_eligibility_text_present():
    html = _dashboard_html()
    assert "freeze_eligible" in html
    assert "confirmed default targets" in html


# --- Calibration / freeze-threshold / test-evaluation endpoints -----------------


def _run_and_get_result_id(client, run_id: str, **overrides) -> str:
    resp = client.post("/api/run-required-stages", json=_basic_body(run_id, **overrides))
    body = resp.json()
    if body["status"] == "job":
        job = _wait_for_job(client, body["job_id"])
        assert job["status"] == "completed", job.get("error")
        return job["result_id"]
    return body["result_id"]


def _write_calibration_and_test_data(paths, run_id: str, domain: str = "subset", deployment_condition: str = "matched_deployment"):
    from tests.toy_matrices import (
        write_toy_agent_registry,
        write_toy_evaluation_actions,
        write_toy_evaluation_deployment_regret,
    )

    matrix_dir = paths.matrices_root / run_id
    reference_agent_ids = pd.read_csv(matrix_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()
    write_toy_agent_registry(
        matrix_dir, reference_agent_ids, calibration_agent_ids=["CAL-001", "CAL-002"], test_agent_ids=["TEST-001"],
    )
    evaluation_ids = ["CAL-001", "CAL-002", "TEST-001"]
    write_toy_evaluation_actions(matrix_dir, domain, evaluation_ids)
    write_toy_evaluation_deployment_regret(matrix_dir, domain, deployment_condition, evaluation_ids)


def test_complete_demo_generation_end_to_end_through_test_evaluation(tmp_path, menu_run_dir):
    # The full lifecycle: publish a COMPLETE demo core bundle (built by the
    # offline maintenance builder rulereveal.demo_bundle_export -- the
    # runtime "generate demo matrices" endpoint no longer exists), validate
    # it, confirm every split and every one of the six evaluation files,
    # then run the full Stage A -> calibration -> freeze -> test chain.
    from rulereveal.demo_bundle_export import build_demo_core_matrix_bundle
    from rulereveal.demo_matrices import MAX_DEMO_REFERENCE_AGENTS

    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    # 1. No demo bundle exists yet.
    assert not (matrices_root / run_id).exists()

    # 2. Publish a complete demo core bundle via the offline builder (the
    #    same synthetic roster the maintained static DEMO_ONLY ZIP carries).
    build_demo_core_matrix_bundle(menu_run_dir, matrices_root / run_id)

    # 3. Validate.
    checklist = client.get(f"/api/runs/{run_id}/matrix-checklist").json()
    assert checklist["valid"] is True
    assert checklist["data_source"] == "demo_synthetic"

    # 4. Confirm all three split counts.
    agents = client.get(f"/api/runs/{run_id}/agents").json()
    assert agents["num_reference_agents"] == MAX_DEMO_REFERENCE_AGENTS
    assert agents["num_calibration_agents"] == 13
    assert agents["num_test_agents"] == 8

    # 5. Confirm all six new evaluation files exist and validated cleanly.
    expected_eval_files = [
        "subset/candidate/evaluation_actions.csv",
        "subset/matched_deployment/evaluation_deployment_regret.csv",
        "subset/shifted_deployment/evaluation_deployment_regret.csv",
        "scheduling/candidate/evaluation_actions.csv",
        "scheduling/matched_deployment/evaluation_deployment_regret.csv",
        "scheduling/shifted_deployment/evaluation_deployment_regret.csv",
    ]
    files_by_path = {f["path"]: f for f in checklist["files"]}
    for path in expected_eval_files:
        assert (matrices_root / run_id / path).exists(), path
        assert files_by_path[path]["status"] == "provenance_verified", (path, files_by_path[path])

    # 6. Run Stage A.
    result_id = _run_and_get_result_id(client, run_id)

    # 7. Compute calibration analysis.
    calib = client.get(f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.05}).json()
    assert calib["status"] == "computed"
    assert calib["num_calibration_agents"] == 13

    # 8. Freeze threshold.
    freeze = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calib["calibration_analysis_id"], "maximum_calibration_mae": 0.05, "confirm": True},
    ).json()
    assert freeze["status"] in ("frozen", "abstain_all")

    # 9. Run test evaluation.
    test_eval = client.post(
        f"/api/results/{result_id}/calibration/{calib['calibration_analysis_id']}/threshold/{freeze['frozen_threshold_id']}/run-test-evaluation",
        json={"method": "rulereveal_direct", "confirm": True},
    ).json()
    assert test_eval["status"] == "computed"
    assert test_eval["num_test_agents"] == 8


def test_get_result_calibration_not_available_without_calibration_agents(server_env):
    client, run_id, _ = server_env
    result_id = _run_and_get_result_id(client, run_id)
    resp = client.get(f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "not_available"


def test_calibration_freeze_and_test_evaluation_end_to_end(server_env):
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)

    calib = client.get(
        f"/api/results/{result_id}/calibration",
        params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.05},
    ).json()
    assert calib["status"] == "computed"
    calibration_analysis_id = calib["calibration_analysis_id"]
    assert len(calib["predictions"]) == 2

    freeze_resp = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calibration_analysis_id, "maximum_calibration_mae": 0.05, "confirm": True},
    )
    assert freeze_resp.status_code == 200
    frozen = freeze_resp.json()
    frozen_threshold_id = frozen["frozen_threshold_id"]

    # Freezing without confirm is rejected.
    unconfirmed = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calibration_analysis_id, "maximum_calibration_mae": 0.05, "confirm": False},
    )
    assert unconfirmed.status_code == 400

    threshold_resp = client.get(f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold")
    assert threshold_resp.json()["status"] == "frozen"

    test_resp = client.post(
        f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}/run-test-evaluation",
        json={"method": "rulereveal_direct", "confirm": True},
    )
    assert test_resp.status_code == 200
    test_result = test_resp.json()
    assert test_result["status"] == "computed"
    assert test_result["num_test_agents"] == 1

    get_test = client.get(
        f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}/test-evaluation"
    )
    assert get_test.json()["status"] == "computed"

    download = client.get(
        f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}/test/"
        f"{test_result['test_evaluation_id']}/download/test_predictions.csv"
    )
    assert download.status_code == 200


def test_freeze_threshold_rejects_non_primary_tolerance(server_env):
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)
    calib = client.get(
        f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.10},
    ).json()
    resp = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={
            "method": "rulereveal_direct", "calibration_analysis_id": calib["calibration_analysis_id"],
            "maximum_calibration_mae": 0.10, "confirm": True,
        },
    )
    assert resp.status_code == 400
    assert "0.05" in resp.json()["detail"]


def test_freeze_threshold_default_tolerance_is_primary_and_freezable(server_env):
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)
    # No maximum_calibration_mae given -> the confirmed primary default (0.05).
    calib = client.get(f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct"}).json()
    resp = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calib["calibration_analysis_id"], "confirm": True},
    )
    assert resp.status_code == 200
    assert resp.json()["rule_status"] == "confirmed_primary"
    assert resp.json()["minimum_accepted_count"] == 10


def test_calibration_sensitivity_endpoint_reports_all_three_tolerances(server_env):
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)
    resp = client.get(f"/api/results/{result_id}/calibration/sensitivity", params={"method": "rulereveal_direct"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["primary_tolerance"] == 0.05
    assert [row["tolerance"] for row in body["rows"]] == [0.025, 0.05, 0.10]
    assert sum(1 for row in body["rows"] if row["is_primary"]) == 1
    for row in body["rows"]:
        assert row["minimum_accepted_count"] == 10
        assert row["status"] in ("threshold_found", "abstain_all")

    # Never inspects test-partition data: only the 2 calibration agents are
    # counted, never the 1 test agent also present in this fixture.
    assert body["rows"][0]["accepted_count"] + body["rows"][0]["abstained_count"] == 2

    download = client.get(
        f"/api/results/{result_id}/calibration/{body['calibration_analysis_id']}/download/calibration_threshold_sensitivity.csv"
    )
    assert download.status_code == 200
    assert "tolerance" in download.text

    # Regression: a second call reads calibration_threshold_sensitivity.csv
    # back from disk (the idempotent cache path) rather than recomputing --
    # an abstain_all row's blank "threshold" cell round-trips through CSV as
    # NaN, which previously crashed JSON serialization (ValueError: Out of
    # range float values are not JSON compliant: nan) on this exact path.
    resp2 = client.get(f"/api/results/{result_id}/calibration/sensitivity", params={"method": "rulereveal_direct"})
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["rows"] == body["rows"]
    for row in body2["rows"]:
        if row["status"] == "abstain_all":
            assert row["threshold"] is None


def test_freeze_test_unfreeze_test_blocked_refreeze_test_enabled(server_env):
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)

    calib = client.get(
        f"/api/results/{result_id}/calibration",
        params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.05},
    ).json()
    calibration_analysis_id = calib["calibration_analysis_id"]

    # Freeze.
    freeze_1 = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calibration_analysis_id, "maximum_calibration_mae": 0.05, "confirm": True},
    ).json()
    frozen_threshold_id = freeze_1["frozen_threshold_id"]
    assert client.get(f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold").json()["status"] == "frozen"

    # Test evaluation works while frozen.
    test_1 = client.post(
        f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}/run-test-evaluation",
        json={"method": "rulereveal_direct", "confirm": True},
    )
    assert test_1.status_code == 200
    assert test_1.json()["status"] == "computed"
    first_test_evaluation_id = test_1.json()["test_evaluation_id"]

    # Unfreeze requires confirmation.
    unconfirmed_unfreeze = client.post(
        f"/api/results/{result_id}/calibration/{calibration_analysis_id}/unfreeze-threshold", json={"confirm": False},
    )
    assert unconfirmed_unfreeze.status_code == 400

    # Unfreeze.
    unfreeze_resp = client.post(
        f"/api/results/{result_id}/calibration/{calibration_analysis_id}/unfreeze-threshold", json={"confirm": True},
    )
    assert unfreeze_resp.status_code == 200
    assert unfreeze_resp.json()["status"] == "unfrozen"
    assert unfreeze_resp.json()["previous_frozen_threshold_id"] == frozen_threshold_id

    # The immutable artifact itself is untouched -- still on disk, still readable.
    threshold_after_unfreeze = client.get(f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold").json()
    assert threshold_after_unfreeze["status"] == "not_frozen"
    assert any(t["frozen_threshold_id"] == frozen_threshold_id for t in threshold_after_unfreeze["historical"])

    # The historical test evaluation computed while it was frozen remains viewable.
    get_test_after_unfreeze = client.get(
        f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}"
        f"/test-evaluation?test_evaluation_id={first_test_evaluation_id}"
    )
    assert get_test_after_unfreeze.json()["status"] == "computed"

    # Test evaluation is now BLOCKED -- never silently reuses the unfrozen threshold.
    test_blocked = client.post(
        f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}/run-test-evaluation",
        json={"method": "rulereveal_direct", "confirm": True},
    )
    assert test_blocked.status_code == 409

    # Refreeze with the identical configuration reactivates the SAME (not a duplicate) artifact.
    freeze_2 = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calibration_analysis_id, "maximum_calibration_mae": 0.05, "confirm": True},
    ).json()
    assert freeze_2["frozen_threshold_id"] == frozen_threshold_id
    assert freeze_2["already_frozen"] is True

    # Test evaluation is enabled again.
    test_enabled = client.post(
        f"/api/results/{result_id}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}/run-test-evaluation",
        json={"method": "rulereveal_direct", "confirm": True},
    )
    assert test_enabled.status_code == 200
    assert test_enabled.json()["status"] == "computed"


def test_freeze_threshold_rejects_mismatched_calibration_analysis_id(server_env):
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)
    resp = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": "0" * 64, "maximum_calibration_mae": 0.05, "confirm": True},
    )
    assert resp.status_code == 409


def test_threshold_provenance_fields_are_populated_from_authoritative_files(server_env):
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)

    calib = client.get(
        f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.05},
    ).json()
    assert calib["reference_registry_checksum"] is not None
    assert calib["matrix_bundle_checksum"] is not None

    freeze = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calib["calibration_analysis_id"], "maximum_calibration_mae": 0.05, "confirm": True},
    ).json()
    assert freeze["reference_registry_checksum"] == calib["reference_registry_checksum"]
    assert freeze["matrix_bundle_checksum"] == calib["matrix_bundle_checksum"]
    assert freeze["selected_menu_checksum"] is not None
    assert freeze["calibration_registry_checksum"] is not None

    # Independently verify against the file the checksum actually claims to cover.
    import hashlib
    matrix_dir = paths.matrices_root / run_id
    expected = hashlib.sha256((matrix_dir / "reference_agents.csv").read_bytes()).hexdigest()
    assert calib["reference_registry_checksum"] == expected


def test_older_calibration_analysis_missing_provenance_fields_stays_readable(server_env):
    # Simulate an artifact computed before reference_registry_checksum/
    # matrix_bundle_checksum existed -- freezing against it must never
    # crash, and the missing fields must simply read back as None/older.
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)
    calib = client.get(
        f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.05},
    ).json()

    analysis_path = paths.results_root / result_id / "calibration" / calib["calibration_analysis_id"] / "calibration_analysis.json"
    payload = json.loads(analysis_path.read_text())
    payload.pop("reference_registry_checksum", None)
    payload.pop("matrix_bundle_checksum", None)
    analysis_path.write_text(json.dumps(payload))

    freeze = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calib["calibration_analysis_id"], "maximum_calibration_mae": 0.05, "confirm": True},
    )
    assert freeze.status_code == 200
    assert freeze.json()["reference_registry_checksum"] is None
    assert freeze.json()["matrix_bundle_checksum"] is None


def test_calibration_download_rejects_non_hex_identifier(server_env):
    client, run_id, _ = server_env
    result_id = _run_and_get_result_id(client, run_id)
    resp = client.get(f"/api/results/{result_id}/calibration/../../etc/download/calibration_analysis.json")
    assert resp.status_code in (400, 404)


# --- Demo lifecycle: delete safety ----------------------------------


def test_delete_demo_matrices_requires_confirm(server_env):
    client, run_id, _ = server_env
    resp = client.post(f"/api/runs/{run_id}/delete-demo-matrices", json={"confirm": False})
    assert resp.status_code == 400


def test_delete_demo_matrices_refuses_external_data(server_env):
    client, run_id, _ = server_env
    resp = client.post(f"/api/runs/{run_id}/delete-demo-matrices", json={"confirm": True})
    assert resp.status_code == 409


def test_delete_demo_matrices_deletes_a_fully_demo_bundle_to_trash(tmp_path, menu_run_dir):
    from rulereveal.demo_matrices import generate_demo_matrices

    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    generate_demo_matrices(menu_run_dir, matrices_root / menu_run_dir.name)
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))

    resp = client.post(f"/api/runs/{menu_run_dir.name}/delete-demo-matrices", json={"confirm": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["matrices_available"] is False
    assert not (matrices_root / menu_run_dir.name).exists()
    # Trashed, never permanently deleted.
    trash_root = matrices_root / "_trash"
    assert any(trash_root.iterdir())


def test_delete_demo_matrices_hybrid_never_touches_external_reference_split(tmp_path, menu_run_dir):
    from rulereveal.demo_matrices import generate_demo_matrices
    from rulereveal.matrix_upload import compose_hybrid_bundle

    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    external_dir = tmp_path / "external" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, external_dir, splits=("reference",))

    def demo_generate(missing_splits, target_dir, target_run_id):
        return generate_demo_matrices(menu_run_dir, target_dir, splits=tuple(missing_splits), run_id=target_run_id)

    compose_hybrid_bundle(menu_run_dir, matrices_root, menu_run_dir.name, external_dir, demo_generate)

    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    reference_agents_before = (matrices_root / menu_run_dir.name / "reference_agents.csv").read_bytes()

    resp = client.post(f"/api/runs/{menu_run_dir.name}/delete-demo-matrices", json={"confirm": True})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["deleted_splits"]) == {"calibration", "test"}
    assert body["matrices_available"] is True
    # Reference (external) split completely untouched.
    assert (matrices_root / menu_run_dir.name / "reference_agents.csv").read_bytes() == reference_agents_before
    registry_df = pd.read_csv(matrices_root / menu_run_dir.name / "agent_registry.csv")
    assert set(registry_df["split"].unique()) == {"reference"}


def test_partial_hybrid_delete_produces_new_bundle_id_and_preserves_old_bundle_recoverably(tmp_path, menu_run_dir):
    from rulereveal.demo_matrices import generate_demo_matrices
    from rulereveal.matrix_upload import compose_hybrid_bundle

    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    external_dir = tmp_path / "external" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, external_dir, splits=("reference",))

    def demo_generate(missing_splits, target_dir, target_run_id):
        return generate_demo_matrices(menu_run_dir, target_dir, splits=tuple(missing_splits), run_id=target_run_id)

    compose_hybrid_bundle(menu_run_dir, matrices_root, menu_run_dir.name, external_dir, demo_generate)
    old_manifest = json.loads((matrices_root / menu_run_dir.name / "manifest.json").read_text())
    old_bundle_id = old_manifest.get("bundle_id")
    assert old_bundle_id is not None

    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.post(f"/api/runs/{menu_run_dir.name}/delete-demo-matrices", json={"confirm": True})
    assert resp.status_code == 200
    trash_dir = Path(resp.json()["moved_to_trash"])

    # The active bundle now has a brand-new bundle_id -- its content
    # genuinely changed, so it is never silently treated as the same bundle.
    new_manifest = json.loads((matrices_root / menu_run_dir.name / "manifest.json").read_text())
    assert new_manifest["bundle_id"] != old_bundle_id
    assert new_manifest["data_source"] == "external"
    assert "calibration" not in new_manifest["data_source_by_split"]
    assert "test" not in new_manifest["data_source_by_split"]

    # The previous (pre-deletion) bundle is fully preserved and recoverable
    # -- never mutated in place, never permanently destroyed.
    assert trash_dir.is_dir()
    recovered_manifest = json.loads((trash_dir / "manifest.json").read_text())
    assert recovered_manifest["bundle_id"] == old_bundle_id
    recovered_registry = pd.read_csv(trash_dir / "agent_registry.csv")
    assert set(recovered_registry["split"].unique()) == {"reference", "calibration", "test"}


def test_safe_matrix_dir_for_deletion_rejects_path_escape(server_env):
    client, run_id, _ = server_env
    resp = client.post("/api/runs/..%2F..%2Fetc/delete-demo-matrices", json={"confirm": True})
    assert resp.status_code in (400, 404)


# --- Historical source-deletion badging ------------------------------------------


def test_historical_results_badged_after_full_demo_deletion(tmp_path, menu_run_dir):
    from rulereveal.demo_matrices import generate_demo_matrices

    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    generate_demo_matrices(menu_run_dir, matrices_root / run_id)
    result_id = _run_and_get_result_id(client, run_id)
    calib = client.get(
        f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.05},
    ).json()
    freeze = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calib["calibration_analysis_id"], "maximum_calibration_mae": 0.05, "confirm": True},
    ).json()
    test_eval = client.post(
        f"/api/results/{result_id}/calibration/{calib['calibration_analysis_id']}/threshold/{freeze['frozen_threshold_id']}/run-test-evaluation",
        json={"method": "rulereveal_direct", "confirm": True},
    ).json()

    # Sanity: nothing badged yet, before deletion.
    assert client.get(f"/api/results/{result_id}").json()["source_data_status"] is None

    delete_resp = client.post(f"/api/runs/{run_id}/delete-demo-matrices", json={"confirm": True})
    assert delete_resp.status_code == 200
    assert len(delete_resp.json()["historical_results_marked"]) > 0

    # Stage A result: badged, outputs still fully readable/downloadable.
    result_after = client.get(f"/api/results/{result_id}").json()
    assert result_after["source_data_status"]["source_data_status"] == "archived"
    assert result_after["method_summary"]  # outputs preserved
    download = client.get(f"/api/results/{result_id}/download/method_summary.csv")
    assert download.status_code == 200

    # Calibration analysis: badged. Note the auto-detect endpoint
    # (GET .../calibration?method=...) legitimately 422s now, since it
    # always resolves the CURRENT calibration_analysis_id against
    # currently-active data, which no longer exists -- viewing a known
    # historical analysis by its own ID uses the dedicated .../data route,
    # which reads only already-saved files and never reloads matrix data.
    auto_detect_after_deletion = client.get(
        f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.05},
    )
    assert auto_detect_after_deletion.status_code == 422
    calib_after = client.get(f"/api/results/{result_id}/calibration/{calib['calibration_analysis_id']}/data").json()
    assert calib_after["source_data_status"]["source_data_status"] == "archived"
    assert calib_after["status"] == "computed"  # still readable, not presented as reproducible from active inputs is a UI concern

    # Frozen threshold: badged.
    threshold_after = client.get(f"/api/results/{result_id}/calibration/{calib['calibration_analysis_id']}/threshold").json()
    assert threshold_after["active"]["source_data_status"]["source_data_status"] == "archived"

    # Test evaluation: badged.
    test_after = client.get(
        f"/api/results/{result_id}/calibration/{calib['calibration_analysis_id']}/threshold/{freeze['frozen_threshold_id']}/test-evaluation"
    ).json()
    assert test_after["source_data_status"]["source_data_status"] == "archived"
    assert "archived" in test_after["source_data_status"]["source_location"] or "_trash" in test_after["source_data_status"]["source_location"]


def test_partial_hybrid_deletion_badges_only_calibration_not_stage_a(tmp_path, menu_run_dir):
    from rulereveal.demo_matrices import generate_demo_matrices
    from rulereveal.matrix_upload import compose_hybrid_bundle

    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    external_dir = tmp_path / "external" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, external_dir, splits=("reference",))

    def demo_generate(missing_splits, target_dir, target_run_id):
        return generate_demo_matrices(menu_run_dir, target_dir, splits=tuple(missing_splits), run_id=target_run_id)

    compose_hybrid_bundle(menu_run_dir, matrices_root, menu_run_dir.name, external_dir, demo_generate)

    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    result_id = _run_and_get_result_id(client, run_id)
    calib = client.get(
        f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.05},
    ).json()
    assert calib["status"] == "computed"

    delete_resp = client.post(f"/api/runs/{run_id}/delete-demo-matrices", json={"confirm": True})
    assert delete_resp.status_code == 200
    assert set(delete_resp.json()["deleted_splits"]) == {"calibration", "test"}

    # Stage A (reference-sourced externally) must NEVER be badged -- its
    # source data was untouched.
    result_after = client.get(f"/api/results/{result_id}").json()
    assert result_after["source_data_status"] is None

    # The calibration analysis computed from the now-deleted demo splits IS badged.
    calib_after_path = paths.results_root / result_id / "calibration" / calib["calibration_analysis_id"] / "source_data_status.json"
    assert calib_after_path.is_file()


# --- Complete result package: explicit identity chain, never "latest" -----------


def test_download_all_without_identity_chain_includes_only_stage_a(server_env):
    client, run_id, _ = server_env
    result_id = _run_and_get_result_id(client, run_id)
    resp = client.get(f"/api/results/{result_id}/download-all")
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        contents = json.loads(zf.read("contents.json"))
        assert contents["identity_chain"] == {"result_id": result_id}
        assert not any(name.startswith("calibration/") for name in zf.namelist())


def test_download_all_with_full_identity_chain_includes_every_stage(server_env):
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)
    calib = client.get(
        f"/api/results/{result_id}/calibration", params={"method": "rulereveal_direct", "maximum_calibration_mae": 0.05},
    ).json()
    freeze = client.post(
        f"/api/results/{result_id}/calibration/freeze-threshold",
        json={"method": "rulereveal_direct", "calibration_analysis_id": calib["calibration_analysis_id"], "maximum_calibration_mae": 0.05, "confirm": True},
    ).json()
    test_eval = client.post(
        f"/api/results/{result_id}/calibration/{calib['calibration_analysis_id']}/threshold/{freeze['frozen_threshold_id']}/run-test-evaluation",
        json={"method": "rulereveal_direct", "confirm": True},
    ).json()

    resp = client.get(
        f"/api/results/{result_id}/download-all",
        params={
            "calibration_analysis_id": calib["calibration_analysis_id"],
            "frozen_threshold_id": freeze["frozen_threshold_id"],
            "test_evaluation_id": test_eval["test_evaluation_id"],
        },
    )
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        contents = json.loads(zf.read("contents.json"))
        assert contents["identity_chain"] == {
            "result_id": result_id,
            "calibration_analysis_id": calib["calibration_analysis_id"],
            "frozen_threshold_id": freeze["frozen_threshold_id"],
            "test_evaluation_id": test_eval["test_evaluation_id"],
        }
        assert "calibration/calibration_predictions.csv" in names
        assert "threshold/abstention_threshold.json" in names
        assert "test/test_predictions.csv" in names
        assert "test/test_abstention_decisions.csv" in names
        # Sensitivity is included even though the sensitivity endpoint was
        # never separately called before this download -- the package
        # handler computes/persists it inline (see _ensure_calibration_
        # sensitivity_csv), so it's never missing just by omission.
        assert "calibration/calibration_threshold_sensitivity.csv" in names
        readme = zf.read("README.txt").decode()
        assert calib["calibration_analysis_id"] in readme
        assert freeze["frozen_threshold_id"] in readme
        assert "calibration_threshold_sensitivity.csv" in readme
        assert test_eval["test_evaluation_id"] in readme


def test_download_all_rejects_mismatched_identity_chain(server_env):
    client, run_id, paths = server_env
    _write_calibration_and_test_data(paths, run_id)
    result_id = _run_and_get_result_id(client, run_id)
    resp = client.get(f"/api/results/{result_id}/download-all", params={"calibration_analysis_id": "0" * 64})
    assert resp.status_code == 404


# --- bundle 07: tie validation ----------------------------------------------


def test_tie_validation_download_409_when_inputs_missing(server_env):
    """The tie-validation bundle is official-only and audits stored inputs;
    with no stored core/tie-structure artifacts it must refuse with 409 and
    name what is missing, never build a partial bundle."""
    client, run_id, _paths = server_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/tie-validation/download")
    assert resp.status_code == 409
    assert "tie-validation inputs not ready" in resp.json()["detail"]
