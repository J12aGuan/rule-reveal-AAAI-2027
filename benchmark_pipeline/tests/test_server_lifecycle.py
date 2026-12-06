"""Tests for the dashboard-revision server endpoints: generation jobs,
the editable validation profile, freeze/unfreeze, safe archive, matrix
provenance badges, and reference-prior wiring.

Reuses test_server.py's `menu_run_dir` / `server_env` fixtures and helpers
so these tests exercise the exact same small, fast fixture run.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rulereveal.server import ServerPaths, create_app
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from tests.test_server import NUM_AGENTS, _basic_body, _wait_for_job, menu_run_dir, server_env  # noqa: F401
from tests.toy_matrices import write_toy_matrices


def _wait_for_generic_job(client: TestClient, job_id: str, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        data = resp.json()
        if data["status"] in ("completed", "failed", "cancelled"):
            return data
        time.sleep(0.1)
    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")


@pytest.fixture()
def server_env_with_generation(tmp_path, menu_run_dir):
    # menu_run_dir is module-scoped (shared across every test in this
    # module) -- only ever read here, never mutated, so tests that freeze,
    # unfreeze, or archive a run use `isolated_env` below instead, each
    # getting a private on-disk copy.
    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    write_toy_matrices(menu_run_dir, matrices_root / menu_run_dir.name, num_agents=NUM_AGENTS, seed=21)
    results_root = tmp_path / "results"
    paths = ServerPaths(
        data_root=data_root, matrices_root=matrices_root, results_root=results_root,
        previews_root=None, subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
    )
    client = TestClient(create_app(paths))
    return client, menu_run_dir.name, paths


@pytest.fixture()
def isolated_env(tmp_path, menu_run_dir):
    """A private, function-scoped copy of the small fixture run, for tests
    that freeze/unfreeze/archive -- these mutate manifest.json or move the
    run directory outright, so they must never touch the module-scoped
    `menu_run_dir` other tests in this file depend on.
    """
    data_root = tmp_path / "data"
    run_dir = data_root / "runs" / menu_run_dir.name
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(menu_run_dir, run_dir)
    matrices_root = tmp_path / "matrices"
    write_toy_matrices(menu_run_dir, matrices_root / menu_run_dir.name, num_agents=NUM_AGENTS, seed=21)
    results_root = tmp_path / "results"
    paths = ServerPaths(
        data_root=data_root, matrices_root=matrices_root, results_root=results_root,
        previews_root=None, subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
    )
    client = TestClient(create_app(paths))
    return client, menu_run_dir.name, paths


# --- Pre-generation validation + generation job --------------------------------


def test_validate_generation_config_endpoint_reports_valid_for_fresh_seed(server_env_with_generation):
    client, _, _ = server_env_with_generation
    resp = client.post("/api/validate-generation-config", json={"seed": 55555})
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is True
    assert body["predicted_run_id"].startswith("seed_55555_cfg_")


def test_generation_endpoints_503_when_not_configured(server_env):
    client, _, _ = server_env
    assert client.post("/api/validate-generation-config", json={"seed": 1}).status_code == 503
    assert client.post("/api/generate-run", json={"seed": 1}).status_code == 503


def test_generate_run_endpoint_reuses_existing_identical_run_instead_of_failing(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    # The module-scoped menu_run_dir fixture was itself generated with the
    # exact same seed (909) and repo configs (see test_server.py), so this
    # seed reproduces an existing, valid run -- that must be reported and
    # reused instantly, never treated as a configuration error (see the
    # existing-run-collision fix).
    seed = int(run_id.split("_")[1])
    resp = client.post("/api/generate-run", json={"seed": seed})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "existing_run"
    assert body["run_id"] == run_id


def test_validate_generation_config_endpoint_exposes_existing_run_separately_from_validity(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    seed = int(run_id.split("_")[1])
    resp = client.post("/api/validate-generation-config", json={"seed": seed})
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is True
    assert not any("collide" in c["requirement"].lower() for c in body["checks"])
    assert body["existing_run"]["status"] in ("valid_identical", "frozen_identical")
    assert body["existing_run"]["run_id"] == run_id


def test_generate_run_endpoint_refuses_corrupted_existing_run(server_env_with_generation):
    client, run_id, paths = server_env_with_generation
    seed = int(run_id.split("_")[1])
    menus_path = paths.data_root / "runs" / run_id / "candidate" / "subset" / "menus.csv"
    original = menus_path.read_text(encoding="utf-8")
    menus_path.write_text(original + "\ntampered\n", encoding="utf-8")
    try:
        resp = client.post("/api/generate-run", json={"seed": seed})
        assert resp.status_code == 409
        assert "checksum" in str(resp.json()["detail"]).lower()
    finally:
        menus_path.write_text(original, encoding="utf-8")  # restore the shared module-scoped fixture


def test_generate_run_endpoint_after_archive_creates_a_fresh_run(isolated_env):
    client, run_id, paths = isolated_env
    seed = int(run_id.split("_")[1])
    archive_resp = client.post(f"/api/runs/{run_id}/archive", json={"confirm": True})
    assert archive_resp.status_code == 200

    resp = client.post("/api/generate-run", json={"seed": seed})
    assert resp.status_code == 200
    assert resp.json()["status"] == "job"
    job = _wait_for_generic_job(client, resp.json()["job_id"], timeout=120.0)
    assert job["status"] == "completed", job
    assert job["result_id"] == run_id
    assert (paths.data_root / "runs" / run_id).is_dir()


def test_generate_run_endpoint_starts_a_real_job_and_completes(server_env_with_generation):
    client, _, paths = server_env_with_generation
    resp = client.post("/api/generate-run", json={"seed": 424242})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "job"
    job = _wait_for_generic_job(client, body["job_id"], timeout=120.0)
    assert job["status"] == "completed", job
    assert job["result_id"] == body["predicted_run_id"]
    assert (paths.data_root / "runs" / job["result_id"]).is_dir()
    # Freshly generated, never-frozen run.
    manifest_resp = client.get(f"/api/runs/{job['result_id']}")
    assert manifest_resp.json()["manifest"]["run_status"] != "frozen"


def test_generate_run_endpoint_dedups_concurrent_identical_seed(server_env_with_generation):
    client, _, _ = server_env_with_generation
    first = client.post("/api/generate-run", json={"seed": 636363})
    second = client.post("/api/generate-run", json={"seed": 636363})
    assert first.json()["status"] == "job"
    assert second.json()["status"] in ("job", "cached")
    if second.json()["status"] == "job":
        assert second.json()["job_id"] == first.json()["job_id"]
    _wait_for_generic_job(client, first.json()["job_id"], timeout=120.0)


# --- Editable validation profile + post-generation requirements ----------------


def test_validation_profile_defaults_to_confirmed_targets(server_env_with_generation):
    client, _, _ = server_env_with_generation
    resp = client.get("/api/validation-profile")
    assert resp.status_code == 200
    body = resp.json()
    assert body["overrides"] == {}
    assert body["profile"]["candidate_menus_per_domain"] == 500
    assert body["profile"]["max_oracle_action_size_share"] == 0.60


def test_validation_profile_put_then_reset(server_env_with_generation):
    client, _, _ = server_env_with_generation
    put_resp = client.put("/api/validation-profile", json={"overrides": {"min_feasible_subset_actions": 1}})
    assert put_resp.status_code == 200
    assert put_resp.json()["profile"]["min_feasible_subset_actions"] == 1

    get_resp = client.get("/api/validation-profile")
    assert get_resp.json()["overrides"] == {"min_feasible_subset_actions": 1}

    reset_resp = client.post("/api/validation-profile/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["overrides"] == {}
    assert reset_resp.json()["profile"]["min_feasible_subset_actions"] == 10


def test_run_requirements_endpoint_reflects_active_profile(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    default_resp = client.get(f"/api/runs/{run_id}/requirements")
    assert default_resp.status_code == 200
    assert default_resp.json()["valid"] is False  # small fixture never matches 500/1000/1000

    client.put("/api/validation-profile", json={"overrides": {
        "candidate_menus_per_domain": 10, "candidate_standard_menus": 5, "candidate_stress_menus": 5,
        "matched_deployment_menus_per_domain": 5, "shifted_deployment_menus_per_domain": 5,
    }})
    relaxed_resp = client.get(f"/api/runs/{run_id}/requirements")
    count_fails = [c for c in relaxed_resp.json()["checks"] if c["status"] == "fail" and "count" in c["requirement"].lower()]
    assert count_fails == []
    client.post("/api/validation-profile/reset")


# --- Post-generation requirements: freeze_eligible field + PDF downloads --------


def test_run_requirements_endpoint_includes_freeze_eligible(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/requirements")
    assert resp.status_code == 200
    body = resp.json()
    assert "freeze_eligible" in body
    # No active overrides -- freeze_eligible must exactly track the active "valid".
    assert body["freeze_eligible"] == body["valid"]


def test_run_requirements_endpoint_freeze_eligible_ignores_relaxed_active_profile(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    client.put("/api/validation-profile", json={"overrides": {
        "candidate_menus_per_domain": 10, "candidate_standard_menus": 5, "candidate_stress_menus": 5,
        "matched_deployment_menus_per_domain": 5, "shifted_deployment_menus_per_domain": 5,
    }})
    relaxed_resp = client.get(f"/api/runs/{run_id}/requirements").json()
    # The relaxed profile makes count checks pass, but freeze_eligible must
    # still reflect the confirmed defaults -- this small fixture can never
    # satisfy those, so freeze_eligible must stay False regardless.
    assert relaxed_resp["freeze_eligible"] is False
    client.post("/api/validation-profile/reset")


def test_validate_generation_config_pdf_returns_valid_pdf(server_env_with_generation):
    client, _, _ = server_env_with_generation
    resp = client.get("/api/validate-generation-config/pdf", params={"seed": 55555})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    # "draft-" prefix is deliberate: this PDF is a proposed-seed check
    # against the repository's current configuration, never an official
    # selected-run report -- see the draft-vs-selected-run separation.
    assert 'filename="draft-pre-generation-seed-55555-validation.pdf"' in resp.headers["content-disposition"]
    assert resp.content[:5] == b"%PDF-"


def test_validate_generation_config_pdf_503_when_not_configured(server_env):
    client, _, _ = server_env
    resp = client.get("/api/validate-generation-config/pdf", params={"seed": 1})
    assert resp.status_code == 503


def test_validate_generation_config_pdf_rejects_non_integer_seed(server_env_with_generation):
    client, _, _ = server_env_with_generation
    resp = client.get("/api/validate-generation-config/pdf", params={"seed": "not-an-int"})
    assert resp.status_code == 422


def test_run_requirements_pdf_returns_valid_pdf(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/requirements/pdf")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert f'filename="{run_id}-post-generation-validation.pdf"' in resp.headers["content-disposition"]
    assert resp.content[:5] == b"%PDF-"
    assert resp.content.rstrip().endswith(b"%%EOF")


def test_run_requirements_pdf_rejects_invalid_run_id(server_env_with_generation):
    client, _, _ = server_env_with_generation
    resp = client.get("/api/runs/not-a-valid-run-id/requirements/pdf")
    assert resp.status_code == 400


def test_run_requirements_pdf_404_for_uncataloged_run_id(server_env_with_generation):
    client, _, _ = server_env_with_generation
    resp = client.get("/api/runs/seed_1_cfg_000000000000/requirements/pdf")
    assert resp.status_code == 404


def test_run_requirements_pdf_freeze_eligibility_unaffected_by_relaxed_profile(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    client.put("/api/validation-profile", json={"overrides": {
        "candidate_menus_per_domain": 10, "candidate_standard_menus": 5, "candidate_stress_menus": 5,
        "matched_deployment_menus_per_domain": 5, "shifted_deployment_menus_per_domain": 5,
    }})
    resp = client.get(f"/api/runs/{run_id}/requirements/pdf")
    assert resp.status_code == 200
    assert resp.content[:5] == b"%PDF-"
    client.post("/api/validation-profile/reset")


def test_seed_package_download_contains_every_manifest_file_plus_pdf(server_env_with_generation):
    import io
    import zipfile

    client, run_id, paths = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/seed-package")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert f'filename="{run_id}_seed_package.zip"' in resp.headers["content-disposition"]

    run_dir = paths.data_root / "runs" / run_id
    manifest = json.loads((run_dir / "manifest.json").read_text())
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
        assert f"{run_id}/manifest.json" in names
        assert f"{run_id}/postgeneration_validation.pdf" in names
        for domain_banks in manifest["banks"].values():
            for bank_entry in domain_banks.values():
                for rel_path in bank_entry["files"].values():
                    arcname = f"{run_id}/{rel_path}"
                    assert arcname in names
                    assert zf.read(arcname) == (run_dir / rel_path).read_bytes()
        pdf_bytes = zf.read(f"{run_id}/postgeneration_validation.pdf")
        assert pdf_bytes[:5] == b"%PDF-"


def test_seed_package_download_rejects_invalid_run_id(server_env_with_generation):
    client, _, _ = server_env_with_generation
    resp = client.get("/api/runs/not-a-valid-run-id/seed-package")
    assert resp.status_code == 400


def test_seed_package_download_404_for_uncataloged_run_id(server_env_with_generation):
    client, _, _ = server_env_with_generation
    resp = client.get("/api/runs/seed_1_cfg_000000000000/seed-package")
    assert resp.status_code == 404


# --- Regression: presentation ("report") never changes validation outcomes -----


def test_validate_generation_config_report_preserves_underlying_validity(server_env_with_generation):
    client, _, _ = server_env_with_generation
    resp = client.post("/api/validate-generation-config", json={"seed": 424243})
    body = resp.json()
    assert body["report"]["summary"]["valid"] == body["valid"]
    assert body["report"]["summary"]["total"] == len(body["checks"])
    passed = sum(1 for c in body["checks"] if c["status"] == "pass")
    failed = sum(1 for c in body["checks"] if c["status"] == "fail")
    assert body["report"]["summary"]["passed"] == passed
    assert body["report"]["summary"]["failed"] == failed
    grouped_requirements = {c["requirement"] for s in body["report"]["sections"] for c in s["checks"]}
    assert grouped_requirements == {c["requirement"] for c in body["checks"]}


def test_run_requirements_report_preserves_underlying_validity_and_checks(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/requirements")
    body = resp.json()
    report = body["report"]
    assert report["summary"]["valid"] == body["valid"]
    assert report["summary"]["freeze_eligible"] == body["freeze_eligible"]
    grouped_and_oracle = [c for s in report["sections"] for c in s["checks"]] + report["oracle_size_comparison"]
    # paired_deployment_shift (2 checks/domain) and empty_oracle_share
    # (1 check/bank) are rendered as their own dedicated tables (see
    # rulereveal.validation_report), not repeated inside `sections`.
    dedicated_table_requirements = {
        "Paired oracle-action change rate", "Paired oracle-size change rate", "Empty-oracle share",
    }
    checks_covered_elsewhere = [c for c in body["checks"] if c["requirement"] not in dedicated_table_requirements]
    assert len(grouped_and_oracle) == len(checks_covered_elsewhere)
    original_statuses = {(c["requirement"], c.get("domain"), c.get("bank")): c["status"] for c in body["checks"]}
    for c in grouped_and_oracle:
        key = (c["requirement"], c.get("domain"), c.get("bank"))
        assert c["status"] == original_statuses[key]


# --- Manual freeze / unfreeze ---------------------------------------------------


def test_freeze_requires_explicit_confirmation(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    resp = client.post(f"/api/runs/{run_id}/freeze", json={"confirm": False})
    assert resp.status_code == 400


def test_freeze_fails_when_confirmed_defaults_fail(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    resp = client.post(f"/api/runs/{run_id}/freeze", json={"confirm": True})
    assert resp.status_code == 422
    manifest_resp = client.get(f"/api/runs/{run_id}")
    assert manifest_resp.json()["manifest"]["run_status"] != "frozen"


def test_freeze_ignores_a_relaxed_active_profile(isolated_env):
    client, run_id, _ = isolated_env
    # Relax the active profile so this small run would "pass" evaluation...
    client.put("/api/validation-profile", json={"overrides": {
        "candidate_menus_per_domain": 10, "candidate_standard_menus": 5, "candidate_stress_menus": 5,
        "matched_deployment_menus_per_domain": 5, "shifted_deployment_menus_per_domain": 5,
    }})
    relaxed = client.get(f"/api/runs/{run_id}/requirements").json()
    assert not any(c["status"] == "fail" and "count" in c["requirement"].lower() for c in relaxed["checks"])

    # ...but freezing must still use the confirmed defaults and refuse.
    resp = client.post(f"/api/runs/{run_id}/freeze", json={"confirm": True})
    assert resp.status_code == 422
    client.post("/api/validation-profile/reset")


def test_unfreeze_requires_confirmation_and_is_a_no_op_when_not_frozen(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    resp = client.post(f"/api/runs/{run_id}/unfreeze", json={"confirm": False})
    assert resp.status_code == 400
    resp = client.post(f"/api/runs/{run_id}/unfreeze", json={"confirm": True})
    assert resp.status_code == 200
    assert resp.json()["already_unfrozen"] is True


def test_freeze_then_unfreeze_round_trip(isolated_env, monkeypatch):
    import rulereveal.run_requirements as rr

    client, run_id, paths = isolated_env
    monkeypatch.setattr(
        rr, "DEFAULT_VALIDATION_PROFILE",
        {**rr.DEFAULT_VALIDATION_PROFILE, "candidate_menus_per_domain": 10, "candidate_standard_menus": 5,
         "candidate_stress_menus": 5, "matched_deployment_menus_per_domain": 5, "shifted_deployment_menus_per_domain": 5,
         "max_oracle_action_size_share": 1.0,
         # This tiny toy fixture has far too few matched/shifted pairs and
         # menus for the confirmed paired-oracle-change/empty-oracle-share
         # ranges to be meaningful -- relax them fully, same spirit as the
         # count/share relaxations above (freeze/archive mechanics under
         # test here, not these specific confirmed targets).
         "min_paired_oracle_action_change_rate": 0.0, "max_paired_oracle_action_change_rate": 1.0,
         "min_paired_oracle_size_change_rate": 0.0, "max_paired_oracle_size_change_rate": 1.0,
         "max_empty_oracle_share": 1.0},
    )
    freeze_resp = client.post(f"/api/runs/{run_id}/freeze", json={"confirm": True})
    assert freeze_resp.status_code == 200, freeze_resp.json()
    assert freeze_resp.json()["run_status"] == "frozen"
    assert client.get(f"/api/runs/{run_id}").json()["manifest"]["run_status"] == "frozen"

    unfreeze_resp = client.post(f"/api/runs/{run_id}/unfreeze", json={"confirm": True})
    assert unfreeze_resp.status_code == 200
    assert unfreeze_resp.json()["run_status"] == "generated"
    assert client.get(f"/api/runs/{run_id}").json()["manifest"]["run_status"] == "generated"


# --- Safe archive ----------------------------------------------------------------


def test_archive_requires_confirmation(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    resp = client.post(f"/api/runs/{run_id}/archive", json={"confirm": False})
    assert resp.status_code == 400


def test_archive_preview_reports_affected_artifacts(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/archive-preview")
    assert resp.status_code == 200
    body = resp.json()
    assert body["run_id"] == run_id
    assert body["matrices_exist"] is True
    assert body["frozen"] is False


def test_archive_refuses_frozen_run(isolated_env, monkeypatch):
    import rulereveal.run_requirements as rr

    client, run_id, _ = isolated_env
    monkeypatch.setattr(
        rr, "DEFAULT_VALIDATION_PROFILE",
        {**rr.DEFAULT_VALIDATION_PROFILE, "candidate_menus_per_domain": 10, "candidate_standard_menus": 5,
         "candidate_stress_menus": 5, "matched_deployment_menus_per_domain": 5, "shifted_deployment_menus_per_domain": 5,
         "max_oracle_action_size_share": 1.0,
         # This tiny toy fixture has far too few matched/shifted pairs and
         # menus for the confirmed paired-oracle-change/empty-oracle-share
         # ranges to be meaningful -- relax them fully, same spirit as the
         # count/share relaxations above (freeze/archive mechanics under
         # test here, not these specific confirmed targets).
         "min_paired_oracle_action_change_rate": 0.0, "max_paired_oracle_action_change_rate": 1.0,
         "min_paired_oracle_size_change_rate": 0.0, "max_paired_oracle_size_change_rate": 1.0,
         "max_empty_oracle_share": 1.0},
    )
    client.post(f"/api/runs/{run_id}/freeze", json={"confirm": True})
    resp = client.post(f"/api/runs/{run_id}/archive", json={"confirm": True})
    assert resp.status_code == 409
    client.post(f"/api/runs/{run_id}/unfreeze", json={"confirm": True})


def test_archive_frozen_run_with_reason_is_allowed_and_labeled_superseded(isolated_env, monkeypatch):
    import rulereveal.run_requirements as rr

    client, run_id, paths = isolated_env
    monkeypatch.setattr(
        rr, "DEFAULT_VALIDATION_PROFILE",
        {**rr.DEFAULT_VALIDATION_PROFILE, "candidate_menus_per_domain": 10, "candidate_standard_menus": 5,
         "candidate_stress_menus": 5, "matched_deployment_menus_per_domain": 5, "shifted_deployment_menus_per_domain": 5,
         "max_oracle_action_size_share": 1.0,
         # This tiny toy fixture has far too few matched/shifted pairs and
         # menus for the confirmed paired-oracle-change/empty-oracle-share
         # ranges to be meaningful -- relax them fully, same spirit as the
         # count/share relaxations above (freeze/archive mechanics under
         # test here, not these specific confirmed targets).
         "min_paired_oracle_action_change_rate": 0.0, "max_paired_oracle_action_change_rate": 1.0,
         "min_paired_oracle_size_change_rate": 0.0, "max_paired_oracle_size_change_rate": 1.0,
         "max_empty_oracle_share": 1.0},
    )
    client.post(f"/api/runs/{run_id}/freeze", json={"confirm": True})
    reason = "Superseded by the senior author's confirmed subset stress risk range [0.20, 0.60]."
    resp = client.post(f"/api/runs/{run_id}/archive", json={"confirm": True, "reason": reason})
    assert resp.status_code == 200
    body = resp.json()
    assert body["was_frozen"] is True
    assert body["reason"] == reason

    metadata = json.loads((Path(body["archived_to"]) / "archive_metadata.json").read_text())
    assert metadata["reason"] == reason
    assert metadata["was_frozen"] is True
    assert metadata["status"] == "archived_superseded"
    assert metadata["final_paper_compatible"] is False

    # Never mistaken for the active/final run.
    runs_resp = client.get("/api/runs")
    assert run_id not in [r["run_id"] for r in runs_resp.json()]

    # But still fully inspectable/downloadable via the archived-runs API.
    archived_id = body["archived_id"]
    listed = client.get("/api/archived-runs").json()["runs"]
    assert any(r["archived_id"] == archived_id for r in listed)
    matching = next(r for r in listed if r["archived_id"] == archived_id)
    assert matching["reason"] == reason
    assert matching["was_frozen"] is True
    assert matching["final_paper_compatible"] is False

    detail = client.get(f"/api/archived-runs/{archived_id}").json()
    assert detail["archive_metadata"]["reason"] == reason
    assert detail["manifest"]["run_id"] == run_id

    menus = client.get(f"/api/archived-runs/{archived_id}/menus/subset/candidate").json()
    assert menus["num_menus"] > 0
    menu_id = menus["menus"][0]["menu_id"]
    menu_detail = client.get(f"/api/archived-runs/{archived_id}/menus/subset/candidate/{menu_id}").json()
    assert menu_detail["menu"]["menu_id"] == menu_id

    report = client.get(f"/api/archived-runs/{archived_id}/postgeneration-report").json()
    assert "report" in report
    assert report["archive_metadata"]["reason"] == reason

    pdf_resp = client.get(f"/api/archived-runs/{archived_id}/postgeneration-report.pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"


def test_archived_run_rejects_unknown_or_malformed_id(isolated_env):
    client, run_id, _ = isolated_env
    assert client.get("/api/archived-runs/not-a-real-id").status_code == 400
    assert client.get(f"/api/archived-runs/{run_id}-20200101T000000Z").status_code == 404


def test_archive_moves_run_preserves_matrices_and_rebuilds_catalog(isolated_env):
    client, run_id, paths = isolated_env
    run_dir = paths.data_root / "runs" / run_id
    matrices_dir = paths.matrices_root / run_id
    assert run_dir.is_dir()
    assert matrices_dir.is_dir()

    resp = client.post(f"/api/runs/{run_id}/archive", json={"confirm": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["matrices_preserved"] is True
    assert not run_dir.exists()
    assert matrices_dir.is_dir()  # never touched
    from pathlib import Path

    assert Path(body["archived_to"]).is_dir()
    assert (Path(body["archived_to"]) / "manifest.json").exists()

    # The archived run must disappear from the active-run listing...
    runs_resp = client.get("/api/runs")
    assert run_id not in [r["run_id"] for r in runs_resp.json()]
    # ...and from the resolvable-run set entirely (a second archive attempt 404s).
    second = client.post(f"/api/runs/{run_id}/archive", json={"confirm": True})
    assert second.status_code == 404


def test_archive_rejects_invalid_and_unknown_run_ids(isolated_env):
    client, _, _ = isolated_env
    assert client.post("/api/runs/not-a-valid-run-id/archive", json={"confirm": True}).status_code == 400
    assert client.post("/api/runs/seed_1_cfg_000000000000/archive", json={"confirm": True}).status_code == 404


# --- Matrix provenance badges ---------------------------------------------------


def test_matrix_status_valid_external_for_a_correct_nondemo_bundle(server_env_with_generation):
    client, run_id, _ = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/agents")
    assert resp.json()["matrix_status"] == "valid_external"
    assert resp.json()["data_source"] is None


def test_matrix_status_no_matrix_folder(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "nowhere", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}/agents")
    assert resp.json() == {"matrices_available": False, "matrix_status": "no_matrix_folder"}


def test_matrix_status_incomplete_when_manifest_missing(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    write_toy_matrices(menu_run_dir, matrices_root / menu_run_dir.name, num_agents=NUM_AGENTS, seed=1, include_manifest=False)
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}/agents")
    assert resp.json()["matrices_available"] is True
    assert resp.json()["matrix_status"] == "incomplete"


def test_matrix_status_provenance_mismatch_when_hash_wrong(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    write_toy_matrices(
        menu_run_dir, matrices_root / menu_run_dir.name, num_agents=NUM_AGENTS, seed=1,
        manifest_overrides={"full_config_hash": "0" * 64},
    )
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}/agents")
    assert resp.json()["matrix_status"] == "provenance_mismatch"


def test_matrix_status_invalid_when_run_id_wrong(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    write_toy_matrices(
        menu_run_dir, matrices_root / menu_run_dir.name, num_agents=NUM_AGENTS, seed=1,
        manifest_overrides={"run_id": "seed_1_cfg_000000000000"},
    )
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}/agents")
    assert resp.json()["matrix_status"] in ("invalid", "provenance_mismatch")


def test_validate_configuration_rejects_missing_matrix_manifest_end_to_end(tmp_path, menu_run_dir):
    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    write_toy_matrices(menu_run_dir, matrices_root / menu_run_dir.name, num_agents=NUM_AGENTS, seed=1, include_manifest=False)
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.post("/api/validate-configuration", json=_basic_body(menu_run_dir.name))
    assert resp.status_code == 422
    assert "manifest" in resp.json()["detail"].lower()


# --- Reference-prior wiring ------------------------------------------------------


def test_validate_configuration_accepts_valid_reference_priors(server_env):
    client, run_id, _ = server_env
    agents = client.get(f"/api/runs/{run_id}/agents").json()["reference_agents"]
    n = len(agents)
    priors = {a["agent_id"]: 1.0 / n for a in agents}
    body = _basic_body(run_id, reference_priors=priors)
    resp = client.post("/api/validate-configuration", json=body)
    assert resp.status_code == 200


def test_validate_configuration_rejects_priors_for_wrong_agent_set(server_env):
    client, run_id, _ = server_env
    body = _basic_body(run_id, reference_priors={"NOT-A-REAL-AGENT": 1.0})
    resp = client.post("/api/validate-configuration", json=body)
    assert resp.status_code == 422


def test_validate_configuration_rejects_priors_not_summing_to_one(server_env):
    client, run_id, _ = server_env
    agents = client.get(f"/api/runs/{run_id}/agents").json()["reference_agents"]
    priors = {a["agent_id"]: 0.1 for a in agents}  # sums well below 1
    resp = client.post("/api/validate-configuration", json=_basic_body(run_id, reference_priors=priors))
    assert resp.status_code == 422


def test_run_required_stages_records_custom_priors_in_result(server_env):
    client, run_id, _ = server_env
    agents = client.get(f"/api/runs/{run_id}/agents").json()["reference_agents"]
    n = len(agents)
    custom_priors = {a["agent_id"]: (2.0 / n if i == 0 else (1.0 - 2.0 / n) / (n - 1)) for i, a in enumerate(agents)}
    body = _basic_body(run_id, reference_priors=custom_priors, seed=31)
    resp = client.post("/api/run-required-stages", json=body)
    job = _wait_for_job(client, resp.json()["job_id"])
    assert job["status"] == "completed"
    result = client.get(f"/api/results/{job['result_id']}").json()
    assert result["config"]["priors_source"] == "custom"
    assert result["config"]["priors_used"] == pytest.approx(custom_priors)


def test_different_priors_yield_different_cached_results(server_env):
    client, run_id, _ = server_env
    agents = client.get(f"/api/runs/{run_id}/agents").json()["reference_agents"]
    n = len(agents)
    uniform = {a["agent_id"]: 1.0 / n for a in agents}
    skewed = {a["agent_id"]: (0.7 if i == 0 else 0.3 / (n - 1)) for i, a in enumerate(agents)}

    first = client.post("/api/run-required-stages", json=_basic_body(run_id, reference_priors=uniform, seed=41))
    job1 = _wait_for_job(client, first.json()["job_id"])
    second = client.post("/api/run-required-stages", json=_basic_body(run_id, reference_priors=skewed, seed=41))
    if second.json()["status"] == "job":
        job2 = _wait_for_job(client, second.json()["job_id"])
        result_id_2 = job2["result_id"]
    else:
        result_id_2 = second.json()["result_id"]

    assert job1["result_id"] != result_id_2

    # Requesting the uniform-prior config again must hit the SAME cached
    # result, never the skewed one -- proving the hash is prior-sensitive,
    # not just prior-blind-and-coincidentally-different.
    repeat = client.post("/api/run-required-stages", json=_basic_body(run_id, reference_priors=uniform, seed=41))
    assert repeat.json()["status"] == "cached"
    assert repeat.json()["result_id"] == job1["result_id"]


# --- Demo/synthetic matrix generation (pipeline testing only) -------------------


def _wait_for_job_status(client, job_id, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        data = resp.json()
        if data["status"] in ("completed", "failed", "cancelled"):
            return data
        time.sleep(0.1)
    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")


# --- Matrix bundle upload --------------------------------------------------------


def _demo_bundle_zip(menu_run_dir: Path, tmp_path: Path) -> Path:
    import zipfile

    from rulereveal.demo_matrices import generate_demo_matrices

    source_dir = tmp_path / "source_matrices" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, source_dir)
    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in source_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(source_dir))
    return zip_path


def test_matrix_bundle_contract_endpoint_reflects_actual_contract(server_env):
    client, _, _ = server_env
    resp = client.get("/api/matrix-bundle-contract")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["required"]) == 14
    assert "reference_agents.csv" in body["required"]
    assert "manifest.json" in body["required"]


def test_matrix_checklist_endpoint_no_bundle(tmp_path, menu_run_dir):
    from rulereveal.server import ServerPaths, create_app
    from fastapi.testclient import TestClient

    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "nowhere", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}/matrix-checklist")
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is False
    assert all(
        f["status"] == "missing" or (f["requirement"] == "legacy_only" and f["status"] == "not_applicable")
        for f in body["files"]
    )


def test_matrix_upload_stage_and_publish_end_to_end(tmp_path, menu_run_dir):
    from rulereveal.server import ServerPaths, create_app
    from fastapi.testclient import TestClient

    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    zip_path = _demo_bundle_zip(menu_run_dir, tmp_path)
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/matrix-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    assert stage_resp.status_code == 200
    body = stage_resp.json()
    assert body["valid"] is True
    staging_id = body["staging_id"]

    # Re-fetching the staged upload by ID must return the same result.
    get_resp = client.get(f"/api/matrix-uploads/{staging_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["valid"] is True

    publish_resp = client.post(f"/api/runs/{run_id}/matrix-upload/publish", json={"staging_id": staging_id, "confirm": True})
    assert publish_resp.status_code == 200
    assert publish_resp.json()["published"] is True
    assert publish_resp.json()["backed_up_to"] is None

    assert (matrices_root / run_id / "manifest.json").exists()
    agents_resp = client.get(f"/api/runs/{run_id}/agents")
    assert agents_resp.json()["matrix_status"] == "valid_demo"

    # The staging entry is consumed -- publishing again 404s.
    second_publish = client.post(f"/api/runs/{run_id}/matrix-upload/publish", json={"staging_id": staging_id, "confirm": True})
    assert second_publish.status_code == 404


def test_matrix_upload_publish_requires_confirmation(tmp_path, menu_run_dir):
    from rulereveal.server import ServerPaths, create_app
    from fastapi.testclient import TestClient

    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "matrices", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    zip_path = _demo_bundle_zip(menu_run_dir, tmp_path)
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/matrix-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    staging_id = stage_resp.json()["staging_id"]

    resp = client.post(f"/api/runs/{run_id}/matrix-upload/publish", json={"staging_id": staging_id, "confirm": False})
    assert resp.status_code == 400


def test_matrix_upload_publish_rejects_invalid_staged_bundle(tmp_path, menu_run_dir):
    import zipfile

    from rulereveal.server import ServerPaths, create_app
    from fastapi.testclient import TestClient

    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "matrices", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    # An empty ZIP: no required files at all -- structurally incomplete.
    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, "w"):
        pass
    with open(empty_zip, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/matrix-upload/stage", files={"file": ("empty.zip", f, "application/zip")})
    assert stage_resp.status_code == 200
    body = stage_resp.json()
    assert body["valid"] is False
    staging_id = body["staging_id"]

    publish_resp = client.post(f"/api/runs/{run_id}/matrix-upload/publish", json={"staging_id": staging_id, "confirm": True})
    assert publish_resp.status_code == 422
    # Nothing was published.
    assert not (paths.matrices_root / run_id).exists()


def test_matrix_upload_discard(tmp_path, menu_run_dir):
    from rulereveal.server import ServerPaths, create_app
    from fastapi.testclient import TestClient

    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "matrices", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    zip_path = _demo_bundle_zip(menu_run_dir, tmp_path)
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/matrix-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    staging_id = stage_resp.json()["staging_id"]

    discard_resp = client.post(f"/api/runs/{run_id}/matrix-upload/discard", json={"staging_id": staging_id})
    assert discard_resp.status_code == 200
    assert client.get(f"/api/matrix-uploads/{staging_id}").status_code == 404
    # Discarding leaves no active bundle behind.
    assert not (paths.matrices_root / run_id).exists()


def test_matrix_upload_publish_backs_up_existing_bundle(tmp_path, menu_run_dir):
    from pathlib import Path

    from rulereveal.server import ServerPaths, create_app
    from fastapi.testclient import TestClient

    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    paths = ServerPaths(data_root=data_root, matrices_root=matrices_root, results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    zip_path = _demo_bundle_zip(menu_run_dir, tmp_path)

    with open(zip_path, "rb") as f:
        first_stage = client.post(f"/api/runs/{run_id}/matrix-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    first_publish = client.post(
        f"/api/runs/{run_id}/matrix-upload/publish",
        json={"staging_id": first_stage.json()["staging_id"], "confirm": True},
    )
    assert first_publish.json()["backed_up_to"] is None

    with open(zip_path, "rb") as f:
        second_stage = client.post(f"/api/runs/{run_id}/matrix-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    second_publish = client.post(
        f"/api/runs/{run_id}/matrix-upload/publish",
        json={"staging_id": second_stage.json()["staging_id"], "confirm": True},
    )
    assert second_publish.status_code == 200
    backed_up_to = second_publish.json()["backed_up_to"]
    assert backed_up_to is not None
    assert Path(backed_up_to).is_dir()
    assert (Path(backed_up_to) / "manifest.json").exists()
    # The active bundle is still present and valid (the new copy).
    assert (matrices_root / run_id / "manifest.json").exists()


def test_matrix_upload_stage_rejects_traversal_zip_via_http(tmp_path, menu_run_dir):
    import zipfile

    from rulereveal.server import ServerPaths, create_app
    from fastapi.testclient import TestClient

    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "matrices", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../etc/passwd", "evil")
    with open(evil_zip, "rb") as f:
        resp = client.post(f"/api/runs/{run_id}/matrix-upload/stage", files={"file": ("evil.zip", f, "application/zip")})
    assert resp.status_code == 400
    assert "traversal" in resp.json()["detail"].lower()
    # No staging directory left behind for this run.
    assert not (paths.matrices_root / "_staging").exists() or not any((paths.matrices_root / "_staging").iterdir())


def test_matrix_upload_publish_rejects_mismatched_run_id(tmp_path, menu_run_dir):
    from rulereveal.server import ServerPaths, create_app
    from fastapi.testclient import TestClient

    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "matrices", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    zip_path = _demo_bundle_zip(menu_run_dir, tmp_path)
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/matrix-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    staging_id = stage_resp.json()["staging_id"]

    # Attempt to publish it against a DIFFERENT (but validly-shaped) run ID.
    other_run_id = "seed_1_cfg_000000000000"
    resp = client.post(f"/api/runs/{other_run_id}/matrix-upload/publish", json={"staging_id": staging_id, "confirm": True})
    assert resp.status_code == 404  # other_run_id itself does not exist/resolve


# --- Demo-matrix pipeline smoke tests (matched + shifted, every method) --------


ALL_METHOD_NAMES = (
    "rulereveal_direct", "rulereveal_lazy", "random", "max_average_regret",
    "unweighted_disagreement", "kcenter", "facility_location",
)


def _demo_env(tmp_path, menu_run_dir):
    from rulereveal.server import ServerPaths, create_app

    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(
        data_root=data_root, matrices_root=tmp_path / "matrices", results_root=tmp_path / "results",
        previews_root=None, subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
    )
    client = TestClient(create_app(paths))
    return client, menu_run_dir.name


def test_demo_matrices_smoke_experiment_matched_and_shifted_every_method(tmp_path, menu_run_dir):
    from rulereveal.demo_bundle_export import build_demo_core_matrix_bundle

    client, run_id = _demo_env(tmp_path, menu_run_dir)

    # Publish a demo core bundle via the offline builder (the runtime
    # generate-demo-matrices endpoint no longer exists).
    build_demo_core_matrix_bundle(menu_run_dir, tmp_path / "matrices" / run_id)

    for deployment_condition in ("matched_deployment", "shifted_deployment"):
        body = _basic_body(
            run_id, deployment_condition=deployment_condition,
            methods=[{"name": name} for name in ALL_METHOD_NAMES], budget_max=4,
        )
        resp = client.post("/api/run-required-stages", json=body)
        assert resp.status_code == 200, resp.json()
        job = _wait_for_generic_job(client, resp.json()["job_id"], timeout=60.0)
        assert job["status"] == "completed", (deployment_condition, job)

        result = client.get(f"/api/results/{job['result_id']}").json()
        method_names_in_result = {m["method"] for m in result["method_summary"]}
        assert method_names_in_result == set(ALL_METHOD_NAMES), (deployment_condition, method_names_in_result)
        assert result["config"]["deployment_condition"] == deployment_condition

        curve_resp = client.get(f"/api/results/{job['result_id']}/budget/2")
        assert curve_resp.status_code == 200
        assert len(curve_resp.json()) == len(ALL_METHOD_NAMES)


# --- Auto-select passing seed (POST /api/auto-select-seed) ----------------------
#
# 2029 is a real, full production-size seed used here so a fresh generation
# through the actual server job path is exercised at least once, end to end
# -- this test is about the auto-select-seed/generate-run PLUMBING (does the
# job complete, is the found run correctly reused), not about seed 2029
# itself passing every confirmed target under the revised subset stress/
# shifted risk range (it does not -- see docs/MENU_BANK_DESIGN.md and the
# final report's seed-2029 findings). The confirmed paired-oracle/empty-
# oracle targets are relaxed here for exactly that reason, mirroring the
# same relaxation already used for the freeze/archive mechanics tests above.

SEED_SEARCH_KNOWN_PASSING_SEED = 2029


def test_auto_select_seed_finds_seed_and_generate_run_reuses_it_without_regenerating(server_env_with_generation, monkeypatch):
    import rulereveal.run_requirements as rr

    client, _, _ = server_env_with_generation
    monkeypatch.setattr(
        rr, "DEFAULT_VALIDATION_PROFILE",
        {
            **rr.DEFAULT_VALIDATION_PROFILE,
            "min_paired_oracle_action_change_rate": 0.0, "max_paired_oracle_action_change_rate": 1.0,
            "min_paired_oracle_size_change_rate": 0.0, "max_paired_oracle_size_change_rate": 1.0,
            "max_empty_oracle_share": 1.0,
        },
    )

    resp = client.post("/api/auto-select-seed", json={"start_seed": SEED_SEARCH_KNOWN_PASSING_SEED})
    assert resp.status_code == 200
    job = _wait_for_generic_job(client, resp.json()["job_id"], timeout=90.0)
    assert job["status"] == "completed", job
    assert job["payload"]["status"] == "found"
    assert job["payload"]["seed"] == SEED_SEARCH_KNOWN_PASSING_SEED
    assert job["payload"]["reused"] is False
    run_id = job["payload"]["run_id"]
    assert job["result_id"] == run_id

    # Filling that seed into "Generate Run" afterward must reuse the exact
    # run the search already produced -- never a second, redundant job.
    gen_resp = client.post("/api/generate-run", json={"seed": SEED_SEARCH_KNOWN_PASSING_SEED})
    assert gen_resp.status_code == 200
    gen_body = gen_resp.json()
    assert gen_body["status"] == "existing_run"
    assert gen_body["run_id"] == run_id


def test_auto_select_seed_dedups_concurrent_identical_requests(server_env_with_generation, monkeypatch):
    from rulereveal import server as server_module

    def _slow_fake(*args, **kwargs):
        time.sleep(0.3)
        return {"status": "exhausted", "start_seed": 31000, "attempts": 1, "skipped": []}

    monkeypatch.setattr(server_module, "auto_select_passing_seed", _slow_fake)
    client, _, _ = server_env_with_generation

    first = client.post("/api/auto-select-seed", json={"start_seed": 31000})
    second = client.post("/api/auto-select-seed", json={"start_seed": 31000})
    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["job_id"] == second.json()["job_id"]
    job = _wait_for_generic_job(client, first.json()["job_id"], timeout=5.0)
    assert job["status"] == "completed"


def test_auto_select_seed_reports_exhausted_search(server_env_with_generation, monkeypatch):
    from rulereveal import server as server_module

    monkeypatch.setattr(
        server_module, "auto_select_passing_seed",
        lambda *a, **k: {
            "status": "exhausted", "start_seed": 40000, "attempts": 3,
            "skipped": [{"seed": 40000 + i, "reason": "failed: subset/matched_deployment"} for i in range(3)],
        },
    )
    client, _, _ = server_env_with_generation
    resp = client.post("/api/auto-select-seed", json={"start_seed": 40000})
    assert resp.status_code == 200
    job = _wait_for_generic_job(client, resp.json()["job_id"], timeout=5.0)
    assert job["status"] == "completed"
    assert job["payload"]["status"] == "exhausted"
    assert job["payload"]["attempts"] == 3
    assert len(job["payload"]["skipped"]) == 3


def test_auto_select_seed_cancel_before_generation_never_writes_a_run(server_env_with_generation):
    from rulereveal.generation_runner import load_scheduling_config, load_subset_config
    from rulereveal.generators.common import GENERATOR_VERSION
    from rulereveal.run_identity import build_run_id, compute_config_hash

    client, _, paths = server_env_with_generation
    resp = client.post("/api/auto-select-seed", json={"start_seed": 96000})
    job_id = resp.json()["job_id"]
    cancel_resp = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel_resp.status_code == 200
    # Cancellation is observed at stage boundaries, and a full-size
    # generation attempt can take ~1 min on a busy machine -- wait long
    # enough for whichever side wins the race to actually finish.
    job = _wait_for_generic_job(client, job_id, timeout=180.0)
    if job["status"] == "completed":
        pytest.skip(
            "the search finished before the cancel was observed; the "
            "cancelled-search-leaves-no-run property was not exercised in "
            "this run"
        )
    assert job["status"] == "cancelled"

    full_hash = compute_config_hash(load_subset_config(SUBSET_CONFIG_PATH), load_scheduling_config(SCHEDULING_CONFIG_PATH), GENERATOR_VERSION)
    run_id = build_run_id(96000, full_hash)
    assert not (paths.data_root / "runs" / run_id).exists()


def test_auto_select_seed_requires_generation_configured():
    from rulereveal.server import ServerPaths, create_app

    paths = ServerPaths(data_root=Path("/tmp/does-not-matter"), matrices_root=Path("/tmp/does-not-matter"), results_root=Path("/tmp/does-not-matter"))
    client = TestClient(create_app(paths))
    resp = client.post("/api/auto-select-seed", json={"start_seed": 1})
    assert resp.status_code == 503


# --- Analysis random seed: renamed, relocated, never confused with generation seed --


def test_experiment_config_seed_field_only_affects_random_baseline(server_env_with_generation):
    """Server-side confirmation of the dashboard investigation: config.seed
    only reaches the "random" baseline method (see rulereveal.j6._run_one_method
    and rulereveal.j5.random_selection) -- every deterministic method's
    output must be identical across two different seed values.
    """
    client, run_id, _paths = server_env_with_generation
    deterministic_methods = ["rulereveal_direct", "rulereveal_lazy", "max_average_regret", "unweighted_disagreement", "kcenter", "facility_location"]
    all_methods = deterministic_methods + ["random"]
    results = {}
    for seed in (0, 123456):
        body = _basic_body(run_id, methods=[{"name": name} for name in all_methods], budget_max=3)
        body["seed"] = seed
        resp = client.post("/api/run-required-stages", json=body)
        assert resp.status_code == 200, resp.json()
        job = _wait_for_generic_job(client, resp.json()["job_id"], timeout=30.0)
        assert job["status"] == "completed", job
        result = client.get(f"/api/results/{job['result_id']}").json()
        results[seed] = {m["method"]: m for m in result["method_summary"]}

    def _without_timing(summary: dict) -> dict:
        return {k: v for k, v in summary.items() if k != "runtime_seconds"}

    for name in deterministic_methods:
        assert _without_timing(results[0][name]) == _without_timing(results[123456][name]), f"{name} must be seed-independent"

    # random's own summary can coincidentally tie on a tiny fixture (few
    # possible selections), so confirm the flip side directly at the unit
    # level instead: two different seed values really do change which 100
    # repetitions get drawn (rulereveal.j5.random_selection).
    from rulereveal import j5

    menu_ids = [f"m{i}" for i in range(8)]
    rep_a = j5.random_selection(len(menu_ids), menu_ids, budget=3, root_seed=0, coverage=[1] * len(menu_ids), weights=[1.0] * len(menu_ids))
    rep_b = j5.random_selection(len(menu_ids), menu_ids, budget=3, root_seed=123456, coverage=[1] * len(menu_ids), weights=[1.0] * len(menu_ids))
    assert rep_a.repetition_seeds != rep_b.repetition_seeds, "the random baseline must actually depend on the seed field"
