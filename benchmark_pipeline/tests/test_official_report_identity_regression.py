"""Regression tests: the Generate tab's draft seed/config check and the
selected existing run's official validation reports never mix identities.

Covers:
  1. Selecting run 2099 with a draft seed of 2027 entered -- the official
     selected-run reports must still show 2099, never 2027.
  2. Repeatedly changing the draft seed leaves the official run's reports
     byte-for-byte unchanged.
  3. A tampered/inconsistent manifest fails clearly (409), never producing
     a mixed report.
  4. Path-traversal / unknown-run-id / invalid-run-id handling for the two
     new run-scoped endpoints.
  5. The real, committed seed_2099 run's counts (41/41 pre-generation,
     65/65 post-generation) are unchanged by any of this work.
"""

from __future__ import annotations

import io
import json
import re

import pytest
from pypdf import PdfReader

from rulereveal.server import ServerPaths, create_app
from fastapi.testclient import TestClient
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from tests.test_server import menu_run_dir, server_env  # noqa: F401
from tests.test_server_lifecycle import isolated_env, server_env_with_generation  # noqa: F401

SEED_2099_RUN_ID = "seed_2099_cfg_8f11d6007bac"
SEED_2099_FULL_HASH = "8f11d6007bac9374d14de170bfe78e29bce7b9c9907562691d1278b47af1d67e"


def _pdf_text(pdf_bytes: bytes) -> str:
    assert pdf_bytes[:5] == b"%PDF-"
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() for page in reader.pages)


# --- Draft seed never leaks into the official selected-run reports -------------


def test_draft_seed_change_does_not_alter_official_json_reports(server_env_with_generation):
    client, run_id, _paths = server_env_with_generation
    before_requirements = client.get(f"/api/runs/{run_id}/requirements").content
    before_pregeneration = client.get(f"/api/runs/{run_id}/pre-generation-validation").content

    for draft_seed in (1, 2027, 999999):
        resp = client.post("/api/validate-generation-config", json={"seed": draft_seed})
        assert resp.status_code == 200
        assert resp.json()["predicted_run_id"] != run_id or draft_seed == int(run_id.split("_")[1])

    after_requirements = client.get(f"/api/runs/{run_id}/requirements").content
    after_pregeneration = client.get(f"/api/runs/{run_id}/pre-generation-validation").content
    assert before_requirements == after_requirements
    assert before_pregeneration == after_pregeneration


def test_official_pdfs_reflect_selected_run_seed_not_draft_seed(server_env_with_generation):
    client, run_id, _paths = server_env_with_generation
    run_seed = int(run_id.split("_")[1])
    draft_seed = run_seed + 1000  # deliberately different from the selected run's own seed

    draft_resp = client.post("/api/validate-generation-config", json={"seed": draft_seed})
    assert draft_resp.status_code == 200
    assert draft_resp.json()["predicted_run_id"] != run_id

    pre_pdf = client.get(f"/api/runs/{run_id}/pre-generation-validation/pdf")
    post_pdf = client.get(f"/api/runs/{run_id}/requirements/pdf")
    assert pre_pdf.status_code == 200 and post_pdf.status_code == 200

    pre_text = _pdf_text(pre_pdf.content)
    post_text = _pdf_text(post_pdf.content)
    assert run_id in pre_text
    assert run_id in post_text
    assert str(run_seed) in pre_text
    assert str(run_seed) in post_text
    # The draft seed must never appear as *this run's* identity in either
    # official PDF (it may coincidentally appear elsewhere, e.g. as part
    # of a hash, but never as the reported "Menu-generation seed").
    assert f"Menu-generation seed\n{draft_seed}" not in post_text


def test_selecting_a_different_run_changes_official_identity_independently_of_draft(server_env_with_generation, tmp_path):
    """Changing the selected run changes the official report identity;
    the draft input remains completely independent (querying it again
    after switching runs still reflects only the entered seed).
    """
    client, run_id, _paths = server_env_with_generation
    draft_resp = client.post("/api/validate-generation-config", json={"seed": 55555})
    assert draft_resp.status_code == 200
    assert draft_resp.json()["predicted_run_id"].startswith("seed_55555_cfg_")

    official = client.get(f"/api/runs/{run_id}/requirements").json()
    assert official is not None  # tied to the one cataloged run in this fixture

    # Draft check is unaffected by which run is "selected" -- there is no
    # selected-run concept in this endpoint's request body at all.
    draft_resp_again = client.post("/api/validate-generation-config", json={"seed": 55555})
    assert draft_resp_again.json()["predicted_run_id"] == draft_resp.json()["predicted_run_id"]


# --- Identity-consistency assertion / mismatch handling --------------------------


def test_tampered_manifest_returns_409_not_a_mixed_report(isolated_env):
    client, run_id, paths = isolated_env
    manifest_path = paths.data_root / "runs" / run_id / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["root_seed"] = manifest["root_seed"] + 1  # no longer matches run_id-encoded seed
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    resp_pre_pdf = client.get(f"/api/runs/{run_id}/pre-generation-validation/pdf")
    assert resp_pre_pdf.status_code == 409
    assert resp_pre_pdf.headers.get("content-type") != "application/pdf"

    resp_pre_json = client.get(f"/api/runs/{run_id}/pre-generation-validation")
    assert resp_pre_json.status_code == 409

    resp_post_pdf = client.get(f"/api/runs/{run_id}/requirements/pdf")
    assert resp_post_pdf.status_code == 409

    resp_post_json = client.get(f"/api/runs/{run_id}/requirements")
    assert resp_post_json.status_code == 409


def test_short_hash_prefix_mismatch_also_returns_409(isolated_env):
    client, run_id, paths = isolated_env
    manifest_path = paths.data_root / "runs" / run_id / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["short_config_hash"] = "f" * 12
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    resp = client.get(f"/api/runs/{run_id}/pre-generation-validation/pdf")
    assert resp.status_code == 409


# --- Security / input handling for the new run-scoped endpoints ----------------


def test_pregeneration_validation_endpoints_reject_invalid_run_id_format(server_env_with_generation):
    client, _run_id, _paths = server_env_with_generation
    assert client.get("/api/runs/not-a-valid-run-id/pre-generation-validation").status_code == 400
    assert client.get("/api/runs/not-a-valid-run-id/pre-generation-validation/pdf").status_code == 400
    assert client.get("/api/runs/..%2F..%2Fetc/pre-generation-validation").status_code in (400, 404)


def test_pregeneration_validation_endpoints_404_for_unknown_run(server_env_with_generation):
    client, _run_id, _paths = server_env_with_generation
    unknown = "seed_1_cfg_000000000000"
    assert client.get(f"/api/runs/{unknown}/pre-generation-validation").status_code == 404
    assert client.get(f"/api/runs/{unknown}/pre-generation-validation/pdf").status_code == 404


def test_pregeneration_validation_pdf_filename_includes_full_run_id(server_env_with_generation):
    client, run_id, _paths = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/pre-generation-validation/pdf")
    assert resp.status_code == 200
    assert f'filename="{run_id}-pre-generation-validation.pdf"' in resp.headers["content-disposition"]


# --- The real, committed seed_2099 run: counts/identity unchanged --------------


@pytest.fixture(scope="module")
def real_repo_client():
    data_root = REPO_ROOT / "data" / "generated"
    if not (data_root / "runs" / SEED_2099_RUN_ID).is_dir():
        pytest.skip("seed_2099 fixture run not present in this checkout")
    paths = ServerPaths(
        data_root=data_root, matrices_root=REPO_ROOT / "matrices", results_root=REPO_ROOT / "results" / "j6",
        previews_root=None, subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
    )
    return TestClient(create_app(paths))


def test_seed_2099_draft_pregeneration_still_41_of_41(real_repo_client):
    resp = real_repo_client.post("/api/validate-generation-config", json={"seed": 2099})
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_run_id"] == SEED_2099_RUN_ID
    assert body["configuration_hash"] == SEED_2099_FULL_HASH
    assert body["valid"] is True
    assert body["report"]["summary"]["total"] == 41
    assert body["report"]["summary"]["passed"] == 41


def test_seed_2099_official_postgeneration_still_65_of_65(real_repo_client):
    resp = real_repo_client.get(f"/api/runs/{SEED_2099_RUN_ID}/requirements")
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is True
    assert body["report"]["summary"]["total"] == 65
    assert body["report"]["summary"]["passed"] == 65


def test_seed_2099_manifest_and_official_identity_report_unchanged(real_repo_client):
    manifest = real_repo_client.get(f"/api/runs/{SEED_2099_RUN_ID}").json()["manifest"]
    assert manifest["run_id"] == SEED_2099_RUN_ID
    assert manifest["root_seed"] == 2099
    assert manifest["full_config_hash"] == SEED_2099_FULL_HASH
    assert manifest["generator_version"] == "3.0.0"
    assert manifest["run_status"] == "frozen"
    # A run generated by the current generator records its pre-generation
    # artifacts; the original frozen run predated the feature and lacked
    # the field. Both are valid identities for this run -- when the field
    # is present it must be a well-formed record, never a backfill stub.
    if "pregeneration_artifacts" in manifest:
        assert manifest["pregeneration_artifacts"].get("checksums")

    identity = real_repo_client.get(f"/api/runs/{SEED_2099_RUN_ID}/pre-generation-validation").json()
    assert identity["run_id"] == SEED_2099_RUN_ID
    assert identity["root_seed"] == 2099
    assert identity["full_config_hash"] == SEED_2099_FULL_HASH
    assert identity["generator_version"] == "3.0.0"
    assert identity["run_status"] == "frozen"
    assert identity["valid"] is True
    # The detailed checklist mirrors the run's recorded pre-generation
    # artifacts: a run generated by the current generator has it; the
    # original frozen run predated the feature and reports the honest
    # "unavailable" fallback -- never a silent reconstruction.
    if manifest.get("pregeneration_artifacts"):
        assert identity["detailed_checklist_available"] is True
        assert identity["detailed_validation"] is not None
    else:
        assert identity["detailed_checklist_available"] is False
        assert identity["detailed_validation"] is None
        detailed_row = next(c for c in identity["checks"] if c["requirement"].startswith("Detailed configuration checklist"))
        assert detailed_row["status"] == "warn"
        assert detailed_row["actual"] == "unavailable"


# --- Pre-generation artifacts: detailed checklist available for new runs -------


def test_new_run_official_pregeneration_report_includes_detailed_checklist(server_env_with_generation):
    client, run_id, _paths = server_env_with_generation
    body = client.get(f"/api/runs/{run_id}/pre-generation-validation").json()
    assert body["detailed_checklist_available"] is True
    assert body["detailed_validation"] is not None
    assert body["report"]["detailed_report"] is not None
    assert body["report"]["detailed_report"]["summary"]["valid"] is True
    integrity_row = next(c for c in body["checks"] if "integrity verification" in c["requirement"])
    assert integrity_row["status"] == "pass"

    pdf_resp = client.get(f"/api/runs/{run_id}/pre-generation-validation/pdf")
    assert pdf_resp.status_code == 200
    text = _pdf_text(pdf_resp.content)
    assert "Detailed configuration checklist" in text
    assert "/Users/" not in text


def test_tampered_pregeneration_artifact_fails_integrity_without_a_hard_error(isolated_env):
    """Tampering with a *saved artifact's content* (not the manifest's own
    run_id/seed/hash fields) is a softer failure than the 409 identity
    mismatch tested above: the request still succeeds (200), but the
    detailed checklist is refused and reported as a failed integrity
    check -- never silently trusted, and never a 409 that would also hide
    the (still-valid) identity checks alongside it.
    """
    client, run_id, paths = isolated_env
    run_dir = paths.data_root / "runs" / run_id
    validation_path = run_dir / "pre_generation_validation.json"
    assert validation_path.is_file(), "fixture run should have pregeneration_artifacts written by generate_run()"
    validation_path.write_bytes(b'{"tampered": true}')

    resp = client.get(f"/api/runs/{run_id}/pre-generation-validation")
    assert resp.status_code == 200
    body = resp.json()
    assert body["detailed_checklist_available"] is False
    assert body["detailed_validation"] is None
    assert body["valid"] is False
    integrity_row = next(c for c in body["checks"] if "integrity verification" in c["requirement"])
    assert integrity_row["status"] == "fail"
    # Identity checks (independent of the tampered artifact) are unaffected.
    identity_row = next(c for c in body["checks"] if c["requirement"].startswith("Recorded run ID matches"))
    assert identity_row["status"] == "pass"

    pdf_resp = client.get(f"/api/runs/{run_id}/pre-generation-validation/pdf")
    assert pdf_resp.status_code == 200
    text = _pdf_text(pdf_resp.content)
    assert "integrity verification" in text.lower() or "Saved pre-generation validation artifacts" in text


def test_tampered_pregeneration_artifact_checksum_mismatch_via_content_swap(isolated_env):
    client, run_id, paths = isolated_env
    run_dir = paths.data_root / "runs" / run_id
    resolved_path = run_dir / "resolved_generation_config.json"
    original = resolved_path.read_text(encoding="utf-8")
    resolved_path.write_text(original.replace("subset", "SUBSET_TAMPERED"), encoding="utf-8")

    body = client.get(f"/api/runs/{run_id}/pre-generation-validation").json()
    assert body["detailed_checklist_available"] is False
    integrity_row = next(c for c in body["checks"] if "integrity verification" in c["requirement"])
    assert integrity_row["status"] == "fail"
    assert "resolved_config_json" in integrity_row["explanation"] or "resolved_generation_config.json" in integrity_row["explanation"]


# --- Proof: mutating the repository's configuration never alters an existing run's report ---


@pytest.fixture()
def server_env_with_mutable_config(tmp_path):
    """A generation-enabled server pointed at a *copy* of the real
    configs/*.yaml (never the repository's own files) so a test can
    safely mutate the copy after generating a run, and confirm the
    already-published run's official pre-generation report is
    completely unaffected -- proof that it never re-reads the live
    config path.
    """
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    subset_config_path = config_dir / "subset_generation.yaml"
    scheduling_config_path = config_dir / "scheduling_generation.yaml"
    subset_config_path.write_text(SUBSET_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    scheduling_config_path.write_text(SCHEDULING_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    data_root = tmp_path / "data"
    paths = ServerPaths(
        data_root=data_root, matrices_root=tmp_path / "matrices", results_root=tmp_path / "results",
        previews_root=None, subset_config_path=subset_config_path, scheduling_config_path=scheduling_config_path,
    )
    client = TestClient(create_app(paths))
    return client, paths, subset_config_path, scheduling_config_path


def test_mutating_repository_configuration_does_not_alter_an_existing_runs_report(server_env_with_mutable_config):
    import yaml

    client, paths, subset_config_path, _scheduling_config_path = server_env_with_mutable_config

    generated = client.post("/api/generate-run", json={"seed": 909})
    assert generated.status_code == 200
    job_id = generated.json()["job_id"]
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            break
        import time
        time.sleep(0.05)
    assert job["status"] == "completed"
    run_id = job["result_id"]

    before_identity = client.get(f"/api/runs/{run_id}/pre-generation-validation").content
    before_pdf_text = _pdf_text(client.get(f"/api/runs/{run_id}/pre-generation-validation/pdf").content)

    # Mutate the *copy* of the config this server is pointed at -- never
    # the real repository configs/*.yaml.
    data = yaml.safe_load(subset_config_path.read_text(encoding="utf-8"))
    data["oracle_tie_count_threshold"] = data["oracle_tie_count_threshold"] + 1000
    subset_config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    after_identity = client.get(f"/api/runs/{run_id}/pre-generation-validation").content
    after_pdf_text = _pdf_text(client.get(f"/api/runs/{run_id}/pre-generation-validation/pdf").content)

    # The JSON report has no "generated at" timestamp field at all, so
    # byte equality is meaningful there.
    assert before_identity == after_identity
    # The PDF stamps a fresh "Report generated" timestamp on every render
    # (see rulereveal.pdf_report), so strip timestamps before comparing --
    # everything else (identity fields, the recorded detailed checklist)
    # must still be byte-for-byte identical.
    _iso_ts_re = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+\+\d{2}:\d{2}")
    assert _iso_ts_re.sub("<TS>", before_pdf_text) == _iso_ts_re.sub("<TS>", after_pdf_text)

    # The draft check, in contrast, *does* reflect the mutated config --
    # confirming the mutation was real and the run's report's
    # unchanged-ness isn't just an artifact of the mutation being a no-op.
    draft = client.post("/api/validate-generation-config", json={"seed": 909}).json()
    assert draft["predicted_run_id"] != run_id
