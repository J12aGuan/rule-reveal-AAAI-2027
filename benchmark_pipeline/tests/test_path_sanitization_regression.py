"""Regression tests: no local absolute filesystem path anywhere in a
user-facing validation PDF, downloaded filename, or API report payload --
draft (Generate tab), official selected-run, and archived-run alike.

See rulereveal.path_sanitizer.PathSanitizer, wired once per app in
rulereveal.server.create_app. These tests deliberately use real,
repo-rooted generation config paths (see tests.conftest.SUBSET_CONFIG_PATH/
SCHEDULING_CONFIG_PATH) -- the exact scenario that used to leak
"/Users/.../configs/subset_generation.yaml" into the pre-generation
validation PDF -- plus a pytest tmp_path data/matrices/results root, to
also catch a leaked temporary-directory path.
"""

from __future__ import annotations

import io
import json

import pytest
from pypdf import PdfReader

from tests.conftest import REPO_ROOT
from tests.test_server import menu_run_dir, server_env  # noqa: F401
from tests.test_server_lifecycle import isolated_env, server_env_with_generation  # noqa: F401

_FORBIDDEN_LITERAL_SUBSTRINGS = ("/Users/", "/home/", "C:\\")


def _assert_clean(text: str, *extra_forbidden: str) -> None:
    for pattern in _FORBIDDEN_LITERAL_SUBSTRINGS:
        assert pattern not in text, f"found forbidden path pattern {pattern!r} in text: {text[:2000]!r}"
    for forbidden in extra_forbidden:
        if forbidden:
            assert forbidden not in text, f"found forbidden root {forbidden!r} in text: {text[:2000]!r}"


def _pdf_text(pdf_bytes: bytes) -> str:
    assert pdf_bytes[:5] == b"%PDF-"
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() for page in reader.pages)


# --- Draft (Generate tab) pre-generation validation ----------------------------


def test_draft_pregeneration_json_has_no_local_paths(server_env_with_generation):
    client, _run_id, paths = server_env_with_generation
    resp = client.post("/api/validate-generation-config", json={"seed": 424243})
    assert resp.status_code == 200
    serialized = json.dumps(resp.json())
    _assert_clean(serialized, str(REPO_ROOT), str(paths.data_root))
    # The exact leak from the bug report: an absolute configs/*.yaml path.
    assert "configs/subset_generation.yaml" in serialized or "configs/scheduling_generation.yaml" in serialized


def test_draft_pregeneration_pdf_has_no_local_paths(server_env_with_generation):
    client, _run_id, paths = server_env_with_generation
    resp = client.get("/api/validate-generation-config/pdf", params={"seed": 424243})
    assert resp.status_code == 200
    _assert_clean(resp.content.decode("latin-1"), str(REPO_ROOT), str(paths.data_root))
    text = _pdf_text(resp.content)
    _assert_clean(text, str(REPO_ROOT), str(paths.data_root))
    # The repo-relative label survives (display humanization may turn the
    # underscore into a space, e.g. "subset generation.yaml" -- a separate,
    # pre-existing cosmetic transform, not a path leak), but the "configs/"
    # prefix -- the actual logical, repository-relative label -- must.
    assert "configs/subset" in text or "configs/scheduling" in text
    assert 'filename="draft-pre-generation-seed-424243-validation.pdf"' in resp.headers["content-disposition"]


# --- Official selected-run post-generation validation --------------------------


def test_official_postgeneration_json_has_no_local_paths(server_env_with_generation):
    client, run_id, paths = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/requirements")
    assert resp.status_code == 200
    serialized = json.dumps(resp.json())
    _assert_clean(serialized, str(REPO_ROOT), str(paths.data_root))


def test_official_postgeneration_pdf_has_no_local_paths(server_env_with_generation):
    client, run_id, paths = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/requirements/pdf")
    assert resp.status_code == 200
    text = _pdf_text(resp.content)
    _assert_clean(text, str(REPO_ROOT), str(paths.data_root))
    assert f'filename="{run_id}-post-generation-validation.pdf"' in resp.headers["content-disposition"]


# --- Official selected-run pre-generation identity report ----------------------


def test_official_pregeneration_identity_json_has_no_local_paths(server_env_with_generation):
    client, run_id, paths = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/pre-generation-validation")
    assert resp.status_code == 200
    body = resp.json()
    # This fixture run was generated after the pre-generation-artifact
    # feature existed, so the richer detailed_report (loaded from its
    # saved, checksum-verified pre_generation_validation.json) is present
    # here too -- confirming sanitization covers that payload, not merely
    # the smaller identity-only one.
    assert body["detailed_checklist_available"] is True
    assert body["report"]["detailed_report"] is not None
    serialized = json.dumps(body)
    _assert_clean(serialized, str(REPO_ROOT), str(paths.data_root))


def test_official_pregeneration_identity_pdf_has_no_local_paths(server_env_with_generation):
    client, run_id, paths = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}/pre-generation-validation/pdf")
    assert resp.status_code == 200
    text = _pdf_text(resp.content)
    _assert_clean(text, str(REPO_ROOT), str(paths.data_root))
    assert "Detailed configuration checklist" in text
    assert f'filename="{run_id}-pre-generation-validation.pdf"' in resp.headers["content-disposition"]


# --- On-disk pre-generation artifacts (written once at generation time) --------


def test_saved_pregeneration_artifact_files_have_no_local_paths_on_disk(server_env_with_generation):
    """The artifact files themselves (see
    rulereveal.generation_runner._write_pregeneration_artifacts) are
    sanitized once, at write time -- not just re-sanitized every time
    they're served -- so a direct filesystem read (e.g. by a future tool
    that isn't the dashboard server) never sees a local path either.
    """
    _client, run_id, paths = server_env_with_generation
    run_dir = paths.data_root / "runs" / run_id
    resolved_text = (run_dir / "resolved_generation_config.json").read_text(encoding="utf-8")
    validation_text = (run_dir / "pre_generation_validation.json").read_text(encoding="utf-8")
    pdf_bytes = (run_dir / "pre_generation_validation.pdf").read_bytes()
    _assert_clean(resolved_text, str(REPO_ROOT), str(paths.data_root))
    _assert_clean(validation_text, str(REPO_ROOT), str(paths.data_root))
    assert b"/Users/" not in pdf_bytes and b"/home/" not in pdf_bytes


# --- Run manifest endpoint (config_checksums stores absolute paths as keys) -----


def test_get_run_manifest_endpoint_has_no_local_paths(server_env_with_generation):
    client, run_id, paths = server_env_with_generation
    resp = client.get(f"/api/runs/{run_id}")
    assert resp.status_code == 200
    body = resp.json()
    serialized = json.dumps(body)
    _assert_clean(serialized, str(REPO_ROOT), str(paths.data_root))
    checksums = body["manifest"].get("config_checksums")
    if checksums:
        assert set(checksums.keys()) <= {"configs/subset_generation.yaml", "configs/scheduling_generation.yaml"}


# --- Archived-run reports --------------------------------------------------------


def test_archived_run_reports_have_no_local_paths(isolated_env):
    client, run_id, paths = isolated_env
    archive_resp = client.post(f"/api/runs/{run_id}/archive", json={"confirm": True, "reason": "path-sanitization regression test"})
    assert archive_resp.status_code == 200
    archived_id = archive_resp.json()["archived_id"]

    detail = client.get(f"/api/archived-runs/{archived_id}")
    assert detail.status_code == 200
    _assert_clean(json.dumps(detail.json()), str(REPO_ROOT), str(paths.data_root))

    report = client.get(f"/api/archived-runs/{archived_id}/postgeneration-report")
    assert report.status_code == 200
    _assert_clean(json.dumps(report.json()), str(REPO_ROOT), str(paths.data_root))

    pdf_resp = client.get(f"/api/archived-runs/{archived_id}/postgeneration-report.pdf")
    assert pdf_resp.status_code == 200
    text = _pdf_text(pdf_resp.content)
    _assert_clean(text, str(REPO_ROOT), str(paths.data_root))


# --- Documentation / handoff artifacts -------------------------------------------


@pytest.mark.parametrize("doc_dir", ["portable_validator", "docs"])
def test_handoff_and_docs_have_no_local_paths(doc_dir):
    root = REPO_ROOT / doc_dir
    if not root.is_dir():
        pytest.skip(f"{doc_dir} not present")
    offenders = []
    for path in root.rglob("*.md"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(pattern in text for pattern in _FORBIDDEN_LITERAL_SUBSTRINGS):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"local absolute paths found in: {offenders}"
