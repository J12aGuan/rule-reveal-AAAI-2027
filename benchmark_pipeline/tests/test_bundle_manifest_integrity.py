"""Project-wide bundle integrity guarantees.

Reported defect: 40 manifest.json / contents.json entries in Demo Bundle 02
were corrupted into unresolvable paths such as

    ...__graded<local-path-redacted>hreshold/abstention_threshold.json
    ...__graded<local-path-redacted>est<local-path-redacted>est_evaluation.json

Root cause: rulereveal.path_sanitizer._TEMP_DIR_RE listed a bare ``T``
alternative (intended for macOS $TMPDIR's trailing ``/T/`` component) which,
under re.IGNORECASE, matched the ``/t`` of ANY path -- so ``/threshold`` and
``/test`` were partially redacted. Compounding it, build_bundle_zip passed
ARCHIVE MEMBER PATHS through that filesystem redactor at all, which can only
ever corrupt them.

Both are fixed at source: the regex now requires complete path components,
and archive member paths are never sanitized. These tests keep both fixed
without hard-coding any string replacement.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rulereveal.bundle_common import build_bundle_manifest, build_bundle_zip
from rulereveal.path_sanitizer import REDACTED_PATH_LABEL, PathSanitizer
from rulereveal.server import ServerPaths, create_app
from tests.conftest import REPO_ROOT

RUN_ID = "seed_2099_cfg_8f11d6007bac"

# Anything that must never appear inside a downloadable bundle.
FORBIDDEN_TOKENS = ("/Users/", "/home/", "/workspace/", "/tmp/", "/private/tmp/", REDACTED_PATH_LABEL)

BUNDLE_SEGMENTS = ("core-matrices", "main-results", "robustness", "llm-case-study")


@pytest.fixture(scope="module")
def repo_copy(tmp_path_factory) -> Path:
    """An ISOLATED copy of the repo roots.

    Deliberately not REPO_ROOT: other tests in the suite publish, delete,
    and re-freeze data under the real roots, so a test reading them directly
    passes alone and fails inside a full run purely on ordering. Copying also
    guarantees these tests can never write to the real seed-2099 artifacts.
    """
    root = tmp_path_factory.mktemp("bundle_integrity")
    for rel in (
        Path("data") / "generated",
        Path("matrices"),
        Path("results") / "j6",
        Path("results") / "demo_paper_bundle_analysis",
    ):
        source = REPO_ROOT / rel
        if source.is_dir():
            shutil.copytree(source, root / rel, symlinks=True)
    return root


def _client(root: Path) -> TestClient:
    return TestClient(create_app(ServerPaths(
        data_root=root / "data" / "generated",
        matrices_root=root / "matrices",
        results_root=root / "results" / "j6",
    )))


def _downloadable_zips(root: Path):
    """Every bundle download that currently succeeds, as (label, bytes)."""
    client = _client(root)
    for segment in BUNDLE_SEGMENTS:
        for suffix in ("download", "demo-download"):
            resp = client.get(f"/api/runs/{RUN_ID}/paper-bundles/{segment}/{suffix}")
            if resp.status_code == 200 and resp.content[:2] == b"PK":
                yield f"{segment}/{suffix}", resp.content


# --- The sanitizer bug itself ---------------------------------------------


@pytest.mark.parametrize("path", [
    "results/x__graded/threshold/abstention_threshold.json",
    "results/x__graded/test/test_evaluation.json",
    "calibration/a/thresholds/b/test/test_evaluation.json",
    "subset/matched_deployment/actions.csv",
    "scheduling/candidate/raw_regret.csv",
    "core_matrices/agent_registry.csv",
    "trace/table/theorem/tmp_notes.csv",
])
def test_sanitizer_never_corrupts_a_relative_archive_path(path):
    sanitizer = PathSanitizer(repo_root=REPO_ROOT)
    assert sanitizer.sanitize_text(path) == path


@pytest.mark.parametrize("path", [
    "/tmp/scratch/file.csv",
    "/private/tmp/x.csv",
    "/var/folders/db/abc/T/pytest-of-me/run.csv",
])
def test_sanitizer_still_redacts_real_temp_paths(path):
    sanitizer = PathSanitizer(repo_root=REPO_ROOT)
    assert sanitizer.sanitize_text(path) == REDACTED_PATH_LABEL


def test_sanitizer_still_redacts_home_paths():
    sanitizer = PathSanitizer(repo_root=REPO_ROOT)
    out = sanitizer.sanitize_text("/Users/someone/Desktop/secret/thing.csv")
    assert "/Users/someone" not in out


# --- Archive member paths are never routed through the redactor -----------


def test_build_bundle_zip_never_sanitizes_archive_member_paths():
    """Even with a sanitizer that would mangle everything, member paths in
    manifest.json and contents.json must still resolve to real members."""

    class ManglingSanitizer:
        def sanitize_text(self, text):
            return "MANGLED"

        def sanitize_value(self, value):
            if isinstance(value, str):
                return "MANGLED"
            if isinstance(value, list):
                return [self.sanitize_value(v) for v in value]
            if isinstance(value, dict):
                return {k: self.sanitize_value(v) for k, v in value.items()}
            return value

    contents = [
        ("robustness/threshold/abstention_threshold.json", b"{}"),
        ("robustness/test/test_evaluation.json", b"{}"),
    ]
    file_list = [
        {"path": arc, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
        for arc, data in contents
    ]
    manifest = build_bundle_manifest(
        bundle_type="robustness", bundle_filename="DEMO_ONLY_03_robustness_seed2099.zip",
        run_id=RUN_ID, full_config_hash="h", matrix_bundle_id="b", matrix_bundle_checksums={},
        source_snapshot="c", analysis_implementation_version=3, upstream_ids={}, file_list=file_list,
        data_source="demo_synthetic", final_paper_eligible=False, readiness="ready",
        blocking_reasons=[], artifact_class="demo", official_result=False,
        analysis_complete=True, demo_ready=True, official_ready=False, paper_eligible=False,
    )
    raw = build_bundle_zip(manifest=manifest, contents=contents,
                           readme_lines=["x"], sanitizer=ManglingSanitizer())
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        members = set(zf.namelist())
        written = json.loads(zf.read("manifest.json"))
        included = json.loads(zf.read("contents.json"))["included"]
    for row in written["file_list"]:
        assert row["path"] in members, f"member path was mangled: {row['path']!r}"
    for path in included:
        assert path in members, f"contents.json path was mangled: {path!r}"


# --- Every real downloadable bundle ---------------------------------------


def test_at_least_one_bundle_is_downloadable(repo_copy):
    """Guards the sweeps below from silently passing on an empty set."""
    if not ((repo_copy / "data" / "generated" / "runs" / RUN_ID).is_dir()
            and (repo_copy / "matrices" / RUN_ID).is_dir()):
        pytest.skip(
            "repository development fixtures (frozen run + demo matrix "
            "workspace) not present — lean reviewer package; without them "
            "no bundle can be built offline, so the sweeps below are "
            "vacuous by construction here, not silently"
        )
    assert list(_downloadable_zips(repo_copy)), "no bundle download succeeded; the sweeps below would be vacuous"


def test_every_manifest_path_resolves_and_every_checksum_validates(repo_copy):
    for label, raw in _downloadable_zips(repo_copy):
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            members = set(zf.namelist())
            manifest = json.loads(zf.read("manifest.json"))
            for row in manifest["file_list"]:
                assert row["path"] in members, f"{label}: manifest path does not resolve: {row['path']}"
                data = zf.read(row["path"])
                assert hashlib.sha256(data).hexdigest() == row["sha256"], f"{label}: sha256 mismatch {row['path']}"
                assert len(data) == row["size_bytes"], f"{label}: size mismatch {row['path']}"
            for path in json.loads(zf.read("contents.json"))["included"]:
                assert path in members, f"{label}: contents.json path does not resolve: {path}"


def test_no_bundle_contains_absolute_local_paths_or_redaction_tokens(repo_copy):
    for label, raw in _downloadable_zips(repo_copy):
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for name in zf.namelist():
                assert not name.startswith("/"), f"{label}: absolute member path {name}"
                text = zf.read(name).decode("utf-8", errors="ignore")
                for token in FORBIDDEN_TOKENS:
                    assert token not in text, f"{label}: member {name} leaks {token!r}"


def test_no_manifest_path_contains_a_redaction_token(repo_copy):
    """The precise reported symptom: a redaction token spliced into a path."""
    for label, raw in _downloadable_zips(repo_copy):
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            manifest = json.loads(zf.read("manifest.json"))
            for row in manifest["file_list"]:
                assert REDACTED_PATH_LABEL not in row["path"], f"{label}: corrupted manifest path {row['path']}"
