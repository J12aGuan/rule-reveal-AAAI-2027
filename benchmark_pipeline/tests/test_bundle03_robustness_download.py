"""Regression tests for Demo Bundle 03 (robustness) build -> readiness ->
download, and the project-wide rule that no bundle endpoint can ever produce
a zero-byte "deliverable".

Reported defect: a downloaded DEMO_ONLY_03_robustness_seed2099.zip was
exactly 0 bytes (sha256 e3b0c442...98b7852b855, the empty-input digest) and
was not a ZIP.

Root cause is NOT the server: when Bundle 03's analyses have not been built,
the demo-download endpoint answers HTTP 409 with a JSON body naming every
missing analysis -- never an empty body. The 0-byte file was written on the
CLIENT, by a download that reached the URL through top-level NAVIGATION
(`window.location.href`) instead of fetch: the browser saved the error
response's empty body to disk under the bundle's filename. That navigation
download is fixed in static/dashboard.html (see
tests/test_dashboard_download_no_navigation.py), which now surfaces the
409 and its reasons and writes nothing.

These tests lock down both halves:
  * the server never emits an empty/short body for any bundle download, on
    the ready path, the incomplete path, or the file-vanished path;
  * a ready Bundle 03 produces a valid, nonempty ZIP whose manifest paths
    all resolve and whose checksums all validate.

Per the Source of Truth (Section 10) Bundle 03 carries the deployment-bank
bootstrap, cross-regime, exact-solver, theorem-construction, and claim-audit
components; per Section 12 every Demo artifact stays demo_synthetic and
not paper eligible.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rulereveal.bundle_readiness import BUNDLE_DEPENDENCIES, demo_depends_on
from rulereveal.robustness_bundle import ROBUSTNESS_ARTIFACT_REQUIREMENTS, ROBUSTNESS_DEMO_FILES
from rulereveal.source_snapshot import source_snapshot
from rulereveal.server import ServerPaths, create_app
from tests.conftest import REPO_ROOT

RUN_ID = "seed_2099_cfg_8f11d6007bac"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

def _demo_robustness_analysis_present() -> bool:
    # The robustness analysis root holds hash-named DEMO analyses and an
    # "official" subdir for the official track; these tests exercise the
    # demo track only, so an official-only build must keep them skipped.
    root = REPO_ROOT / "results" / "demo_paper_bundle_analysis" / RUN_ID / "robustness"
    return root.is_dir() and any(p.is_dir() and p.name != "official" for p in root.iterdir())


pytestmark = pytest.mark.skipif(
    not _demo_robustness_analysis_present(),
    reason="built Demo robustness analysis not present in this checkout",
)


def _client(root: Path) -> TestClient:
    return TestClient(create_app(ServerPaths(
        data_root=root / "data" / "generated",
        matrices_root=root / "matrices",
        results_root=root / "results" / "j6",
    )))


def _demo_robustness_analysis_dir(analysis_root: Path) -> Path:
    """The DEMO-track robustness analysis directory under
    results/demo_paper_bundle_analysis/<run_id>/robustness/ -- named by the
    Demo Core matrix bundle id (see rulereveal.server._robustness_demo_dir).
    Never the sibling "official" track directory (rulereveal.server.
    _robustness_official_dir), which this whole file is not about and which
    may or may not be present depending on whether an Official build has
    ever completed in the copied repo state.
    """
    return next(d for d in analysis_root.iterdir() if d.name != "official")


@pytest.fixture(scope="module")
def built_root(tmp_path_factory) -> Path:
    """An ISOLATED copy of the repo roots, including the built Demo
    robustness analysis.

    Deliberately not REPO_ROOT: other tests in the suite publish, delete,
    and re-freeze data under the real roots, so a test that reads them
    directly passes alone and fails inside a full run purely on ordering.
    Copying also guarantees these tests can never write to the real
    seed-2099 artifacts.
    """
    root = tmp_path_factory.mktemp("bundle03_built")
    for rel in (
        Path("data") / "generated",
        Path("matrices"),
        Path("results") / "j6",
        Path("results") / "demo_paper_bundle_analysis",
    ):
        shutil.copytree(REPO_ROOT / rel, root / rel, symlinks=True)
    return root


@pytest.fixture()
def unbuilt_root(tmp_path) -> Path:
    """A copy of the repo roots with the Demo robustness analysis absent, so
    Bundle 03 is genuinely incomplete. Never touches the real repo."""
    for rel in (Path("data") / "generated", Path("matrices"), Path("results") / "j6"):
        shutil.copytree(REPO_ROOT / rel, tmp_path / rel, symlinks=True)
    return tmp_path


# --- The ready path: a real, valid, nonempty ZIP ---------------------------


def test_ready_bundle03_downloads_a_valid_nonempty_zip(built_root):
    resp = _client(built_root).get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    assert resp.status_code == 200
    assert len(resp.content) > 0, "a ready bundle must never download as zero bytes"
    assert hashlib.sha256(resp.content).hexdigest() != EMPTY_SHA256
    assert resp.content[:2] == b"PK", "must be a real ZIP, not an error body"
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        assert zf.testzip() is None, "central directory must be valid"
        assert len(zf.namelist()) > 0


def test_bundle03_manifest_paths_all_resolve_and_checksums_validate(built_root):
    resp = _client(built_root).get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        members = set(zf.namelist())
        assert manifest["file_list"], "manifest must list its packaged files"
        for row in manifest["file_list"]:
            assert row["path"] in members, f"manifest path does not resolve to a member: {row['path']}"
            data = zf.read(row["path"])
            assert hashlib.sha256(data).hexdigest() == row["sha256"], f"sha256 mismatch for {row['path']}"
            assert len(data) == row["size_bytes"], f"size mismatch for {row['path']}"
        contents = json.loads(zf.read("contents.json"))
        for path in contents["included"]:
            assert path in members, f"contents.json path does not resolve to a member: {path}"


def test_bundle03_carries_the_frozen_identity_and_demo_labels(built_root):
    resp = _client(built_root).get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["run_id"] == RUN_ID
    # Source of Truth Section 12: Demo output is never paper evidence.
    assert manifest["artifact_class"] == "demo"
    assert manifest["official_result"] is False
    assert manifest["final_paper_eligible"] is False
    assert manifest["data_source"] == "demo_synthetic"
    assert manifest["matrix_bundle_id"], "must bind to the exact Demo Core bundle id"
    # The anonymous source-tree checksum must be recorded, and no manifest
    # may carry the legacy code_commit key (a publicly resolvable
    # repository commit id).
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["source_snapshot"]), "must record the source-snapshot field"
    assert manifest["source_snapshot"] == source_snapshot()
    assert "code_commit" not in manifest


def test_bundle03_contains_every_required_robustness_component(built_root):
    """Source of Truth Section 10's full component list for
    03_robustness_seed2099.zip."""
    resp = _client(built_root).get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        members = set(zf.namelist())
    for required in ROBUSTNESS_DEMO_FILES:
        assert required in members, f"Bundle 03 is missing required component file {required}"


def test_bundle03_runtime_and_memory_are_measured_and_documented(built_root):
    """Section 10 requires runtime AND memory, with the measurement method
    and scope stated rather than implied."""
    resp = _client(built_root).get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        payload = json.loads(zf.read("runtime_memory_demo.json"))
    assert isinstance(payload["total_runtime_seconds"], (int, float))
    assert payload["total_runtime_seconds"] > 0, "runtime must be a real measurement, never a placeholder"
    assert isinstance(payload["peak_memory_bytes"], int)
    assert payload["peak_memory_bytes"] > 0, "memory must be a real measurement, never a placeholder"
    measurement = payload["measurement"]
    for field in ("runtime_method", "runtime_scope", "memory_method", "memory_scope"):
        assert measurement.get(field), f"runtime/memory must document {field}"
    assert payload["component_runtime_seconds"], "per-component runtimes must be recorded"


def test_bundle03_packages_the_remaining_baselines_bound_to_frozen_identity(built_root):
    """Section 10's 'remaining baselines': K-center, facility location and
    max-regret, comparable against RuleReveal on the same objective."""
    resp = _client(built_root).get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        payload = json.loads(zf.read("remaining_baselines_demo.json"))
        manifest = json.loads(zf.read("manifest.json"))

    methods = {row["method"] for row in payload["baselines"]}
    assert {"kcenter_menu_diversity", "facility_location_coreset", "max_average_regret"} <= methods, methods

    for row in payload["baselines"]:
        assert row["selected_menu_ids"], f"{row['method']} recorded no selected menus"
        assert isinstance(row["objective_normalized_weighted_coverage"], float)
        assert isinstance(row["runtime_seconds"], (int, float))
        assert row["stopping_reason"], f"{row['method']} recorded no stopping information"
        assert "objective_difference" in row["comparison_vs_rulereveal"]

    assert payload["rulereveal_reference"]["selected_menu_ids"], "no RuleReveal reference to compare against"
    # Bound to the same frozen identity as the bundle itself.
    assert payload["run_id"] == RUN_ID
    assert payload["matrix_bundle_id"] == manifest["matrix_bundle_id"]
    assert payload["full_config_hash"] == manifest["full_config_hash"]


def test_every_robustness_artifact_binds_the_frozen_identity(built_root):
    resp = _client(built_root).get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        for filename in ROBUSTNESS_ARTIFACT_REQUIREMENTS:
            payload = json.loads(zf.read(filename))
            if isinstance(payload, list):
                continue
            assert payload.get("run_id") == RUN_ID, f"{filename} is not bound to the run"
            assert payload.get("matrix_bundle_id") == manifest["matrix_bundle_id"], f"{filename} binds the wrong Core bundle"
            assert payload.get("full_config_hash") == manifest["full_config_hash"], f"{filename} binds the wrong config hash"


def test_cross_regime_artifact_is_persisted_and_manifested(built_root):
    """Item 3 of the repair request: the cross-regime readiness component
    must correspond to a real persisted artifact, not an implied one."""
    resp = _client(built_root).get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        entries = [r for r in manifest["file_list"] if r["path"] == "cross_regime_demo.json"]
        assert entries, "cross-regime has a readiness component but no manifest entry"
        entry = entries[0]
        data = zf.read(entry["path"])
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        payload = json.loads(data)
    for field in ("matched_suite_under_matched_weights", "matched_suite_under_shifted_weights",
                  "shifted_suite_under_shifted_weights", "shifted_suite_under_matched_weights"):
        assert payload.get(field), f"cross-regime artifact is missing {field}"


# --- Readiness cannot be reached with a component absent or truncated -----


@pytest.mark.parametrize("filename", sorted(ROBUSTNESS_ARTIFACT_REQUIREMENTS))
def test_bundle03_cannot_be_ready_without_each_required_artifact(built_root, tmp_path, filename):
    """Removing ANY required artifact must drop readiness and refuse the
    download -- five completed build categories are not a licence to ship."""
    root = tmp_path / "case"
    for rel in (Path("data") / "generated", Path("matrices"), Path("results") / "j6",
                Path("results") / "demo_paper_bundle_analysis"):
        shutil.copytree(built_root / rel, root / rel, symlinks=True)
    analysis_dir = _demo_robustness_analysis_dir(root / "results" / "demo_paper_bundle_analysis" / RUN_ID / "robustness")
    (analysis_dir / filename).unlink()

    client = _client(root)
    body = client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-readiness").json()
    assert body["readiness"] == "incomplete", f"removing {filename} still reported {body['readiness']}"
    assert any(filename in m for m in body["missing_components"]), body["missing_components"]
    assert client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download").status_code == 409


@pytest.mark.parametrize("filename,field", [
    ("runtime_memory_demo.json", "peak_memory_bytes"),
    ("runtime_memory_demo.json", "total_runtime_seconds"),
    ("remaining_baselines_demo.json", "baselines"),
    ("bootstrap_demo_summary.json", "menu_selection_frequency"),
    ("bootstrap_demo_summary.json", "objective_stability"),
    ("bootstrap_demo_summary.json", "max_pairwise_distance_error"),
    ("cross_regime_demo.json", "shifted_suite_under_matched_weights"),
])
def test_bundle03_cannot_be_ready_with_a_truncated_artifact(built_root, tmp_path, filename, field):
    """A present-but-incomplete artifact must fail exactly like a missing
    one -- in particular Bundle 03 can never be ready without memory
    results or the remaining baselines."""
    root = tmp_path / "case"
    for rel in (Path("data") / "generated", Path("matrices"), Path("results") / "j6",
                Path("results") / "demo_paper_bundle_analysis"):
        shutil.copytree(built_root / rel, root / rel, symlinks=True)
    analysis_dir = _demo_robustness_analysis_dir(root / "results" / "demo_paper_bundle_analysis" / RUN_ID / "robustness")
    path = analysis_dir / filename
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = None
    path.write_text(json.dumps(payload), encoding="utf-8")

    client = _client(root)
    body = client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-readiness").json()
    assert body["readiness"] == "incomplete", f"nulling {filename}:{field} still reported {body['readiness']}"
    assert any(field in m for m in body["missing_components"]), body["missing_components"]
    assert client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download").status_code == 409


# --- The incomplete path: refuse loudly, never a zero-byte file ------------


def test_incomplete_bundle03_refuses_with_reasons_and_never_zero_bytes(unbuilt_root):
    client = _client(unbuilt_root)
    readiness = client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-readiness").json()
    assert readiness["readiness"] == "incomplete"
    assert readiness["missing_components"], "an incomplete bundle must name what is missing"

    resp = client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    assert resp.status_code == 409, "an incomplete bundle must refuse, not serve a placeholder"
    assert len(resp.content) > 0, "the refusal must carry a body, never zero bytes"
    assert hashlib.sha256(resp.content).hexdigest() != EMPTY_SHA256
    assert resp.content[:2] != b"PK", "a refusal must not masquerade as a ZIP"
    detail = resp.json()["detail"]
    assert detail["missing_components"], "the refusal must list the missing analyses"


@pytest.mark.parametrize("segment", ["core-matrices", "main-results", "robustness", "llm-case-study"])
def test_no_bundle_download_ever_returns_an_empty_body(unbuilt_root, segment):
    """Whatever a bundle download answers -- 200, 409, 501 -- it is never an
    empty body, because a navigating browser would write that to disk as a
    0-byte file named like a real deliverable."""
    client = _client(unbuilt_root)
    for suffix in ("download", "demo-download"):
        resp = client.get(f"/api/runs/{RUN_ID}/paper-bundles/{segment}/{suffix}")
        assert len(resp.content) > 0, (
            f"{segment}/{suffix} returned an empty body (HTTP {resp.status_code}) -- "
            "this is exactly what becomes a 0-byte downloaded 'bundle'"
        )
        if resp.status_code == 200:
            assert resp.content[:2] == b"PK"
            assert hashlib.sha256(resp.content).hexdigest() != EMPTY_SHA256


def test_vanished_bundle_file_is_refused_cleanly_never_a_zero_byte_zip(built_root, tmp_path):
    """A component file that disappears after a build must flip the bundle
    back to incomplete and be refused with reasons -- never served as a
    truncated or empty ZIP."""
    for rel in (Path("data") / "generated", Path("matrices"), Path("results") / "j6"):
        shutil.copytree(REPO_ROOT / rel, tmp_path / rel, symlinks=True)
    analysis_rel = Path("results") / "demo_paper_bundle_analysis"
    shutil.copytree(REPO_ROOT / analysis_rel, tmp_path / analysis_rel, symlinks=True)

    client = _client(tmp_path)
    assert client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-readiness").json()["readiness"] == "ready"

    robustness_dir = _demo_robustness_analysis_dir(tmp_path / analysis_rel / RUN_ID / "robustness")
    (robustness_dir / "cross_regime_demo.json").unlink()

    # The readiness gate notices first, which is the desired ordering.
    assert client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-readiness").json()["readiness"] == "incomplete"
    resp = client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download")
    assert resp.status_code == 409
    assert len(resp.content) > 0
    assert resp.content[:2] != b"PK"
    assert resp.json()["detail"]["missing_components"]


def test_read_bundle_files_names_the_missing_file_it_refuses_on(tmp_path):
    """Contract behind the download endpoints' last-line defence: a missing
    source file raises FileNotFoundError naming the archive member, so the
    server can turn it into a reasoned 409 rather than an unhandled error
    with an empty body."""
    from rulereveal.bundle_common import BundleFile, read_bundle_files

    present = tmp_path / "present.json"
    present.write_text("{}", encoding="utf-8")
    files = [
        BundleFile("present.json", present),
        BundleFile("robustness/cross_regime_demo.json", tmp_path / "gone.json"),
    ]
    with pytest.raises(FileNotFoundError) as exc:
        read_bundle_files(files)
    assert "robustness/cross_regime_demo.json" in str(exc.value)


# --- Demo cards must not state an Official-only gate ----------------------


def test_demo_dependencies_never_claim_external_sourcing():
    """External sourcing gates the Official track only; the Demo track
    accepts any structurally valid published Demo Core bundle."""
    for bundle_type in BUNDLE_DEPENDENCIES:
        for dep in demo_depends_on(bundle_type):
            assert "externally-sourced" not in dep, (
                f"Demo dependency for {bundle_type} states an Official-only gate: {dep!r}"
            )


def test_demo_robustness_readiness_uses_demo_core_language(built_root):
    body = _client(built_root).get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-readiness").json()
    joined = " ".join(body["required_inputs"])
    assert "externally-sourced" not in joined
    assert "Demo Core matrices" in joined


def test_official_dependencies_still_require_external_sourcing():
    """The Demo rewording must not weaken the Official gate."""
    assert "valid, externally-sourced core matrices" in BUNDLE_DEPENDENCIES["robustness"]["depends_on"]
    assert "valid, externally-sourced core matrices" in BUNDLE_DEPENDENCIES["main_results"]["depends_on"]
