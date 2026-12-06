"""Run-scoped artifact workflow: Seed persist-then-serve, official Input
resolution/ingestion, Output persist-then-serve, demo isolation, and the
agent_runner producer entry point (with mocked producers only -- no
scientific execution, no agents, no APIs)."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rulereveal.artifact_store import (
    GENERATED_CORE_FILENAME,
    SEED_PACKAGE_FILENAME,
    ArtifactStore,
    NotALiveStoreError,
    sha256_bytes,
    sha256_file,
)
from rulereveal.bundle_common import BUNDLE_FILENAMES
from rulereveal.official_artifacts import official_input_report
from rulereveal.server import ServerPaths, create_app
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from rulereveal.demo_matrices import generate_demo_matrices
from tests.test_server import menu_run_dir  # noqa: F401  (module-scoped fixture reuse)

PRODUCE_INPUTS_PATH = REPO_ROOT.parent / "agent_runner" / "produce_inputs.py"

IDENTITY_PATTERN = re.compile(
    r"@[a-z-]+\.edu|github\.com|/Users/|/home/|C:\\\\Users|code_commit",
    re.IGNORECASE,
)


@pytest.fixture()
def env(tmp_path, menu_run_dir):  # noqa: F811
    artifact_root = tmp_path / "reference_artifacts"
    data_root = menu_run_dir.parent.parent
    matrices_root = tmp_path / "matrices"
    results_root = tmp_path / "results"
    paths = ServerPaths(
        data_root=data_root, matrices_root=matrices_root, results_root=results_root,
        previews_root=None, subset_config_path=SUBSET_CONFIG_PATH, scheduling_config_path=SCHEDULING_CONFIG_PATH,
        artifact_root=artifact_root,
    )
    client = TestClient(create_app(paths))
    return client, menu_run_dir.name, paths, ArtifactStore(artifact_root)


def _toy_bundle_zip_bytes(menu_run_dir: Path, tmp_path: Path, *, variant: str = "a") -> bytes:  # noqa: F811
    # Contract-valid demo matrices (real feasible actions/regret), relabeled
    # external in the manifest exactly the way genuinely externally-sourced
    # bundles are labeled; `variant` makes two byte-different valid bundles.
    src = tmp_path / f"bundle_src_{variant}" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, src)
    manifest_path = src / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["data_source"] = "external"
    if manifest.get("data_source_by_split"):
        manifest["data_source_by_split"] = {k: "external" for k in manifest["data_source_by_split"]}
    manifest["bundle_variant"] = variant
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                zf.write(p, str(p.relative_to(src)))
    return buffer.getvalue()


# --- Seed: persist before download, stored == downloaded ---------------------


def test_seed_download_persists_first_then_serves_stored_bytes(env):
    client, run_id, paths, store = env
    resp = client.get(f"/api/runs/{run_id}/seed-package")
    assert resp.status_code == 200
    stored = store.resolve("Seed", run_id, SEED_PACKAGE_FILENAME)
    assert resp.content == stored.read_bytes()
    assert resp.headers["X-Artifact-SHA256"] == sha256_file(stored)
    assert resp.headers["X-Artifact-Stored"] == "published"


def test_second_seed_download_reuses_stored_artifact_without_rebuilding(env):
    client, run_id, paths, store = env
    first = client.get(f"/api/runs/{run_id}/seed-package")
    second = client.get(f"/api/runs/{run_id}/seed-package")
    # A rebuild would re-render the PDF (time-stamped) and change bytes; the
    # stored artifact makes downloads byte-stable.
    assert first.content == second.content
    assert second.headers["X-Artifact-Stored"] == "reused"


def test_seed_package_contains_manifest_and_all_bank_files(env):
    client, run_id, paths, store = env
    client.get(f"/api/runs/{run_id}/seed-package")
    with zipfile.ZipFile(store.resolve("Seed", run_id, SEED_PACKAGE_FILENAME)) as zf:
        names = set(zf.namelist())
    manifest = json.loads((paths.data_root / "runs" / run_id / "manifest.json").read_text())
    assert f"{run_id}/manifest.json" in names
    assert f"{run_id}/postgeneration_validation.pdf" in names
    for domain_banks in manifest["banks"].values():
        for bank_entry in domain_banks.values():
            for rel in bank_entry["files"].values():
                assert f"{run_id}/{rel}" in names


def test_cli_persist_seed_uses_same_core_and_is_idempotent(env, tmp_path):
    import subprocess
    import sys

    client, run_id, paths, store = env
    script = REPO_ROOT / "scripts" / "persist_seed_package.py"
    cmd = [sys.executable, str(script), "--run-id", run_id,
           "--data-root", str(paths.data_root), "--artifact-root", str(store.root)]
    first = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    assert first.returncode == 0, first.stderr
    assert "published new" in first.stdout
    second = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    assert second.returncode == 0, second.stderr
    assert "reused existing" in second.stdout
    # And the dashboard download now serves those exact stored bytes.
    resp = client.get(f"/api/runs/{run_id}/seed-package")
    assert resp.headers["X-Artifact-Stored"] == "reused"
    assert resp.content == store.resolve("Seed", run_id, SEED_PACKAGE_FILENAME).read_bytes()


# --- official Input store: upload persistence, readiness, ingestion ----------


def _stage_and_publish_core(client, run_id, zip_bytes):
    staged = client.post(
        f"/api/runs/{run_id}/matrix-upload/stage",
        files={"file": ("bundle.zip", zip_bytes, "application/zip")},
    )
    assert staged.status_code == 200, staged.text
    result = staged.json()
    publish = client.post(
        f"/api/runs/{run_id}/matrix-upload/publish",
        json={"staging_id": result["staging_id"], "confirm": True},
    )
    return result, publish


def test_external_publish_persists_exact_uploaded_bytes_to_input_store_only(env, tmp_path, menu_run_dir):  # noqa: F811
    client, run_id, paths, store = env
    zip_bytes = _toy_bundle_zip_bytes(menu_run_dir, tmp_path)
    result, publish = _stage_and_publish_core(client, run_id, zip_bytes)
    assert publish.status_code == 200, publish.text
    body = publish.json()
    assert body["track"] == "external"
    assert body["published_to"] == "artifact_store"
    stored = store.resolve("Generated_Input", run_id, GENERATED_CORE_FILENAME)
    assert stored.read_bytes() == zip_bytes  # verbatim archive bytes, never a re-zip
    # No persistent legacy slot is created for official data -- the live
    # store is the sole authoritative Input.
    assert not (paths.matrices_root / "_alt").exists()
    assert not (paths.matrices_root / run_id).exists()


def test_conflicting_second_upload_fails_closed_before_touching_slot(env, tmp_path, menu_run_dir):  # noqa: F811
    client, run_id, paths, store = env
    first_zip = _toy_bundle_zip_bytes(menu_run_dir, tmp_path, variant="a")
    _, publish = _stage_and_publish_core(client, run_id, first_zip)
    assert publish.status_code == 200, publish.text
    assert publish.json()["track"] == "external"
    second_zip = _toy_bundle_zip_bytes(menu_run_dir, tmp_path, variant="b")
    assert second_zip != first_zip
    _, second_publish = _stage_and_publish_core(client, run_id, second_zip)
    assert second_publish.status_code == 409
    assert store.resolve("Generated_Input", run_id, GENERATED_CORE_FILENAME).read_bytes() == first_zip


def test_official_inputs_readiness_reports_missing_and_present(env, tmp_path, menu_run_dir):  # noqa: F811
    client, run_id, paths, store = env
    resp = client.get(f"/api/runs/{run_id}/official-inputs/readiness")
    assert resp.status_code == 200
    report = resp.json()
    assert report["missing"] == ["core_matrices", "deployed_algorithm", "llm_collection", "llm_derived"]
    assert report["core_track_ready"] is False
    store.publish_bytes("Generated_Input", run_id, GENERATED_CORE_FILENAME, _toy_bundle_zip_bytes(menu_run_dir, tmp_path))
    report = client.get(f"/api/runs/{run_id}/official-inputs/readiness").json()
    assert report["components"]["core_matrices"]["status"] == "present"
    assert "llm_derived" in report["missing"] and "llm_collection" in report["missing"]


def test_missing_llm_input_does_not_block_core_track(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    run_id = "seed_2099_cfg_8f11d6007bac"
    store.publish_bytes("Generated_Input", run_id, "01_core_matrices.zip", b"core")
    store.publish_bytes("Generated_Input", run_id, "03_deployed_algorithm.zip", b"deployed")
    report = official_input_report(store, run_id, full_config_hash=None)
    assert report["core_track_ready"] is True
    assert report["llm_ready"] is False
    assert report["missing"] == ["llm_collection", "llm_derived"]


def test_run_mismatched_bundle_is_reported_as_conflicting_never_mixed(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    run_id = "seed_2099_cfg_8f11d6007bac"
    wrong = io.BytesIO()
    with zipfile.ZipFile(wrong, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"run_id": "seed_2027_cfg_5ac45b3b7888"}))
    store.publish_bytes("Generated_Input", run_id, "04_llm_derived.zip", wrong.getvalue())
    report = official_input_report(store, run_id, full_config_hash=None)
    entry = report["components"]["llm_derived"]
    assert entry["status"] == "conflicting"
    assert "never mixed" in entry["problem"]


def test_official_generation_consumes_live_input_with_no_ingest_step(env, tmp_path, menu_run_dir):  # noqa: F811
    """publish Input archive -> official readiness/manifest/download consume
    it automatically through the temporary workspace. There is no ingestion
    endpoint and no persistent extraction anywhere in the project tree."""
    client, run_id, paths, store = env
    zip_bytes = _toy_bundle_zip_bytes(menu_run_dir, tmp_path)
    store.publish_bytes("Generated_Input", run_id, GENERATED_CORE_FILENAME, zip_bytes)

    ingest = client.post(f"/api/runs/{run_id}/official-inputs/ingest")
    assert ingest.status_code in (404, 405)  # the ingest endpoint no longer exists

    readiness = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/readiness")
    assert readiness.status_code == 200, readiness.text
    body = readiness.json()
    assert body["readiness"] == "ready" and body["official_ready"] and body["paper_eligible"]

    download = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download")
    assert download.status_code == 200, download.text
    stored_output = store.resolve("Output", run_id, BUNDLE_FILENAMES["core_matrices"])
    assert download.content == stored_output.read_bytes()

    # No legacy official directory was materialized anywhere in the project.
    assert not (paths.matrices_root / "_alt").exists()
    assert not (paths.matrices_root / run_id).exists()
    second = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download")
    assert second.headers["X-Artifact-Stored"] == "stored"  # stored-first read, no rebuild


def test_server_paths_reject_unmarked_nonempty_artifact_root(tmp_path):
    archive = tmp_path / "some_existing_archive"
    archive.mkdir()
    (archive / "data.csv").write_text("x\n")
    paths = ServerPaths(
        data_root=tmp_path / "data", matrices_root=tmp_path / "matrices",
        results_root=tmp_path / "results", artifact_root=archive,
    )
    with pytest.raises(NotALiveStoreError):
        _ = paths.artifact_store


# --- official Output downloads: reads over persisted artifacts ---------------


def test_official_download_serves_stored_bytes_without_regeneration(env):
    client, run_id, paths, store = env
    canned = b"PK\x05\x06" + b"\x00" * 18  # minimal empty zip
    store.publish_bytes("Output", run_id, BUNDLE_FILENAMES["core_matrices"], canned)
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download")
    # The run has no published official matrices, so a rebuild would 409/422;
    # serving the stored artifact proves download is a pure read.
    assert resp.status_code == 200
    assert resp.content == canned
    assert resp.headers["X-Artifact-Stored"] == "stored"
    assert resp.headers["X-Artifact-SHA256"] == sha256_bytes(canned)


def test_official_download_without_stored_artifact_still_gates_on_readiness(env):
    client, run_id, paths, store = env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download")
    assert resp.status_code in (409, 422)  # not ready, nothing stored, nothing published
    assert store.try_resolve("Output", run_id, BUNDLE_FILENAMES["core_matrices"]) is None


# --- temporary official-input workspace --------------------------------------


def _publish_minimal_input(store, run_id, filename, members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    store.publish_bytes("Generated_Input", run_id, filename, buffer.getvalue())


def test_workspace_extracts_into_unique_temp_dir_and_close_removes_it(tmp_path):
    import tempfile

    from rulereveal.official_artifacts import official_input_workspace

    store = ArtifactStore(tmp_path / "store")
    run_id = "seed_2099_cfg_8f11d6007bac"
    _publish_minimal_input(store, run_id, GENERATED_CORE_FILENAME,
                           {"manifest.json": json.dumps({"run_id": run_id}), "reference_agents.csv": "agent_id\nA\n"})
    with official_input_workspace(store) as workspace:
        extracted = workspace.materialized_dir("core_matrices", run_id)
        assert extracted is not None and (extracted / "reference_agents.csv").is_file()
        # Unique temp space -- never the store, never the repo tree.
        assert str(extracted).startswith(tempfile.gettempdir())
        assert not str(extracted).startswith(str(store.root))
        assert not str(extracted).startswith(str(REPO_ROOT))
        # The stored archive itself is untouched by materialization.
        assert store.resolve("Generated_Input", run_id, GENERATED_CORE_FILENAME).is_file()
        kept = extracted
    assert not kept.exists()  # removed on success


def test_workspace_removes_temp_dir_after_exceptions(tmp_path):
    from rulereveal.official_artifacts import OfficialInputError, official_input_workspace

    store = ArtifactStore(tmp_path / "store")
    run_id = "seed_2099_cfg_8f11d6007bac"
    _publish_minimal_input(store, run_id, GENERATED_CORE_FILENAME,
                           {"manifest.json": json.dumps({"run_id": "seed_2027_cfg_5ac45b3b7888"})})
    roots = []
    with pytest.raises(OfficialInputError, match="never mixed"):
        with official_input_workspace(store) as workspace:
            roots.append(workspace)
            workspace.materialized_dir("core_matrices", run_id)
    assert roots[0]._tmp_root is None or not roots[0]._tmp_root.exists()


@pytest.mark.parametrize("bad_member", ["../escape.csv", "/absolute.csv", "a/../../b.csv", "c:\\windows.csv"])
def test_workspace_rejects_unsafe_archive_members(tmp_path, bad_member):
    from rulereveal.official_artifacts import OfficialInputError, official_input_workspace

    store = ArtifactStore(tmp_path / "store")
    run_id = "seed_2099_cfg_8f11d6007bac"
    _publish_minimal_input(store, run_id, GENERATED_CORE_FILENAME, {bad_member: "evil"})
    with official_input_workspace(store) as workspace:
        with pytest.raises(OfficialInputError):
            workspace.materialized_dir("core_matrices", run_id)
        # Nothing half-extracted survives the rejection.
        if workspace._tmp_root is not None:
            leftovers = [p for p in workspace._tmp_root.rglob("*") if p.is_file()]
            assert leftovers == []


def test_workspace_config_hash_mismatch_is_rejected(tmp_path):
    from rulereveal.official_artifacts import OfficialInputError, official_input_workspace

    store = ArtifactStore(tmp_path / "store")
    run_id = "seed_2099_cfg_8f11d6007bac"
    _publish_minimal_input(store, run_id, GENERATED_CORE_FILENAME,
                           {"manifest.json": json.dumps({"run_id": run_id, "full_config_hash": "a" * 64})})
    with official_input_workspace(store) as workspace:
        with pytest.raises(OfficialInputError, match="full_config_hash"):
            workspace.materialized_dir("core_matrices", run_id, full_config_hash="b" * 64)


# --- demo separation ---------------------------------------------------------


def test_demo_downloads_never_touch_the_official_store(env, tmp_path, menu_run_dir):  # noqa: F811
    client, run_id, paths, store = env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-readiness")
    assert resp.status_code == 200
    demo_download = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-download")
    assert demo_download.status_code in (200, 404, 409, 422)  # demo path behaves as before
    for category in ("Seed", "Generated_Input", "Collected_Input", "Output"):
        assert store.list_run(category, run_id) == []


# --- agent_runner producer entry point (mocked producers only) ---------------


def _load_produce_inputs():
    import sys

    spec = importlib.util.spec_from_file_location("agent_produce_inputs", PRODUCE_INPUTS_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_fake_seed(store: ArtifactStore, run_id: str) -> None:
    rel = "candidate/subset/menus.csv"
    manifest = {
        "run_id": run_id,
        "full_config_hash": "f" * 64,
        "banks": {"subset": {"candidate": {"files": {"menus_csv": rel}}}},
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(f"{run_id}/manifest.json", json.dumps(manifest))
        zf.writestr(f"{run_id}/{rel}", "menu_id\nM1\n")
    store.publish_bytes("Seed", run_id, SEED_PACKAGE_FILENAME, buffer.getvalue())


def _fake_producers(module):
    def fake_core(seed_run_dir, out_dir):
        for member in module.CORE_REQUIRED_MEMBERS:
            path = out_dir / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("agent_id,M1\nA,subset:EMPTY\n")

    def fake_deployed(seed_run_dir, out_dir):
        for member in module.DEPLOYED_REQUIRED_MEMBERS:
            path = out_dir / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("algorithm_agent_id,M1\nALG,subset:EMPTY\n")

    return {"core": fake_core, "deployed": fake_deployed}


def test_produce_inputs_resolves_run_scoped_seed_and_publishes_to_matching_input(tmp_path):
    module = _load_produce_inputs()
    run_id = "seed_2099_cfg_8f11d6007bac"
    store = ArtifactStore(tmp_path / "store")
    _make_fake_seed(store, run_id)
    results = module.produce(run_id, ["core", "deployed"], tmp_path / "store", tmp_path / "staging",
                             producers=_fake_producers(module))
    for component, filename in [("core", "01_core_matrices.zip"), ("deployed", "03_deployed_algorithm.zip")]:
        stored = store.resolve("Generated_Input", run_id, filename)
        assert Path(results[component]["path"]) == stored
        assert not results[component]["reused"]
        with zipfile.ZipFile(stored) as zf:
            manifest = json.loads(zf.read("manifest.json"))
        assert manifest["run_id"] == run_id
        assert manifest["full_config_hash"] == "f" * 64


def test_produce_inputs_is_idempotent_and_conflicts_on_different_bytes(tmp_path):
    module = _load_produce_inputs()
    run_id = "seed_2099_cfg_8f11d6007bac"
    store = ArtifactStore(tmp_path / "store")
    _make_fake_seed(store, run_id)
    producers = _fake_producers(module)
    first = module.produce(run_id, ["core"], tmp_path / "store", tmp_path / "staging", producers=producers)
    second = module.produce(run_id, ["core"], tmp_path / "store", tmp_path / "staging2", producers=producers)
    assert not first["core"]["reused"] and second["core"]["reused"]
    assert first["core"]["sha256"] == second["core"]["sha256"]

    def different_core(seed_run_dir, out_dir):
        for member in module.CORE_REQUIRED_MEMBERS:
            path = out_dir / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("agent_id,M1\nA,subset:I01\n")

    with pytest.raises(Exception) as exc_info:
        module.produce(run_id, ["core"], tmp_path / "store", tmp_path / "staging3",
                       producers={"core": different_core})
    assert "conflict" in str(exc_info.value).lower()


def test_produce_inputs_rejects_seed_from_a_different_run(tmp_path):
    module = _load_produce_inputs()
    store = ArtifactStore(tmp_path / "store")
    _make_fake_seed(store, "seed_2027_cfg_5ac45b3b7888")
    with pytest.raises(module.ArtifactMissingError if hasattr(module, "ArtifactMissingError") else Exception):
        module.produce("seed_2099_cfg_8f11d6007bac", ["core"], tmp_path / "store", tmp_path / "staging",
                       producers=_fake_producers(module))


def test_new_manifests_are_anonymous_and_deterministic(tmp_path):
    module = _load_produce_inputs()
    run_id = "seed_2099_cfg_8f11d6007bac"
    store = ArtifactStore(tmp_path / "store")
    _make_fake_seed(store, run_id)
    module.produce(run_id, ["core"], tmp_path / "store", tmp_path / "staging", producers=_fake_producers(module))
    stored = store.resolve("Generated_Input", run_id, "01_core_matrices.zip")
    with zipfile.ZipFile(stored) as zf:
        manifest_text = zf.read("manifest.json").decode("utf-8")
    assert not IDENTITY_PATTERN.search(manifest_text), manifest_text
    manifest = json.loads(manifest_text)
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["source_snapshot"])  # source-tree checksum, not a commit hash
    # Real externally-produced populations must declare the literal
    # data_source the benchmark's paper-eligibility gates check, and the core
    # bundle must satisfy the J2 matrix-manifest schema deterministically.
    assert manifest["data_source"] == "external"
    from rulereveal.j2_data import REQUIRED_MATRIX_MANIFEST_KEYS

    assert not (REQUIRED_MATRIX_MANIFEST_KEYS - manifest.keys()), manifest.keys()
    # Deterministic: an identical rebuild into a fresh store produces identical bytes.
    store_b = ArtifactStore(tmp_path / "store_b")
    _make_fake_seed(store_b, run_id)
    module.produce(run_id, ["core"], tmp_path / "store_b", tmp_path / "staging_b", producers=_fake_producers(module))
    assert sha256_file(stored) == sha256_file(store_b.resolve("Generated_Input", run_id, "01_core_matrices.zip"))
