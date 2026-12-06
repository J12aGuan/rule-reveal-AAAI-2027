"""Contract tests for the run-scoped reference-artifact store.

One authoritative behavior specification (rulereveal.artifact_store's module
docstring), two implementations: the benchmark package module and
agent_runner's stdlib-only mirror (agent_runner/artifact_resolver.py, loaded
here by file path). Every contract case runs against BOTH.
"""

from __future__ import annotations

import importlib.util
import os
import threading
from pathlib import Path

import pytest

import rulereveal.artifact_store as benchmark_impl
from tests.conftest import REPO_ROOT

AGENT_RESOLVER_PATH = REPO_ROOT.parent / "agent_runner" / "artifact_resolver.py"

RUN_ID = "seed_2099_cfg_8f11d6007bac"
OTHER_RUN_ID = "seed_2027_cfg_5ac45b3b7888"


def _load_agent_impl():
    import sys

    spec = importlib.util.spec_from_file_location("agent_artifact_resolver", AGENT_RESOLVER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolves cls.__module__ via sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["benchmark_pipeline", "agent_runner"])
def impl(request):
    if request.param == "benchmark_pipeline":
        return benchmark_impl
    if not AGENT_RESOLVER_PATH.is_file():
        pytest.skip("agent_runner mirror not present")
    return _load_agent_impl()


@pytest.fixture()
def store(impl, tmp_path):
    return impl.ArtifactStore(tmp_path / "reference_artifacts")


# --- root resolution ---------------------------------------------------------


def test_env_override_wins_and_no_cwd_dependence(impl, tmp_path, monkeypatch):
    override = tmp_path / "elsewhere"
    monkeypatch.setenv(impl.ENV_VAR, str(override))
    monkeypatch.chdir(tmp_path)
    root_a = impl.default_artifact_root()
    monkeypatch.chdir(tmp_path.parent)
    root_b = impl.default_artifact_root()
    assert root_a == root_b == override.resolve()


def test_default_root_is_repo_relative_not_personal(impl, monkeypatch):
    monkeypatch.delenv(impl.ENV_VAR, raising=False)
    root = impl.default_artifact_root()
    assert root.name == impl.LIVE_DIR_NAME
    # Both implementations must agree on the combined repository root.
    assert root == REPO_ROOT.parent / impl.LIVE_DIR_NAME


# --- run-id and filename validation ------------------------------------------


@pytest.mark.parametrize("bad_run_id", [
    "../etc", "seed_2099_cfg_8f11d6007bac/..", "/absolute", "seed_2099",
    "seed_2099_cfg_8F11D6007BAC", "seed_2099_cfg_8f11d6007ba", "a/b",
    "seed_2099_cfg_8f11d6007bac\\x", "..", "", "seed_x_cfg_8f11d6007bac",
])
def test_run_id_traversal_and_shape_rejected(store, impl, bad_run_id):
    with pytest.raises(impl.InvalidRunIdError):
        store.run_dir("Seed", bad_run_id)


@pytest.mark.parametrize("bad_name", ["../x.zip", "a/b.zip", "..", ".hidden", "", "a\\b.zip"])
def test_filename_traversal_rejected(store, impl, bad_name):
    with pytest.raises(impl.ArtifactStoreError):
        store.publish_bytes("Generated_Input", RUN_ID, bad_name, b"data")


def test_unknown_category_rejected(store, impl):
    with pytest.raises(impl.ArtifactStoreError):
        store.run_dir("Frozen", RUN_ID)


# --- publication: atomicity, idempotency, conflict ---------------------------


def test_publish_and_resolve_roundtrip(store):
    result = store.publish_bytes("Generated_Input", RUN_ID, "01_core_matrices.zip", b"payload")
    assert not result.reused
    assert result.path.read_bytes() == b"payload"
    assert store.resolve("Generated_Input", RUN_ID, "01_core_matrices.zip") == result.path
    assert store.list_run("Generated_Input", RUN_ID) == ["01_core_matrices.zip"]


def test_identical_publish_is_idempotent(store):
    first = store.publish_bytes("Seed", RUN_ID, "seed_package.zip", b"same-bytes")
    second = store.publish_bytes("Seed", RUN_ID, "seed_package.zip", b"same-bytes")
    assert second.reused and second.sha256 == first.sha256 and second.path == first.path


def test_conflicting_publish_fails_closed_with_both_checksums(store, impl):
    first = store.publish_bytes("Seed", RUN_ID, "seed_package.zip", b"original")
    with pytest.raises(impl.ArtifactConflictError) as exc_info:
        store.publish_bytes("Seed", RUN_ID, "seed_package.zip", b"different")
    err = exc_info.value
    assert err.existing_sha256 == first.sha256
    assert err.incoming_sha256 == impl.sha256_bytes(b"different")
    assert err.path == first.path
    assert first.path.read_bytes() == b"original"  # never replaced
    assert "new run ID" in str(err)


def test_failed_publish_never_leaves_partial_artifact(store, impl, monkeypatch):
    def exploding_replace(src, dst):
        raise OSError("simulated crash mid-publish")

    monkeypatch.setattr(impl.os, "replace", exploding_replace)
    with pytest.raises(OSError):
        store.publish_bytes("Output", RUN_ID, "bundle.zip", b"half")
    monkeypatch.undo()
    assert store.try_resolve("Output", RUN_ID, "bundle.zip") is None
    leftovers = [p for p in store.run_dir("Output", RUN_ID).glob("*") if not p.name.startswith(".")]
    assert leftovers == []


def test_missing_artifact_is_a_clear_error_not_a_fallback(store, impl):
    with pytest.raises(impl.ArtifactMissingError) as exc_info:
        store.resolve("Seed", RUN_ID, "seed_package.zip")
    message = str(exc_info.value)
    assert "no fallback" in message
    assert RUN_ID in message


def test_runs_are_isolated(store):
    store.publish_bytes("Generated_Input", RUN_ID, "01_core_matrices.zip", b"a")
    assert store.try_resolve("Generated_Input", OTHER_RUN_ID, "01_core_matrices.zip") is None


# --- live-store marker: overrides cannot claim arbitrary directories ---------


def test_fresh_root_is_initialized_with_the_live_marker(impl, tmp_path):
    store = impl.ArtifactStore(tmp_path / "brand_new")
    assert (store.root / impl.MARKER_FILENAME).is_file()
    # Category-skeleton-only directories initialize too (the shipped layout).
    skeleton = tmp_path / "skeleton"
    for category in impl.CATEGORIES:
        (skeleton / category).mkdir(parents=True)
    store2 = impl.ArtifactStore(skeleton)
    assert (store2.root / impl.MARKER_FILENAME).is_file()


def test_nonempty_unmarked_directory_is_rejected_as_store_root(impl, tmp_path, monkeypatch):
    archive = tmp_path / "some_archive"
    archive.mkdir()
    (archive / "important_data.csv").write_text("x\n")
    with pytest.raises(impl.NotALiveStoreError):
        impl.ArtifactStore(archive)
    assert not (archive / impl.MARKER_FILENAME).exists()  # rejection writes nothing
    # The same protection applies to an environment override.
    monkeypatch.setenv(impl.ENV_VAR, str(archive))
    with pytest.raises(impl.NotALiveStoreError):
        impl.ArtifactStore(None)


# --- concurrency -------------------------------------------------------------


def test_concurrent_identical_publishes_serialize_to_one_artifact(store):
    results, errors = [], []

    def worker():
        try:
            results.append(store.publish_bytes("Generated_Input", RUN_ID, "03_deployed_algorithm.zip", b"bytes"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sum(1 for r in results if not r.reused) == 1
    assert sum(1 for r in results if r.reused) == 5


def test_concurrent_conflicting_publishes_never_interleave(store, impl):
    outcomes = []

    def worker(payload):
        try:
            outcomes.append(("ok", store.publish_bytes("Generated_Input", RUN_ID, "04_llm_collection.zip", payload)))
        except impl.ArtifactConflictError:
            outcomes.append(("conflict", None))

    threads = [threading.Thread(target=worker, args=(payload,)) for payload in (b"aaa", b"bbb")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    kinds = sorted(k for k, _ in outcomes)
    assert kinds == ["conflict", "ok"]
    stored = store.resolve("Generated_Input", RUN_ID, "04_llm_collection.zip").read_bytes()
    assert stored in (b"aaa", b"bbb")  # exactly one whole payload, never a mix


# --- no archive-store concepts anywhere in runtime source or tests ----------

# The research archive lives entirely outside this repository. Nothing in
# runtime source or tests may name it, read it, or fall back to it. The
# needle is assembled at runtime so this file never contains the name.
_ARCHIVE_DIR_NEEDLE = "reference_artifacts" + "_frozen"
_ARCHIVE_ERROR_NEEDLE = "Frozen" + "StoreError"


def test_runtime_source_and_tests_have_zero_archive_store_references():
    roots = [
        REPO_ROOT / "src", REPO_ROOT / "scripts", REPO_ROOT / "tests",
        REPO_ROOT / "static", REPO_ROOT / "templates",
        REPO_ROOT.parent / "agent_runner",
    ]
    offenders = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.suffix not in (".py", ".mjs", ".js", ".html", ".md", ".json", ".txt", ".yaml"):
                continue
            if "__pycache__" in path.parts or not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if _ARCHIVE_DIR_NEEDLE in text or _ARCHIVE_ERROR_NEEDLE in text:
                offenders.append(str(path))
    assert offenders == [], f"archive-store references found in: {offenders}"
