"""Pure-logic tests for rulereveal.study: grid generation, manifest I/O,
ID/path validation, study-level status classification, and the crash-safe
cross-process driver lock. No FastAPI TestClient here -- see
tests/test_study_batch.py for full server-level end-to-end coverage
(real Stage-A computation, calibration, freeze, test evaluation).
"""

from __future__ import annotations

import threading
import uuid

import pytest

from rulereveal import study
from rulereveal.validation import ValidationError

_POSIX_ONLY = pytest.mark.skipif(study.fcntl is None, reason="fcntl unavailable on this platform")


# =============================================================================
# Grid generation
# =============================================================================


def test_primary_grid_has_exactly_eight_graded_coordinates():
    coords = study.primary_grid_coordinates()
    assert len(coords) == 8
    assert all(c["mode"] == "graded" for c in coords)
    assert all(c["epsilon"] is None for c in coords)
    assert {c["domain"] for c in coords} == {"subset", "scheduling"}
    assert {c["deployment_condition"] for c in coords} == {"matched_deployment", "shifted_deployment"}
    assert {c["distance_type"] for c in coords} == {"action", "regret"}
    ids = [study.coordinate_id_for(c) for c in coords]
    assert len(set(ids)) == 8  # every coordinate appears exactly once


def test_full_grid_with_sensitivity_has_exactly_sixteen_unique_coordinates():
    coords = study.full_grid_coordinates(True, 0.1)
    assert len(coords) == 16
    ids = [study.coordinate_id_for(c) for c in coords]
    assert len(set(ids)) == 16
    graded = [c for c in coords if c["mode"] == "graded"]
    threshold = [c for c in coords if c["mode"] == "threshold"]
    assert len(graded) == 8
    assert len(threshold) == 8
    assert all(c["epsilon"] is None for c in graded)
    assert all(c["epsilon"] == 0.1 for c in threshold)


def test_full_grid_without_sensitivity_matches_primary_grid():
    assert study.full_grid_coordinates(False, None) == study.primary_grid_coordinates()


def test_full_grid_requires_epsilon_when_sensitivity_enabled():
    with pytest.raises(ValidationError):
        study.full_grid_coordinates(True, None)


def test_coordinate_id_epsilon_only_affects_threshold_identity():
    graded = {
        "domain": "subset", "deployment_condition": "matched_deployment", "distance_type": "action",
        "mode": "graded", "epsilon": None,
    }
    threshold_a = {**graded, "mode": "threshold", "epsilon": 0.1}
    threshold_b = {**graded, "mode": "threshold", "epsilon": 0.2}
    assert study.coordinate_id_for(graded) != study.coordinate_id_for(threshold_a)
    assert study.coordinate_id_for(threshold_a) != study.coordinate_id_for(threshold_b)
    graded_with_stray_epsilon = {**graded, "epsilon": 0.1}
    assert study.coordinate_id_for(graded) == study.coordinate_id_for(graded_with_stray_epsilon)


# =============================================================================
# Manifest I/O
# =============================================================================


def test_manifest_atomic_round_trip(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    manifest = {"study_id": str(uuid.uuid4()), "coordinates": {}, "status": "queued"}
    study.save_study_manifest(paths, manifest)
    loaded = study.load_study_manifest(paths, manifest["study_id"])
    assert loaded == manifest
    leftover_tmp = [p for p in study.study_dir(paths, manifest["study_id"]).iterdir() if p.name.startswith(".tmp-")]
    assert leftover_tmp == []


def test_load_missing_manifest_raises(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    with pytest.raises(FileNotFoundError):
        study.load_study_manifest(paths, str(uuid.uuid4()))


def test_list_studies_reads_every_persisted_manifest(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    for _ in range(3):
        sid = str(uuid.uuid4())
        study.save_study_manifest(paths, {
            "study_id": sid, "coordinates": {"a": {"status": "complete"}, "b": {"status": "queued"}},
            "status": "running", "menu_run_id": "run-x", "created_at": None, "completed_at": None,
            "downstream_primary_method": "rulereveal_direct",
        })
    listing = study.list_studies(paths)
    assert len(listing) == 3
    assert all(s["coordinate_count"] == 2 and s["complete_count"] == 1 for s in listing)


# =============================================================================
# ID / path validation
# =============================================================================


def test_is_valid_study_id_accepts_canonical_uuid4():
    assert study.is_valid_study_id(str(uuid.uuid4()))


@pytest.mark.parametrize("bad", [
    "not-a-uuid",
    "12345678123412341234123456789012",  # hex-only, no hyphens -- a hex-only regex would wrongly accept this shape
    "550E8400-E29B-41D4-A716-446655440000",  # uppercase -- not the canonical str(uuid.UUID(...)) form
    "../../etc/passwd",
    "550e8400-e29b-41d4-a716-4466554400001",  # one extra character
    "",
])
def test_is_valid_study_id_rejects_non_canonical(bad):
    assert not study.is_valid_study_id(bad)


def test_resolve_study_dir_rejects_traversal(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    with pytest.raises(ValueError):
        study.resolve_study_dir(paths, "../escape")
    with pytest.raises(ValueError):
        study.resolve_study_dir(paths, "not-a-uuid")


def test_resolve_study_dir_accepts_valid_id_inside_root(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    sid = str(uuid.uuid4())
    resolved = study.resolve_study_dir(paths, sid)
    assert resolved == (tmp_path / "studies" / sid).resolve()


def test_coordinate_zip_folder_round_trips_every_real_coordinate():
    for c in study.full_grid_coordinates(True, 0.1):
        folder = study.coordinate_zip_folder(study.coordinate_id_for(c))
        assert "/" not in folder
        assert ".." not in folder


def test_coordinate_zip_folder_rejects_unsafe_construction():
    with pytest.raises(AssertionError):
        study.coordinate_zip_folder("subset|../../etc/passwd|action|graded")


# =============================================================================
# Study-level status classification
# =============================================================================


def _coords(*statuses: str) -> dict:
    return {str(i): {"status": s} for i, s in enumerate(statuses)}


@pytest.mark.parametrize("statuses,expected", [
    ((), "queued"),
    (("queued", "queued"), "queued"),
    (("running", "queued"), "running"),
    (("complete", "cached"), "complete"),
    (("complete",) * 7 + ("failed",), "partially_complete"),
    (("complete", "blocked"), "partially_complete"),
    (("failed", "failed"), "failed"),
    (("blocked", "blocked"), "blocked"),
    (("cancelled", "cancelled"), "cancelled"),
    (("failed", "blocked"), "partially_complete"),
])
def test_compute_study_status(statuses, expected):
    assert study.compute_study_status(_coords(*statuses)) == expected


def test_seven_complete_one_failed_is_never_falsely_complete():
    coords = _coords(*(["complete"] * 7 + ["failed"]))
    assert study.compute_study_status(coords) == "partially_complete"
    assert study.compute_study_status(coords) != "complete"


# =============================================================================
# Driver: lock behavior, cancellation, duplicate-driver prevention
# =============================================================================


def _minimal_manifest(study_id: str, coordinates: dict) -> dict:
    return {
        "study_id": study_id, "created_at": None, "completed_at": None, "status": "queued",
        "cancel_requested": False, "menu_run_id": "run", "menu_run_dir": "/nonexistent",
        "matrix_run_dir": "/nonexistent", "full_config_hash": "x", "matrix_bundle_id": "x",
        "matrix_checksums_by_domain": {}, "data_source_by_split": None,
        "analysis_implementation_version": "3", "budget_max": 8, "seed": 0,
        "pair_weighting_schemes": ["graded"], "epsilon": None, "methods": [{"name": "rulereveal_direct"}],
        "reference_priors": None, "prior_checksum": "x", "downstream_primary_method": "rulereveal_direct",
        "reuse_cached_results": True, "coordinates": coordinates,
    }


def test_run_study_with_no_queued_coordinates_completes_and_releases_lock(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    sid = str(uuid.uuid4())
    study.save_study_manifest(paths, _minimal_manifest(sid, {}))
    result = study.run_study(paths, sid)
    assert result["driver_status"] == "started"
    handle = study._acquire_driver_lock(study.study_dir(paths, sid))
    assert handle not in (None, study._UNSUPPORTED_LOCK)
    study._release_driver_lock(handle)


def test_cancel_requested_before_dispatch_marks_queued_rows_cancelled(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    sid = str(uuid.uuid4())
    manifest = _minimal_manifest(sid, {"c1": {"status": "queued"}, "c2": {"status": "queued"}})
    manifest["cancel_requested"] = True
    study.save_study_manifest(paths, manifest)
    study.run_study(paths, sid)
    loaded = study.load_study_manifest(paths, sid)
    assert all(c["status"] == "cancelled" for c in loaded["coordinates"].values())
    assert loaded["status"] == "cancelled"
    assert loaded["completed_at"] is not None


def test_cancel_study_marks_only_queued_rows_and_leaves_others_untouched(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    sid = str(uuid.uuid4())
    manifest = _minimal_manifest(sid, {
        "c1": {"status": "queued"}, "c2": {"status": "complete", "result_id": "keep-me"},
    })
    study.save_study_manifest(paths, manifest)
    result = study.cancel_study(paths, sid)
    assert result["coordinates"]["c1"]["status"] == "cancelled"
    assert result["coordinates"]["c2"]["status"] == "complete"
    assert result["coordinates"]["c2"]["result_id"] == "keep-me"
    assert result["cancel_requested"] is True


def test_run_study_releases_lock_after_unexpected_exception(tmp_path, monkeypatch):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    sid = str(uuid.uuid4())
    study.save_study_manifest(paths, _minimal_manifest(sid, {}))

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated coordinator failure")

    monkeypatch.setattr(study, "compute_study_status", _boom)
    with pytest.raises(RuntimeError):
        study.run_study(paths, sid)
    # run_study's own finally must have released both the in-process
    # registry entry and the cross-process flock regardless of the
    # exception -- proven by a fresh acquisition succeeding immediately.
    assert sid not in study._ACTIVE_STUDY_DRIVERS
    handle = study._acquire_driver_lock(study.study_dir(paths, sid))
    assert handle not in (None, study._UNSUPPORTED_LOCK)
    study._release_driver_lock(handle)


def test_concurrent_run_study_calls_only_one_driver_actually_runs(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    sid = str(uuid.uuid4())
    study.save_study_manifest(paths, _minimal_manifest(sid, {}))

    results: list[dict] = []
    barrier = threading.Barrier(2)

    def _run():
        barrier.wait()
        results.append(study.run_study(paths, sid))

    threads = [threading.Thread(target=_run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    statuses = [r["driver_status"] for r in results]
    assert statuses.count("already_running") == 1
    assert statuses.count("started") == 1


def test_retry_only_touches_failed_or_blocked_and_preserves_retry_history(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    sid = str(uuid.uuid4())
    manifest = _minimal_manifest(sid, {
        "c1": {"status": "failed", "error": "boom", "retries": 0, "retry_history": []},
        "c2": {"status": "complete", "result_id": "keep-me", "retries": 0, "retry_history": []},
        "c3": {"status": "blocked", "error": "matrices missing", "retries": 0, "retry_history": []},
        "c4": {"status": "cached", "result_id": "keep-me-too", "retries": 0, "retry_history": []},
    })
    study.save_study_manifest(paths, manifest)
    result = study.retry_coordinates(paths, sid, coordinate_ids=None)
    coords = result["coordinates"]
    assert coords["c1"]["status"] == "queued"
    assert coords["c1"]["retries"] == 1
    assert coords["c1"]["retry_history"][0]["previous_status"] == "failed"
    assert coords["c3"]["status"] == "queued"
    assert coords["c3"]["retries"] == 1
    # complete/cached rows are completely untouched
    assert coords["c2"]["status"] == "complete" and coords["c2"]["result_id"] == "keep-me"
    assert coords["c4"]["status"] == "cached" and coords["c4"]["result_id"] == "keep-me-too"


def test_retry_single_coordinate_leaves_siblings_untouched(tmp_path):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")
    sid = str(uuid.uuid4())
    manifest = _minimal_manifest(sid, {
        "c1": {"status": "failed", "error": "boom", "retries": 0, "retry_history": []},
        "c2": {"status": "failed", "error": "boom2", "retries": 0, "retry_history": []},
    })
    study.save_study_manifest(paths, manifest)
    result = study.retry_coordinates(paths, sid, coordinate_ids=["c1"])
    assert result["coordinates"]["c1"]["status"] == "queued"
    assert result["coordinates"]["c2"]["status"] == "failed"  # untouched


# =============================================================================
# Cross-process lock (fcntl.flock) -- crash-recoverable, never a plain
# create/delete lock file.
# =============================================================================


@_POSIX_ONLY
def test_flock_second_acquisition_fails_while_first_is_held(tmp_path):
    directory = tmp_path / "study-a"
    first = study._acquire_driver_lock(directory)
    assert first not in (None, study._UNSUPPORTED_LOCK)
    second = study._acquire_driver_lock(directory)
    assert second is None
    study._release_driver_lock(first)


@_POSIX_ONLY
def test_flock_live_holder_rejects_concurrent_attempt(tmp_path):
    directory = tmp_path / "study-b"
    live = study._acquire_driver_lock(directory)
    assert live not in (None, study._UNSUPPORTED_LOCK)
    try:
        contender = study._acquire_driver_lock(directory)
        assert contender is None
    finally:
        study._release_driver_lock(live)


@_POSIX_ONLY
def test_flock_crash_left_lock_does_not_permanently_block_resume(tmp_path):
    directory = tmp_path / "study-c"
    crashed = study._acquire_driver_lock(directory)
    assert crashed not in (None, study._UNSUPPORTED_LOCK)
    # Simulate a crash: close the fd WITHOUT calling LOCK_UN first -- this
    # is exactly what the OS does when a process dies for any reason
    # (crash, kill -9), and is what makes flock-based locking crash-safe
    # without any explicit stale-lock detection/recovery logic.
    crashed.close()
    recovered = study._acquire_driver_lock(directory)
    assert recovered not in (None, study._UNSUPPORTED_LOCK)
    study._release_driver_lock(recovered)


@_POSIX_ONLY
def test_flock_recovery_cannot_steal_a_genuinely_live_lock(tmp_path):
    directory = tmp_path / "study-d"
    crashed = study._acquire_driver_lock(directory)
    crashed.close()  # simulated crash -- OS releases it
    live = study._acquire_driver_lock(directory)
    assert live not in (None, study._UNSUPPORTED_LOCK)
    try:
        contender = study._acquire_driver_lock(directory)
        assert contender is None  # recovering from the earlier "crash" never tore down `live`
    finally:
        study._release_driver_lock(live)


@_POSIX_ONLY
def test_flock_released_after_normal_completion_cancellation_and_exception_via_real_driver(tmp_path, monkeypatch):
    paths = study.StudyPaths(studies_root=tmp_path / "studies", results_root=tmp_path / "results")

    # (a) normal completion, via the real run_study path (no queued work).
    sid_a = str(uuid.uuid4())
    study.save_study_manifest(paths, _minimal_manifest(sid_a, {}))
    study.run_study(paths, sid_a)
    handle = study._acquire_driver_lock(study.study_dir(paths, sid_a))
    assert handle not in (None, study._UNSUPPORTED_LOCK)
    study._release_driver_lock(handle)

    # (b) cancellation path, via the real run_study path.
    sid_b = str(uuid.uuid4())
    manifest_b = _minimal_manifest(sid_b, {"c1": {"status": "queued"}})
    manifest_b["cancel_requested"] = True
    study.save_study_manifest(paths, manifest_b)
    study.run_study(paths, sid_b)
    handle = study._acquire_driver_lock(study.study_dir(paths, sid_b))
    assert handle not in (None, study._UNSUPPORTED_LOCK)
    study._release_driver_lock(handle)

    # (c) exception path, via the real run_study path (see the dedicated
    # test above for the in-process-registry half of this same guarantee).
    sid_c = str(uuid.uuid4())
    study.save_study_manifest(paths, _minimal_manifest(sid_c, {}))
    monkeypatch.setattr(study, "compute_study_status", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        study.run_study(paths, sid_c)
    monkeypatch.undo()
    handle = study._acquire_driver_lock(study.study_dir(paths, sid_c))
    assert handle not in (None, study._UNSUPPORTED_LOCK)
    study._release_driver_lock(handle)


# =============================================================================
# CSV serialization
# =============================================================================


def test_study_summary_csv_bytes_handles_empty_rows():
    assert study.study_summary_csv_bytes([]).strip() == b""


def test_study_summary_csv_bytes_contains_declared_columns():
    rows = [{"coordinate_id": "x", "domain": "subset", "result_id": None}]
    content = study.study_summary_csv_bytes(rows).decode("utf-8")
    assert "coordinate_id" in content.splitlines()[0]
