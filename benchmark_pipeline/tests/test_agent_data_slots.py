"""Demo/External published-slot separation for Agent Data populations:
independent coexistence, independent permanent deletion, stale-request
protection, and track-specific dependent-bundle invalidation.

Uses the fast toy `server_env` fixture (a demo core bundle published at the
primary slot + a populated maintained-demo-ZIP root). An "external" core is
synthesized by relabeling the structurally-valid demo bundle's manifest
data_source to "external" -- an isolated test-only stand-in for genuinely
externally-sourced data, never presented as a real paper result.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from rulereveal import published_slots as ps
from tests.test_server import menu_run_dir, server_env  # noqa: F401


def _relabel_zip_as_external(zip_bytes: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        entries = {n: zf.read(n) for n in zf.namelist()}
    m = json.loads(entries["manifest.json"])
    m["data_source"] = "external"
    m["data_source_by_split"] = {s: "external" for s in ("reference", "calibration", "test")}
    m.pop("bundle_id", None)  # let publish derive a fresh content id
    entries["manifest.json"] = json.dumps(m).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for n, d in entries.items():
            zf.writestr(n, d)
    return out.getvalue()


def _demo_core_zip_bytes(paths) -> bytes:
    return (paths.demo_data_root / paths_run_id(paths) / "DEMO_ONLY_01_core_matrices_seed2099.zip").read_bytes()


def paths_run_id(paths) -> str:
    # the single run under the toy data root
    runs = list((paths.data_root / "runs").iterdir())
    return runs[0].name


def _stage_and_publish_core(client, run_id, zip_bytes):
    stage = client.post(
        f"/api/runs/{run_id}/matrix-upload/stage",
        files={"file": ("core.zip", io.BytesIO(zip_bytes), "application/zip")},
    ).json()
    assert stage.get("valid") is True, stage.get("bundle_errors")
    pub = client.post(
        f"/api/runs/{run_id}/matrix-upload/publish",
        json={"staging_id": stage["staging_id"], "confirm": True},
    )
    assert pub.status_code == 200, pub.json()
    return pub.json()


def test_demo_and_external_core_coexist(server_env):
    client, run_id, paths = server_env
    # server_env already published a demo core to the primary slot.
    assert ps.resolve_slot_for_track(paths.matrices_root, run_id, "demo") is not None
    # Publish an external core -> routed to the alt slot, demo untouched.
    external_zip = _relabel_zip_as_external(_demo_core_zip_bytes(paths))
    result = _stage_and_publish_core(client, run_id, external_zip)
    assert result["track"] == "external"

    slots = client.get(f"/api/runs/{run_id}/agent-data/core/slots").json()["tracks"]
    assert slots["demo"]["present"] is True
    assert slots["external"]["present"] is True
    assert slots["demo"]["dataset_id"] != slots["external"]["dataset_id"]


def test_publishing_external_does_not_overwrite_demo(server_env):
    client, run_id, paths = server_env
    demo_id_before = ps.dataset_id_of(ps.resolve_slot_for_track(paths.matrices_root, run_id, "demo"))
    _stage_and_publish_core(client, run_id, _relabel_zip_as_external(_demo_core_zip_bytes(paths)))
    demo_slot_after = ps.resolve_slot_for_track(paths.matrices_root, run_id, "demo")
    assert demo_slot_after is not None
    assert ps.dataset_id_of(demo_slot_after) == demo_id_before


def test_delete_demo_preserves_external(server_env):
    client, run_id, paths = server_env
    _stage_and_publish_core(client, run_id, _relabel_zip_as_external(_demo_core_zip_bytes(paths)))
    demo_id = ps.dataset_id_of(ps.resolve_slot_for_track(paths.matrices_root, run_id, "demo"))
    resp = client.post(
        f"/api/runs/{run_id}/agent-data/core/delete",
        json={"track": "demo", "expected_dataset_id": demo_id, "confirm": True},
    )
    assert resp.status_code == 200, resp.json()
    assert ps.resolve_slot_for_track(paths.matrices_root, run_id, "demo") is None
    # The official (external) data lives in the live artifact store and is
    # untouched by demo-slot deletion.
    slots = client.get(f"/api/runs/{run_id}/agent-data/core/slots").json()["tracks"]
    assert slots["external"]["present"] is True
    assert slots["external"]["location"] == "artifact_store"


def test_delete_external_is_refused_store_is_append_only(server_env):
    client, run_id, paths = server_env
    _stage_and_publish_core(client, run_id, _relabel_zip_as_external(_demo_core_zip_bytes(paths)))
    slots = client.get(f"/api/runs/{run_id}/agent-data/core/slots").json()["tracks"]
    assert slots["external"]["present"] is True
    resp = client.post(
        f"/api/runs/{run_id}/agent-data/core/delete",
        json={"track": "external", "expected_dataset_id": slots["external"]["dataset_id"], "confirm": True},
    )
    # Official inputs are never deleted through the dashboard -- the live
    # store is append-only from the application's point of view.
    assert resp.status_code == 409
    after = client.get(f"/api/runs/{run_id}/agent-data/core/slots").json()["tracks"]
    assert after["external"]["present"] is True
    assert ps.resolve_slot_for_track(paths.matrices_root, run_id, "demo") is not None


def test_stale_expected_dataset_id_cannot_delete(server_env):
    client, run_id, paths = server_env
    resp = client.post(
        f"/api/runs/{run_id}/agent-data/core/delete",
        json={"track": "demo", "expected_dataset_id": "STALE-not-the-current-id", "confirm": True},
    )
    assert resp.status_code == 409
    # Still present -- nothing was deleted.
    assert ps.resolve_slot_for_track(paths.matrices_root, run_id, "demo") is not None


def test_delete_empty_track_returns_clear_no_data(server_env):
    client, run_id, _paths = server_env
    # No demo deployed-algorithm data exists in this fixture; deleting the
    # empty demo track must be a clear 404, never a silent success. (The
    # external track is store-backed and refuses deletion outright -- see
    # test_delete_external_is_refused_store_is_append_only.)
    resp = client.post(
        f"/api/runs/{run_id}/agent-data/deployed_algorithm/delete",
        json={"track": "demo", "expected_dataset_id": "whatever", "confirm": True},
    )
    assert resp.status_code == 404
    assert "nothing to delete" in resp.json()["detail"].lower()


def test_delete_creates_no_trash_or_backup(server_env):
    client, run_id, paths = server_env
    demo_id = ps.dataset_id_of(ps.resolve_slot_for_track(paths.matrices_root, run_id, "demo"))
    client.post(
        f"/api/runs/{run_id}/agent-data/core/delete",
        json={"track": "demo", "expected_dataset_id": demo_id, "confirm": True},
    )
    for name in ("_trash", "_archived", "_backup"):
        assert not (paths.matrices_root / name).exists(), f"unexpected {name} created by permanent delete"


def test_deleting_demo_core_blocks_only_demo_bundle01_not_external(server_env):
    client, run_id, paths = server_env
    # Replace server_env's raw toy-matrix demo publish (arbitrary, non-
    # oracle-consistent regret -- fine for tests that never check Bundle 01
    # readiness at this granularity) with the real, oracle-consistent
    # maintained demo bundle, since THIS test asserts full demo-readiness.
    _stage_and_publish_core(client, run_id, _demo_core_zip_bytes(paths))
    _stage_and_publish_core(client, run_id, _relabel_zip_as_external(_demo_core_zip_bytes(paths)))

    # Both tracks ready before deletion.
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-readiness").json()["readiness"] == "ready"
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/readiness").json()["readiness"] == "ready"

    demo_id = ps.dataset_id_of(ps.resolve_slot_for_track(paths.matrices_root, run_id, "demo"))
    client.post(
        f"/api/runs/{run_id}/agent-data/core/delete",
        json={"track": "demo", "expected_dataset_id": demo_id, "confirm": True},
    )
    # Demo bundle 01 now blocked; External bundle 01 still ready.
    demo_after = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-readiness").json()
    official_after = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/readiness").json()
    assert demo_after["readiness"] == "blocked"
    assert official_after["readiness"] == "ready"
    # And the demo download is now gated (409), external download works.
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-download").status_code == 409
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download").status_code == 200
