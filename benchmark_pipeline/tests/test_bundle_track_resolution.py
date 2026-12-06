"""Regression: Bundles 01-04 resolve their Core dataset by TRACK, never by
physical slot (primary vs _alt). Reproduces the exact previous failure --
External Core in the primary slot, Demo Core in _alt -- and verifies the
Demo readiness/build/download paths use the Demo Core from _alt, the
Official paths use the External Core from primary, no track is mixed, and
deleting one track invalidates only that track's deliverables.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rulereveal import demo_bundle_export as dbe
from rulereveal import published_slots as ps
from rulereveal.server import ServerPaths, create_app
from tests.test_paper_bundles_dual_track import (  # noqa: F401
    _run_full_study,
    full_config_hash,
    menu_run_dir,
)


def _relabel_core_as_external(core_dir: Path) -> None:
    mp = core_dir / "manifest.json"
    m = json.loads(mp.read_text())
    m["data_source"] = "external"
    m["data_source_by_split"] = {s: "external" for s in ("reference", "calibration", "test")}
    m["bundle_id"] = (m.get("bundle_id") or "x") + "-external"
    mp.write_text(json.dumps(m))


def _build_cores(tmp_path: Path, menu_run_dir: Path, *, demo_location: str):
    """Build a Demo Core into a physical slot (primary or _alt) and publish
    an External Core archive into the environment-configured live artifact
    store (the sole home of official inputs -- external data never occupies
    a filesystem slot anymore). Returns (matrices_root, run_id, demo_dir,
    external_src_dir)."""
    from rulereveal.artifact_store import GENERATED_CORE_FILENAME, ArtifactStore

    matrices_root = tmp_path / "matrices"
    run_id = menu_run_dir.name
    primary = matrices_root / run_id
    alt = matrices_root / "_alt" / run_id
    demo_dir = primary if demo_location == "primary" else alt

    dbe.build_demo_core_matrix_bundle(menu_run_dir, demo_dir)   # demo_synthetic
    external_src = tmp_path / "external_core_src" / run_id
    dbe.build_demo_core_matrix_bundle(menu_run_dir, external_src)
    _relabel_core_as_external(external_src)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for p in sorted(external_src.rglob("*")):
            if p.is_file():
                zf.write(p, str(p.relative_to(external_src)))
    ArtifactStore(None).publish_bytes("Generated_Input", run_id, GENERATED_CORE_FILENAME, buffer.getvalue())
    return matrices_root, run_id, demo_dir, external_src


def _app(tmp_path, menu_run_dir, matrices_root, run_id, full_config_hash, *, demo_core_dir):
    results_root = tmp_path / "results" / "j6"
    paths = ServerPaths(data_root=menu_run_dir.parent.parent, matrices_root=matrices_root, results_root=results_root)
    # A Demo Main Results study built against the DEMO core (wherever it sits).
    manifest = _run_full_study(paths.studies_root, results_root, menu_run_dir, demo_core_dir, full_config_hash)
    return TestClient(create_app(paths)), paths, manifest["study_id"]


def test_slot_resolution_is_by_track_not_physical_location(tmp_path, menu_run_dir):
    matrices_root, run_id, demo_dir, external_dir = _build_cores(tmp_path, menu_run_dir, demo_location="alt")
    # Demo resolves by track wherever it physically sits (here: _alt).
    assert ps.resolve_slot_for_track(matrices_root, run_id, "demo") == demo_dir
    assert demo_dir.name == run_id and demo_dir.parent.name == "_alt"
    # External data never occupies a filesystem slot anymore -- it lives
    # only in the live artifact store, so slot resolution finds none.
    assert ps.resolve_slot_for_track(matrices_root, run_id, "external") is None


@pytest.mark.parametrize("demo_location", ["primary", "alt"])
def test_bundle01_uses_correct_core_track_for_both_permutations(tmp_path, menu_run_dir, full_config_hash, demo_location):
    matrices_root, run_id, demo_dir, external_dir = _build_cores(tmp_path, menu_run_dir, demo_location=demo_location)
    client, _paths, _study = _app(tmp_path, menu_run_dir, matrices_root, run_id, full_config_hash, demo_core_dir=demo_dir)

    # Demo download packages the DEMO core (data_source demo_synthetic).
    demo_zip = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-download")
    assert demo_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(demo_zip.content)) as zf:
        core_manifest = json.loads(zf.read("core_matrices/manifest.json"))
    assert core_manifest["data_source"] == "demo_synthetic"

    # Official download packages the EXTERNAL core (data_source external).
    off_zip = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download")
    assert off_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(off_zip.content)) as zf:
        core_manifest = json.loads(zf.read("core_matrices/manifest.json"))
    assert core_manifest["data_source"] == "external"


def test_bundle02_demo_uses_demo_core_from_alt_official_blocked_no_cross_mix(tmp_path, menu_run_dir, full_config_hash):
    # Previous failure permutation: External primary, Demo _alt.
    matrices_root, run_id, demo_dir, external_dir = _build_cores(tmp_path, menu_run_dir, demo_location="alt")
    client, _paths, study_id = _app(tmp_path, menu_run_dir, matrices_root, run_id, full_config_hash, demo_core_dir=demo_dir)

    # Demo Bundle 02 also requires the canonical cross-regime artifact (the
    # same saved file Bundle 03 reads), produced by the explicit robustness
    # build action -- run it exactly as a user would, against the Demo core.
    build = client.post(f"/api/runs/{run_id}/paper-bundles/robustness/build-demo-analysis", json={"confirm": True})
    assert build.status_code == 200, build.text
    assert build.json()["matrix_bundle_id"] == ps.dataset_id_of(demo_dir), "must build against the Demo core in _alt"

    # Figure 2/Table 1 also require this run's own Demo deployed-algorithm
    # population to be published and evaluated -- publish it exactly as a
    # user would (stage -> publish), same pattern as the Demo LLM bundle
    # further down this file.
    deployed_zip = dbe.build_demo_deployed_algorithm_bundle(menu_run_dir, demo_dir, full_config_hash, run_id)
    stage = client.post(
        f"/api/runs/{run_id}/deployed-algorithm-upload/stage",
        files={"file": ("deployed.zip", io.BytesIO(deployed_zip), "application/zip")},
    ).json()
    publish = client.post(
        f"/api/runs/{run_id}/deployed-algorithm-upload/publish", json={"staging_id": stage["staging_id"], "confirm": True},
    )
    assert publish.status_code == 200, publish.json()

    # Demo Bundle 02: ready, resolved against the Demo core in _alt (the demo
    # study's recorded checksums match the _alt demo core -> not stale).
    demo = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-readiness", params={"study_id": study_id}).json()
    assert demo["readiness"] == "ready", demo["blocking_reasons"] + demo["missing_components"]

    # Official Bundle 02 with the SAME (demo-built) study must NOT be ready:
    # the study was built against the Demo core, not the External core ->
    # stale/blocked, never silently accepted (no cross-track mixing).
    official = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/readiness", params={"study_id": study_id}).json()
    assert official["readiness"] in ("blocked", "stale", "incomplete")
    assert official["paper_eligible"] is False


def test_bundle03_demo_builds_from_demo_core_in_alt_independent_of_deployed(tmp_path, menu_run_dir, full_config_hash):
    matrices_root, run_id, demo_dir, external_dir = _build_cores(tmp_path, menu_run_dir, demo_location="alt")
    client, _paths, _study = _app(tmp_path, menu_run_dir, matrices_root, run_id, full_config_hash, demo_core_dir=demo_dir)

    build = client.post(f"/api/runs/{run_id}/paper-bundles/robustness/build-demo-analysis", json={"confirm": True})
    assert build.status_code == 200, build.json()
    # Keyed by the DEMO core's bundle id (the _alt core), not the primary.
    assert build.json()["matrix_bundle_id"] == ps.dataset_id_of(demo_dir)

    demo = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/demo-readiness").json()
    assert demo["readiness"] == "ready", demo["blocking_reasons"]


def test_deleting_demo_core_in_alt_invalidates_only_demo_deliverables(tmp_path, menu_run_dir, full_config_hash):
    matrices_root, run_id, demo_dir, external_dir = _build_cores(tmp_path, menu_run_dir, demo_location="alt")
    client, _paths, _study = _app(tmp_path, menu_run_dir, matrices_root, run_id, full_config_hash, demo_core_dir=demo_dir)

    # Official Bundle 01 (External primary) ready before and after.
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/readiness").json()["readiness"] == "ready"
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-readiness").json()["readiness"] == "ready"

    demo_id = ps.dataset_id_of(demo_dir)
    resp = client.post(
        f"/api/runs/{run_id}/agent-data/core/delete",
        json={"track": "demo", "expected_dataset_id": demo_id, "confirm": True},
    )
    assert resp.status_code == 200, resp.json()

    # Only Demo deliverables invalidated; Official (External) untouched.
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-readiness").json()["readiness"] == "blocked"
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/readiness").json()["readiness"] == "ready"
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-download").status_code == 409
    assert client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download").status_code == 200
    # External core in the primary slot was never touched.
    assert external_dir.is_dir()


def test_reverse_permutation_official_resolves_external_from_live_store(tmp_path, menu_run_dir, full_config_hash):
    # Demo primary: Official must resolve the External core from the live
    # artifact store's Input archive, never from any filesystem slot.
    matrices_root, run_id, demo_dir, external_dir = _build_cores(tmp_path, menu_run_dir, demo_location="primary")
    client, _paths, _study = _app(tmp_path, menu_run_dir, matrices_root, run_id, full_config_hash, demo_core_dir=demo_dir)
    assert ps.resolve_slot_for_track(matrices_root, run_id, "external") is None

    off_zip = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download")
    assert off_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(off_zip.content)) as zf:
        assert json.loads(zf.read("core_matrices/manifest.json"))["data_source"] == "external"
    demo_zip = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-download")
    with zipfile.ZipFile(io.BytesIO(demo_zip.content)) as zf:
        assert json.loads(zf.read("core_matrices/manifest.json"))["data_source"] == "demo_synthetic"


def test_bundle04_demo_and_official_resolve_distinct_llm_slots(tmp_path, menu_run_dir, full_config_hash):
    # Publish a Demo LLM bundle; it routes to the Demo LLM slot. Official LLM
    # (External slot, empty) must stay blocked -- never reading demo LLM data.
    matrices_root, run_id, demo_dir, external_dir = _build_cores(tmp_path, menu_run_dir, demo_location="alt")
    client, paths, study_id = _app(tmp_path, menu_run_dir, matrices_root, run_id, full_config_hash, demo_core_dir=demo_dir)

    menus = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv", keep_default_na=False)
    llm_zip = dbe.build_demo_llm_case_study_bundle([menus["menu_id"].iloc[0]], full_config_hash, run_id)
    stage = client.post(
        f"/api/runs/{run_id}/llm-case-study-upload/stage",
        files={"file": ("llm.zip", io.BytesIO(llm_zip), "application/zip")},
    ).json()
    client.post(f"/api/runs/{run_id}/llm-case-study-upload/publish", json={"staging_id": stage["staging_id"], "confirm": True})

    assert ps.resolve_slot_for_track(paths.llm_case_study_root, run_id, "demo") is not None
    assert ps.resolve_slot_for_track(paths.llm_case_study_root, run_id, "external") is None
    official = client.get(f"/api/runs/{run_id}/paper-bundles/llm-case-study/readiness").json()
    assert official["readiness"] in ("blocked", "incomplete")
    assert official["paper_eligible"] is False
