"""Regression tests for the ONE canonical exact-solver sweep shared by
Bundle 02's Table 1 (data/table1_source_data.json) and Bundle 03's
exact-solver evidence (exact_solver_demo_sweep.json).

Source of Truth v4: "Table and robustness records representing the same
exact-selection instances must share canonical instance definitions and
scientific results. Separate runtime benchmarks are allowed only when
their timing-run identity, purpose, and environment are documented."

Previously each bundle called rulereveal.exact_selection.run_table2_sweep
independently: identical deterministic scientific content (proven via
table2_sweep_record_hash), but two genuinely separate wall-clock timing
measurements and two different, undocumented timing_run_id values. The fix
(rulereveal.study.compute_or_get_exact_solver_sweep) makes the exact
solver run at most ONCE per (study, config), persisted, and read back
identically by both bundles -- see rulereveal.study's "Exact-solver sweep"
section for the full design rationale.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rulereveal import exact_selection
from rulereveal import study as study_module
from rulereveal.server import ServerPaths, create_app
from tests.test_paper_bundles_dual_track import (  # noqa: F401
    _publish_deployed_algorithm_demo_bundle,
    _run_full_study,
    demo_matrix_bundle,
    full_config_hash,
    menu_run_dir,
)


# =============================================================================
# Unit-level: rulereveal.study.compute_or_get_exact_solver_sweep itself
# =============================================================================


def test_compute_or_get_exact_solver_sweep_produces_exactly_200_canonical_instances(tmp_path):
    """The paper's own 4-shape x 50-trial design -- the real
    PAPER_TABLE2_SWEEP_CONFIG, never a narrowed test override -- must
    produce exactly 200 per-instance records."""
    import uuid

    studies_root = tmp_path / "studies"
    study_id = str(uuid.uuid4())
    payload = study_module.compute_or_get_exact_solver_sweep(studies_root, study_id)
    assert payload["status"] == "computed"
    assert payload["num_instances"] == 200
    assert len(payload["per_instance_records"]) == 200


def test_compute_or_get_exact_solver_sweep_runs_the_solver_only_once_per_study(tmp_path, monkeypatch):
    """Two calls for the SAME study/config must invoke run_table2_sweep at
    most once -- the second call reads the persisted payload back rather
    than re-running the exact/branch-and-bound/greedy solvers a second
    time. Proven by directly counting calls into exact_selection.
    run_table2_sweep, not merely by comparing outputs."""
    studies_root = tmp_path / "studies"
    import uuid

    study_id = str(uuid.uuid4())
    config = exact_selection.Table2SweepConfig(trials_per_shape=2, base_seed=0)

    call_count = {"n": 0}
    real_run_table2_sweep = exact_selection.run_table2_sweep

    def _counting_run_table2_sweep(cfg):
        call_count["n"] += 1
        return real_run_table2_sweep(cfg)

    monkeypatch.setattr(exact_selection, "run_table2_sweep", _counting_run_table2_sweep)

    first = study_module.compute_or_get_exact_solver_sweep(studies_root, study_id, config=config)
    second = study_module.compute_or_get_exact_solver_sweep(studies_root, study_id, config=config)

    assert call_count["n"] == 1
    assert first["timing_run_id"] == second["timing_run_id"]
    assert first["per_instance_records"] == second["per_instance_records"]


def test_compute_or_get_exact_solver_sweep_compute_if_missing_false_never_fabricates_evidence(tmp_path):
    """A missing canonical sweep must never be silently presented as valid
    computed evidence -- compute_if_missing=False must return a
    not_computed status, never a "computed" payload with fabricated
    timing/instance data."""
    studies_root = tmp_path / "studies"
    import uuid

    study_id = str(uuid.uuid4())
    result = study_module.compute_or_get_exact_solver_sweep(studies_root, study_id, compute_if_missing=False)
    assert result["status"] == "not_computed"
    assert "per_instance_records" not in result
    assert "timing_run_id" not in result


def test_compute_or_get_exact_solver_sweep_corrupted_cache_file_is_never_treated_as_valid(tmp_path):
    """A malformed/corrupted persisted sweep file (partial write, disk
    corruption) must be treated as missing -- recomputed, never returned
    as-is (which could silently present truncated/invalid evidence as
    current)."""
    studies_root = tmp_path / "studies"
    import uuid

    study_id = str(uuid.uuid4())
    config = exact_selection.Table2SweepConfig(trials_per_shape=2, base_seed=0)
    sweep_id = study_module.compute_exact_solver_sweep_id(config)
    sweep_dir = study_module.exact_solver_sweep_dir(studies_root, study_id)
    sweep_dir.mkdir(parents=True)
    (sweep_dir / f"{sweep_id}.json").write_text("{not valid json", encoding="utf-8")

    result = study_module.compute_or_get_exact_solver_sweep(studies_root, study_id, config=config)
    assert result["status"] == "computed"
    assert result["num_instances"] == len(result["per_instance_records"]) > 0


def test_compute_or_get_exact_solver_sweep_different_studies_never_share_a_sweep(tmp_path):
    """Two different study_ids, same config, must each get their own
    persisted sweep (own timing_run_id) -- a canonical sweep must never be
    presented as valid evidence for a study it does not belong to."""
    studies_root = tmp_path / "studies"
    import uuid

    config = exact_selection.Table2SweepConfig(trials_per_shape=2, base_seed=0)
    study_a, study_b = str(uuid.uuid4()), str(uuid.uuid4())
    payload_a = study_module.compute_or_get_exact_solver_sweep(studies_root, study_a, config=config)
    payload_b = study_module.compute_or_get_exact_solver_sweep(studies_root, study_b, config=config)
    assert payload_a["timing_run_id"] != payload_b["timing_run_id"]
    assert payload_a["study_id"] == study_a
    assert payload_b["study_id"] == study_b
    # Scientific content is still identical (deterministic given the seed).
    assert payload_a["record_hash"] == payload_b["record_hash"]


def test_table1_aggregated_rows_recompute_directly_from_persisted_canonical_rows(tmp_path):
    """Table 1's runtime summaries (build_table1_aggregated_rows) must be
    derivable directly from the persisted per_instance_records -- proving
    the aggregation is never a separately-cached value that could drift
    from the canonical rows."""
    studies_root = tmp_path / "studies"
    import uuid

    study_id = str(uuid.uuid4())
    config = exact_selection.Table2SweepConfig(trials_per_shape=3, base_seed=0)
    payload = study_module.compute_or_get_exact_solver_sweep(studies_root, study_id, config=config)
    recomputed = exact_selection.build_table1_aggregated_rows(payload["per_instance_records"])
    assert recomputed
    for row in recomputed:
        assert set(exact_selection.TABLE1_AGGREGATED_COLUMNS) <= set(row)


# =============================================================================
# Integration: Bundle 02's Table 1 and Bundle 03's exact-solver evidence,
# built from the SAME real study via the real server endpoints (the actual
# Demo Generate-All production pattern: one study_id threaded to both the
# Main Results build and the robustness build).
# =============================================================================


@pytest.fixture()
def linked_app_env_ready(tmp_path: Path, menu_run_dir: Path, demo_matrix_bundle: Path, full_config_hash: str):
    """Like test_paper_bundles_dual_track.app_env_ready, but the robustness
    build is called WITH study_id -- exactly what rulereveal.server's
    Generate-All orchestration does (see build_robustness_demo_analysis
    call in the generate-all job driver), so Bundle 02 and Bundle 03 are
    both bound to the SAME upstream Main Results study and must therefore
    share one canonical exact-solver sweep.
    """
    from tests.test_server import write_maintained_demo_zips

    data_root = menu_run_dir.parent.parent
    results_root = tmp_path / "results" / "j6"
    demo_data_root = tmp_path / "demo_data"
    write_maintained_demo_zips(menu_run_dir, demo_data_root)
    paths = ServerPaths(
        data_root=data_root, matrices_root=demo_matrix_bundle.parent, results_root=results_root,
        demo_data_root=demo_data_root,
    )
    manifest = _run_full_study(paths.studies_root, results_root, menu_run_dir, demo_matrix_bundle, full_config_hash)
    study_id = manifest["study_id"]
    run_id = menu_run_dir.name

    client = TestClient(create_app(paths))
    build = client.post(
        f"/api/runs/{run_id}/paper-bundles/robustness/build-demo-analysis",
        json={"confirm": True, "study_id": study_id},
    )
    assert build.status_code == 200, build.text
    _publish_deployed_algorithm_demo_bundle(client, run_id)
    return client, run_id, paths, study_id


def _download_table1_source(client, run_id: str, study_id: str) -> dict:
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200, resp.text
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        return json.loads(zf.read("data/table1_source_data.json"))


def _download_exact_solver_sweep(client, run_id: str) -> dict:
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/demo-download")
    assert resp.status_code == 200, resp.text
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        return json.loads(zf.read("exact_solver_demo_sweep.json"))


def test_bundle02_and_bundle03_share_the_same_full_timing_run_id(linked_app_env_ready):
    client, run_id, _paths, study_id = linked_app_env_ready
    table1_source = _download_table1_source(client, run_id, study_id)
    exact_sweep = _download_exact_solver_sweep(client, run_id)

    assert table1_source["config"]["timing_run_id"]
    assert exact_sweep["timing_run_id"]
    assert table1_source["config"]["timing_run_id"] == exact_sweep["timing_run_id"]
    assert exact_sweep["canonical_shared_with_main_results_table1"] is True


def test_bundle02_and_bundle03_instance_ids_and_definitions_match_exactly(linked_app_env_ready):
    """Compared by stable instance_description ID, never by list order --
    the two bundles' per_instance_records lists need not be in the same
    order to be scientifically the same evidence."""
    client, run_id, _paths, study_id = linked_app_env_ready
    table1_source = _download_table1_source(client, run_id, study_id)
    exact_sweep = _download_exact_solver_sweep(client, run_id)

    table1_by_id = {r["instance_description"]: r for r in table1_source["per_instance_records"]}
    sweep_by_id = {r["instance_description"]: r for r in exact_sweep["per_instance_records"]}

    assert len(table1_by_id) == 200
    assert set(table1_by_id) == set(sweep_by_id)
    for instance_id, table1_row in table1_by_id.items():
        sweep_row = sweep_by_id[instance_id]
        assert table1_row["num_agents"] == sweep_row["num_agents"]
        assert table1_row["num_menus"] == sweep_row["num_menus"]
        assert table1_row["budget"] == sweep_row["budget"]
        assert table1_row["seed"] == sweep_row["seed"]


def test_bundle02_and_bundle03_scientific_result_fields_match_exactly(linked_app_env_ready):
    client, run_id, _paths, study_id = linked_app_env_ready
    table1_source = _download_table1_source(client, run_id, study_id)
    exact_sweep = _download_exact_solver_sweep(client, run_id)

    table1_by_id = {r["instance_description"]: r for r in table1_source["per_instance_records"]}
    sweep_by_id = {r["instance_description"]: r for r in exact_sweep["per_instance_records"]}

    scientific_fields = (
        "exhaustive_optimal_value", "exhaustive_optimal_menu_sets", "exhaustive_solver_status",
        "branch_and_bound_optimal_value", "branch_and_bound_solver_status", "branch_and_bound_optimal_menu_set",
        "greedy_value", "greedy_selected_menu_set", "greedy_to_exact_ratio",
        "tied", "tied_sets_share_the_optimal_objective", "exhaustive_vs_bnb_mismatch",
    )
    for instance_id, table1_row in table1_by_id.items():
        sweep_row = sweep_by_id[instance_id]
        for field in scientific_fields:
            assert table1_row[field] == sweep_row[field], f"{field} differs for {instance_id}"

    assert table1_source["config"]["record_hash"] == exact_sweep["record_hash"]


def test_bundle02_and_bundle03_runtime_rows_match_exactly(linked_app_env_ready):
    """Per Source of Truth v4: these two artifacts must never carry
    two independently-measured timing rows for the same instances --
    the actual wall-clock runtime figures (never merely the objective
    values) must be byte-for-byte identical."""
    client, run_id, _paths, study_id = linked_app_env_ready
    table1_source = _download_table1_source(client, run_id, study_id)
    exact_sweep = _download_exact_solver_sweep(client, run_id)

    table1_by_id = {r["instance_description"]: r for r in table1_source["per_instance_records"]}
    sweep_by_id = {r["instance_description"]: r for r in exact_sweep["per_instance_records"]}

    runtime_fields = (
        "exhaustive_runtime_seconds", "exhaustive_runtime_ms",
        "branch_and_bound_runtime_seconds", "branch_and_bound_runtime_ms",
        "greedy_runtime_seconds", "greedy_runtime_ms",
    )
    for instance_id, table1_row in table1_by_id.items():
        sweep_row = sweep_by_id[instance_id]
        for field in runtime_fields:
            assert table1_row[field] == sweep_row[field], f"{field} differs for {instance_id}"


def test_bundle02_and_bundle03_timing_metadata_matches(linked_app_env_ready):
    """Any timing-purpose/environment metadata present in either artifact
    must match the other -- a real, single documented timing run, never
    two undocumented, inconsistently-labeled ones."""
    client, run_id, _paths, study_id = linked_app_env_ready
    table1_source = _download_table1_source(client, run_id, study_id)
    exact_sweep = _download_exact_solver_sweep(client, run_id)

    assert table1_source["timing_metadata"] == exact_sweep["timing_metadata"]
    assert table1_source["config"]["exact_solver_sweep_id"] == exact_sweep["exact_solver_sweep_id"]


def test_table1_runtime_summaries_recompute_from_shared_canonical_rows(linked_app_env_ready):
    client, run_id, _paths, study_id = linked_app_env_ready
    table1_source = _download_table1_source(client, run_id, study_id)

    recomputed = exact_selection.build_table1_aggregated_rows(table1_source["per_instance_records"])
    assert recomputed == table1_source["aggregated_rows"]


def test_separate_build_and_download_of_both_bundles_preserves_shared_timing_identity(linked_app_env_ready):
    """Re-downloading either bundle a second time (a separate HTTP call,
    simulating a user re-downloading Bundle 02 then Bundle 03 at different
    times) must never trigger a new sweep -- both re-downloads must keep
    reading back the identical persisted timing_run_id and runtime rows."""
    client, run_id, _paths, study_id = linked_app_env_ready

    table1_first = _download_table1_source(client, run_id, study_id)
    sweep_first = _download_exact_solver_sweep(client, run_id)
    table1_second = _download_table1_source(client, run_id, study_id)
    sweep_second = _download_exact_solver_sweep(client, run_id)

    assert table1_first["config"]["timing_run_id"] == table1_second["config"]["timing_run_id"]
    assert sweep_first["timing_run_id"] == sweep_second["timing_run_id"]
    assert table1_first["per_instance_records"] == table1_second["per_instance_records"]
    assert sweep_first["per_instance_records"] == sweep_second["per_instance_records"]
    # And still shared across bundles after the repeated downloads.
    assert table1_second["config"]["timing_run_id"] == sweep_second["timing_run_id"]


def test_main_results_readiness_reports_table1_not_available_with_no_study_selected(linked_app_env_ready):
    """A missing/unresolvable canonical sweep (here: no study_id given at
    all) must never be silently presented as ready evidence -- readiness
    must report table1 as unavailable, not fabricate a sweep."""
    client, run_id, _paths, _study_id = linked_app_env_ready
    readiness = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-readiness").json()
    assert readiness["demo_ready"] is False
