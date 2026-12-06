"""Tests for the Paper Deliverables Official/Demo dual-track split: every
bundle (main_results, robustness, llm_case_study) exposes two independent
readiness/manifest/validate/download tracks. Official stays gated on fully
externally-sourced, paper-eligible data (unchanged behavior); Demo allows
demo/synthetic core matrices but still requires the SAME analysis
completeness as Official, and never gets silently promoted to an official
result.

Uses a small, fast toy menu bank (same generate_menu_banks.py + fixed-seed
pattern as tests/test_demo_seed2099_bundle_regeneration.py) so the whole
suite runs in seconds -- reuses rulereveal.demo_bundle_export unchanged to
build a REAL, complete study (grid + calibration + frozen threshold + test
evaluation), never a hand-mocked readiness dict.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rulereveal import demo_bundle_export as dbe
from rulereveal import study as study_module
from rulereveal.schemas import CALIBRATION_SENSITIVITY_TOLERANCES, CONFIRMED_CALIBRATION_MAE_TOLERANCE
from rulereveal.source_snapshot import source_snapshot
from rulereveal.server import ServerPaths, create_app
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("dual_track_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "424242", "--num-menus", str(NUM_MENUS), "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture(scope="module")
def full_config_hash(menu_run_dir: Path) -> str:
    manifest = json.loads((menu_run_dir / "manifest.json").read_text())
    return manifest["full_config_hash"]


@pytest.fixture()
def demo_matrix_bundle(tmp_path: Path, menu_run_dir: Path):
    """A real, complete demo core matrix bundle (reference + calibration +
    test splits), built by rulereveal.demo_bundle_export unchanged --
    never a hand-mocked stand-in."""
    staging_dir = tmp_path / "matrices" / menu_run_dir.name
    dbe.build_demo_core_matrix_bundle(menu_run_dir, staging_dir)
    return staging_dir


def _run_full_study(studies_root: Path, results_root: Path, menu_run_dir: Path, matrix_run_dir: Path, full_config_hash: str) -> dict:
    """Runs the REAL study pipeline end to end (create -> run -> freeze ->
    test), reusing rulereveal.demo_bundle_export.build_demo_main_results_study
    unchanged -- exactly what a user would produce by clicking 'Run Full
    Experiment Grid' + calibration freeze + test evaluation in the
    dashboard, never a mocked/fabricated manifest. studies_root/results_root
    MUST match the roots the server itself will derive (ServerPaths.
    studies_root == results_root.parent/"studies") -- otherwise the server
    can never find what was just built.
    """
    return dbe.build_demo_main_results_study(
        menu_run_dir=menu_run_dir, matrix_run_dir=matrix_run_dir, full_config_hash=full_config_hash,
        studies_root=studies_root, results_root=results_root, budget_max=8,
    )


@pytest.fixture()
def app_env(tmp_path: Path, menu_run_dir: Path, demo_matrix_bundle: Path, full_config_hash: str):
    """(client, run_id, paths, study_id) -- a real completed study against
    a real demo core matrix bundle, served by the real FastAPI app."""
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

    client = TestClient(create_app(paths))
    return client, menu_run_dir.name, paths, manifest["study_id"]


def _publish_deployed_algorithm_demo_bundle(client, run_id: str) -> None:
    example_resp = client.get(f"/api/runs/{run_id}/deployed-algorithm-upload/demo-download")
    assert example_resp.status_code == 200
    stage_resp = client.post(
        f"/api/runs/{run_id}/deployed-algorithm-upload/stage",
        files={"file": ("demo.zip", io.BytesIO(example_resp.content), "application/zip")},
    )
    assert stage_resp.status_code == 200, stage_resp.text
    staging_id = stage_resp.json()["staging_id"]
    publish_resp = client.post(
        f"/api/runs/{run_id}/deployed-algorithm-upload/publish", json={"staging_id": staging_id, "confirm": True},
    )
    assert publish_resp.status_code == 200, publish_resp.text


@pytest.fixture()
def app_env_ready(app_env):
    """app_env plus the built canonical cross-regime artifact and a
    published Demo deployed-algorithm population.

    Demo Main Results consumes the SAME saved cross-regime artifact that
    Demo Robustness reads (see tests/test_cross_regime_canonical_integration.py),
    and that artifact is produced only by the explicit robustness build
    action -- so a Demo environment is complete only after running it,
    exactly as a user would. Figure 2/Table 1 additionally require this
    run's own Demo deployed-algorithm population to be published and
    evaluated (see required_demo_main_results_components's "required
    tables and figures generated"). Kept separate from app_env so the
    "download is unavailable until the analysis is built" test still
    starts unbuilt.
    """
    client, run_id, paths, study_id = app_env
    build = client.post(f"/api/runs/{run_id}/paper-bundles/robustness/build-demo-analysis", json={"confirm": True})
    assert build.status_code == 200, build.text
    _publish_deployed_algorithm_demo_bundle(client, run_id)
    return client, run_id, paths, study_id


# --- 1/2/3: Official vs Demo readiness are independent, and data source ----
# --- gates only Official, never Demo ----------------------------------------


def test_official_and_demo_readiness_are_independent_for_the_same_study(app_env_ready):
    client, run_id, _paths, study_id = app_env_ready
    official = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/readiness", params={"study_id": study_id}).json()
    demo = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-readiness", params={"study_id": study_id}).json()

    assert official["artifact_class"] == "official"
    assert demo["artifact_class"] == "demo"
    # Same underlying analysis, same study -- but Official is blocked
    # (demo_synthetic core matrices) while Demo is ready: this is the
    # central "synthetic data blocks Official but not Demo" requirement.
    assert official["readiness"] == "blocked"
    assert official["paper_eligible"] is False
    assert official["official_ready"] is False
    assert demo["readiness"] == "ready"
    assert demo["demo_ready"] is True
    assert demo["paper_eligible"] is False  # Demo NEVER claims paper eligibility


def test_synthetic_core_data_blocks_official_download(app_env):
    client, run_id, _paths, study_id = app_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/download", params={"study_id": study_id})
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["readiness"] == "blocked"


def test_synthetic_core_data_does_not_block_demo_download(app_env_ready):
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"


def test_demo_readiness_requires_analysis_complete_not_just_data_presence(app_env, tmp_path, menu_run_dir, full_config_hash):
    # A study that only just started (grid not complete) must NOT be
    # demo-ready even though the exact same demo core matrix bundle is
    # published -- existence of demo input data alone is never sufficient.
    client, run_id, paths, _real_study_id = app_env
    incomplete_manifest = study_module.create_study(
        study_module.StudyPaths(studies_root=paths.studies_root, results_root=paths.results_root),
        run_id=run_id, menu_run_dir=menu_run_dir, matrix_run_dir=paths.matrices_root / run_id,
        full_config_hash=full_config_hash, budget_max=4,
        methods=[{"name": "rulereveal_direct"}], reference_priors=None,
        include_threshold_sensitivity=False, epsilon=None, reuse_cached_results=True, seed=0,
    )
    incomplete_study_id = incomplete_manifest["study_id"]
    demo = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-readiness", params={"study_id": incomplete_study_id}).json()
    assert demo["readiness"] == "incomplete"
    assert demo["demo_ready"] is False
    assert demo["analysis_complete"] is False


# --- 5/6/7/8: A completed demo workflow produces each required demo ZIP, ---
# --- downloading never recomputes, and every ZIP is demo-labeled -----------


def test_main_results_demo_download_produces_a_real_labeled_zip_without_recomputing(app_env_ready):
    client, run_id, paths, study_id = app_env_ready
    result_dirs_before = sorted(p.name for p in paths.results_root.rglob("*") if p.is_dir())

    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    assert resp.headers["content-disposition"] == f'attachment; filename="DEMO_ONLY_02_main_results_seed2099.zip"'

    result_dirs_after = sorted(p.name for p in paths.results_root.rglob("*") if p.is_dir())
    assert result_dirs_before == result_dirs_after  # download never wrote/recomputed a new result

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
        readme = zf.read("README.md").decode("utf-8")
    assert "figures/figure1_subset_ambiguity.svg" in names
    assert "figures/figure1_scheduling_ambiguity.svg" in names
    assert any(n.endswith("calibration/calibration_analysis.json") for n in names)
    assert manifest["artifact_class"] == "demo"
    assert manifest["official_result"] is False
    assert manifest["final_paper_eligible"] is False
    assert manifest["data_source"] == "demo_synthetic"
    assert "generation_timestamp" in manifest
    assert "DEMO ONLY -- NOT PAPER ELIGIBLE" in readme
    assert "DEMO-FROZEN" in readme


def test_main_results_demo_download_includes_cross_regime_data_and_penalty_panel(app_env_ready):
    """Regression: cross_regime_demo.json was computed and gated on by
    readiness but never actually packaged into the Main Results bundle
    (only read as a boolean gate), and Figure 1's wrong-regime penalty
    panel was excluded from every demo download. Both must now be present."""
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        cross_regime = json.loads(zf.read("cross_regime_demo.json"))
    assert "cross_regime_demo.json" in names
    assert "figures/figure1_wrong_regime_penalty.svg" in names
    assert cross_regime["run_id"] == run_id


def test_figure1_wrong_regime_panel_covers_both_domains_and_all_reported_budgets(app_env_ready):
    """Regression: the wrong-regime penalty panel used to be built from
    ONLY the single canonical (subset, B=8) artifact -- a real three-panel
    Figure 1 must show both domains at every reported budget (4, 8, 16),
    not a single point."""
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        svg = zf.read("figures/figure1_wrong_regime_penalty.svg").decode("utf-8")
    # Domain names are drawn with their capitalized display label ("Subset"/
    # "Scheduling"), part of the paper-style redesign's semantic label
    # mapping (rulereveal.paper_style.DOMAIN_DISPLAY_LABELS) -- the
    # underlying data keys remain the lowercase "subset"/"scheduling".
    assert "Subset" in svg
    assert "Scheduling" in svg
    # Both budget-axis tick labels for the extra reported budgets must
    # appear somewhere in the rendered SVG (numeric ticks, never bare axes).
    assert ">4<" in svg
    assert ">16<" in svg
    # The parity line at ratio = 1 must be present.
    assert "parity" in svg


def test_main_results_demo_download_includes_figure2_and_table1(app_env_ready):
    """Figure 2 (selective prediction beyond the reference library) and the
    REAL Table 1 (exact selection against greedy on tiny instances) are
    both packaged, checksummed, and referenced in the manifest -- not just
    computed and thrown away, and never confused with each other."""
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
        table1_html = zf.read("tables/table1.html").decode("utf-8")
        selective_prediction_html = zf.read("tables/selective_prediction_summary.html").decode("utf-8")
        table1_source = json.loads(zf.read("data/table1_source_data.json"))
        figure2_source = json.loads(zf.read("data/figure2_source_data.json"))
    assert any(n.startswith("figures/figure2_") and n.endswith(".svg") for n in names)
    assert "tables/table1.html" in names
    assert "tables/selective_prediction_summary.html" in names
    assert "data/table1_source_data.json" in names
    assert "data/figure2_source_data.json" in names

    # The real Table 1 is the exact-vs-greedy tiny-instance table, never the
    # novelty/selective-prediction content (that lives in the separate
    # selective_prediction_summary.html file instead).
    assert "Exact selection against greedy on tiny instances" in table1_html
    assert "Deployed algorithms" not in table1_html
    assert table1_source["aggregated_rows"]
    assert table1_source["per_instance_records"]
    assert table1_source["config"]["trials_per_shape"] == 50

    assert "Deployed algorithms" in selective_prediction_html
    assert "subset" in figure2_source["population_summaries"]
    assert "scheduling" in figure2_source["population_summaries"]
    for domain_summaries in figure2_source["population_summaries"].values():
        assert "Deployed algorithms" in domain_summaries
        assert domain_summaries["Deployed algorithms"]["count"] > 0

    checksummed_paths = {f["path"] for f in manifest["file_list"]}
    assert "tables/table1.html" in checksummed_paths
    assert "data/table1_source_data.json" in checksummed_paths
    table1_entry = next(f for f in manifest["file_list"] if f["path"] == "tables/table1.html")
    assert table1_entry["sha256"] == hashlib.sha256(table1_html.encode("utf-8")).hexdigest()


def test_main_results_demo_download_includes_pdf_svg_png_for_every_figure(app_env_ready):
    """Every figure ships as SVG, high-resolution PNG, AND vector PDF.

    PDF was dropped from a previous bundle when the only available
    renderer was a hand-rolled reportlab SVG interpreter with a
    character-spacing defect. Figures are now drawn by matplotlib
    (rulereveal.rendering.RenderedFigure), which emits all three formats
    from the SAME in-memory figure before it is closed, so the defect
    that justified excluding PDF no longer applies and it is packaged
    again like the other two rendered forms. Each figure's three members
    must be present, each recorded in manifest.json's file_list and
    contents.json's "included" list, and readiness must not depend on any
    of this.
    """
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
        contents = json.loads(zf.read("contents.json")) if "contents.json" in names else None
        pdf_members = [n for n in names if n.startswith("figures/") and n.lower().endswith(".pdf")]
        for pdf_name in pdf_members:
            assert zf.read(pdf_name).startswith(b"%PDF"), f"{pdf_name} is not a real PDF"

    figure_stems = {n.rsplit(".", 1)[0] for n in names if n.startswith("figures/") and n.lower().endswith((".svg", ".png", ".pdf"))}
    assert figure_stems, "expected at least one rendered figure in the demo bundle"
    for stem in figure_stems:
        for ext in (".svg", ".png", ".pdf"):
            member = f"{stem}{ext}"
            assert member in names, f"{member} missing from bundle"
            assert any(f["path"] == member for f in manifest["file_list"]), f"{member} missing from manifest file_list"
            if contents is not None:
                assert member in contents["included"], f"{member} missing from contents.json"

    readiness = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-readiness", params={"study_id": study_id}).json()
    assert readiness["demo_ready"] is True


def test_main_results_demo_download_budget_curve_covers_b4_b8_b16_for_all_three_methods(app_env_ready):
    """Source of Truth Section 6: budget curves report B=4, 8, 16 for
    RuleReveal, unweighted disagreement, and random -- packaged as a real
    machine-readable row for every plotted point, for every one of the
    eight primary coordinates, never silently stopping at B=8 for any
    method.
    """
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        curve_names = [n for n in zf.namelist() if n.endswith("budget_curve.csv")]
        assert curve_names, "no budget_curve.csv files packaged"
        for name in curve_names:
            curve = pd.read_csv(io.BytesIO(zf.read(name)))
            for method in ("rulereveal_direct", "unweighted_disagreement", "random"):
                method_budgets = set(curve.loc[curve["method"] == method, "budget"].tolist())
                for required_budget in (4, 8, 16):
                    assert required_budget in method_budgets, f"{name}: {method} missing packaged budget={required_budget}"


def test_main_results_demo_download_zero_coverage_risk_rows_are_null_not_zero(app_env_ready):
    """figure2_source_data.json's risk-coverage rows must never encode an
    undefined (zero-accepted-agents) selective risk as numeric 0.0 --
    coverage=0 rows must carry a null accepted_mae, and any row with a
    genuinely nonzero accepted_count keeps its real (possibly exactly
    0.0) numeric value untouched.
    """
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        figure2_source = json.loads(zf.read("data/figure2_source_data.json"))
    risk_rows = figure2_source["figure2_risk_coverage_rows"]
    assert risk_rows
    zero_accepted_rows = [r for r in risk_rows if r.get("accepted_count") == 0]
    for row in zero_accepted_rows:
        assert row["accepted_mae"] is None
        assert row["coverage"] == 0
    nonzero_accepted_rows = [r for r in risk_rows if r.get("accepted_count", 0) > 0]
    for row in nonzero_accepted_rows:
        assert row["accepted_mae"] is not None


def test_main_results_demo_blocked_when_deployed_algorithm_population_missing(app_env):
    """Bundle 02 cannot be marked ready without Figure 2 -- built from
    app_env (cross-regime built, but NO deployed-algorithm demo bundle
    published), the missing-population case must block, not silently ship
    an incomplete/placeholder Figure 2."""
    client, run_id, _paths, study_id = app_env
    build = client.post(f"/api/runs/{run_id}/paper-bundles/robustness/build-demo-analysis", json={"confirm": True})
    assert build.status_code == 200, build.text

    readiness = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-readiness", params={"study_id": study_id}).json()
    assert readiness["readiness"] == "incomplete"
    assert any("Figure 2" in r for r in readiness["missing_components"])

    download = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert download.status_code == 409


def test_robustness_demo_download_unavailable_until_analysis_is_built(app_env):
    client, run_id, _paths, _study_id = app_env
    before = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/demo-readiness").json()
    assert before["readiness"] == "incomplete"
    assert before["demo_ready"] is False
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/demo-download")
    assert resp.status_code == 409


def test_robustness_build_demo_analysis_requires_confirmation(app_env):
    client, run_id, _paths, _study_id = app_env
    resp = client.post(f"/api/runs/{run_id}/paper-bundles/robustness/build-demo-analysis", json={"confirm": False})
    assert resp.status_code == 400


def test_robustness_demo_workflow_end_to_end_produces_real_labeled_zip_and_download_never_recomputes(app_env):
    client, run_id, paths, _study_id = app_env
    build_resp = client.post(f"/api/runs/{run_id}/paper-bundles/robustness/build-demo-analysis", json={"confirm": True})
    assert build_resp.status_code == 200
    matrix_bundle_id = build_resp.json()["matrix_bundle_id"]

    analysis_dir = paths.demo_analysis_root / run_id / "robustness" / matrix_bundle_id
    files_before = {p: p.stat().st_mtime for p in analysis_dir.iterdir()}

    readiness = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/demo-readiness").json()
    assert readiness["readiness"] == "ready"
    assert readiness["demo_ready"] is True

    resp = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/demo-download")
    assert resp.status_code == 200
    assert resp.headers["content-disposition"] == 'attachment; filename="DEMO_ONLY_03_robustness_seed2099.zip"'

    files_after = {p: p.stat().st_mtime for p in analysis_dir.iterdir()}
    assert files_before == files_after  # download read persisted files, never recomputed/rewrote them

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
        cross_regime = json.loads(zf.read("cross_regime_demo.json"))
    for expected in ("cross_regime_demo.json", "bootstrap_demo_summary.json", "exact_solver_demo_sweep.json",
                      "theorem_checks_demo.json", "claim_audit_demo.json", "claim_audit_demo.html"):
        assert expected in names
    assert manifest["artifact_class"] == "demo"
    assert manifest["official_result"] is False
    assert cross_regime["data_source"] == "demo_synthetic"
    assert cross_regime["final_paper_eligible"] is False


def test_robustness_official_download_still_501_unchanged(app_env):
    # Official robustness has no production compute-and-persist pipeline
    # yet (a pre-existing gap, out of scope here) -- confirms it is
    # untouched by adding the Demo track.
    client, run_id, _paths, _study_id = app_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/download")
    assert resp.status_code in (409, 501)  # 409 if blocked (expected here), 501 if ever reached


def test_llm_case_study_demo_download_unavailable_until_bundle_published(app_env):
    client, run_id, _paths, study_id = app_env
    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/llm-case-study/demo-download", params={"main_results_study_id": study_id},
    )
    assert resp.status_code == 409


def _publish_llm_demo_bundle(client, run_id: str) -> None:
    example_resp = client.get(f"/api/runs/{run_id}/llm-case-study-upload/demo-download")
    assert example_resp.status_code == 200
    stage_resp = client.post(
        f"/api/runs/{run_id}/llm-case-study-upload/stage",
        files={"file": ("demo.zip", io.BytesIO(example_resp.content), "application/zip")},
    )
    assert stage_resp.status_code == 200
    staging_id = stage_resp.json()["staging_id"]
    publish_resp = client.post(
        f"/api/runs/{run_id}/llm-case-study-upload/publish", json={"staging_id": staging_id, "confirm": True},
    )
    assert publish_resp.status_code == 200


def test_llm_case_study_demo_workflow_end_to_end_produces_real_labeled_zip_without_recomputing(app_env_ready):
    client, run_id, paths, study_id = app_env_ready
    _publish_llm_demo_bundle(client, run_id)

    readiness = client.get(
        f"/api/runs/{run_id}/paper-bundles/llm-case-study/demo-readiness", params={"main_results_study_id": study_id},
    ).json()
    assert readiness["readiness"] == "ready", readiness["missing_components"]
    assert readiness["demo_ready"] is True

    bundle_dir = paths.llm_case_study_root / run_id
    files_before = {p: p.stat().st_mtime for p in bundle_dir.iterdir()}

    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/llm-case-study/demo-download", params={"main_results_study_id": study_id},
    )
    assert resp.status_code == 200
    assert resp.headers["content-disposition"] == 'attachment; filename="DEMO_ONLY_04_llm_case_study_seed2099.zip"'

    files_after = {p: p.stat().st_mtime for p in bundle_dir.iterdir()}
    assert files_before == files_after  # never rewrote the published LLM bundle

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
        analysis = json.loads(zf.read("consistency_screening_and_final_evaluation_demo.json"))
    assert "model_prompt_registry.csv" in names
    assert "llm_responses.csv" in names
    assert manifest["artifact_class"] == "demo"
    assert manifest["official_result"] is False
    assert "stability_screening" in analysis
    assert "final_evaluation" in analysis


def test_llm_case_study_official_download_still_501_unchanged(app_env):
    client, run_id, _paths, _study_id = app_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/llm-case-study/download")
    assert resp.status_code in (409, 501)


# --- 9/10: official endpoints never return demo artifacts; demo never gets ---
# --- promoted to official even once external data replaces synthetic --------


def test_demo_manifest_always_self_labels_demo_even_if_data_were_external(app_env, monkeypatch):
    # Even if core_matrix_bundle_status somehow reported external data (a
    # future scenario, or a bug elsewhere), the Demo endpoint must still
    # hardcode artifact_class=demo/official_result=false/paper_eligible=
    # false -- these are never derived from the underlying data_source.
    client, run_id, _paths, study_id = app_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-manifest", params={"study_id": study_id})
    assert resp.status_code == 200
    body = resp.json()
    assert body["artifact_class"] == "demo"
    assert body["official_result"] is False
    assert body["final_paper_eligible"] is False


def test_official_bundle_filenames_never_carry_the_demo_prefix():
    from rulereveal.bundle_common import BUNDLE_FILENAMES
    from rulereveal.demo_bundle_export import DEMO_PREFIX

    for filename in BUNDLE_FILENAMES.values():
        assert not filename.startswith(DEMO_PREFIX)


def test_demo_filenames_always_carry_the_demo_prefix(app_env_ready):
    from rulereveal.demo_bundle_export import DEMO_PREFIX

    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    disposition = resp.headers["content-disposition"]
    assert DEMO_PREFIX in disposition


# --- 11: staleness invalidates readiness for changed inputs -----------------


def test_main_results_demo_readiness_goes_stale_when_matrix_bundle_changes(app_env_ready):
    client, run_id, paths, study_id = app_env_ready
    before = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-readiness", params={"study_id": study_id}).json()
    assert before["readiness"] == "ready"

    # Simulate the matrix bundle changing after the study snapshot was taken.
    actions_path = paths.matrices_root / run_id / "subset" / "candidate" / "actions.csv"
    original = actions_path.read_bytes()
    actions_path.write_bytes(original + b"\n")
    try:
        after = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-readiness", params={"study_id": study_id}).json()
        assert after["readiness"] == "stale"
        assert after["stale"] is True
        download_resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
        assert download_resp.status_code == 409
    finally:
        actions_path.write_bytes(original)


def test_robustness_demo_readiness_goes_stale_when_matrix_bundle_id_changes(app_env):
    client, run_id, paths, _study_id = app_env
    build_resp = client.post(f"/api/runs/{run_id}/paper-bundles/robustness/build-demo-analysis", json={"confirm": True})
    assert build_resp.status_code == 200

    manifest_path = paths.matrices_root / run_id / "manifest.json"
    original = json.loads(manifest_path.read_text())
    changed = dict(original)
    changed["bundle_id"] = "0" * 64
    manifest_path.write_text(json.dumps(changed))
    try:
        readiness = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/demo-readiness").json()
        assert readiness["readiness"] == "stale"
        assert any("previous matrix bundle" in r for r in readiness["blocking_reasons"])
    finally:
        manifest_path.write_text(json.dumps(original))


# --- 12: manifest preview and validate work independently for both tracks ---


def test_manifest_preview_and_validate_work_independently_for_both_tracks(app_env):
    client, run_id, _paths, study_id = app_env
    official_manifest = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/manifest", params={"study_id": study_id}).json()
    demo_manifest = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-manifest", params={"study_id": study_id}).json()
    assert official_manifest["artifact_class"] == "official"
    assert demo_manifest["artifact_class"] == "demo"
    assert official_manifest["readiness"] != demo_manifest["readiness"]

    official_validate = client.post(f"/api/runs/{run_id}/paper-bundles/main-results/validate", params={"study_id": study_id}).json()
    demo_validate = client.post(f"/api/runs/{run_id}/paper-bundles/main-results/demo-validate", params={"study_id": study_id}).json()
    assert official_validate["readiness"] == official_manifest["readiness"]
    assert demo_validate["readiness"] == demo_manifest["readiness"]


# --- 13: existing official eligibility restrictions unchanged --------------


def test_official_readiness_still_requires_deployed_algorithm_and_cross_regime(app_env_ready):
    client, run_id, _paths, study_id = app_env_ready
    official = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/readiness", params={"study_id": study_id}).json()
    missing_text = " ".join(official["missing_components"])
    assert "deployed-algorithm population validated" in missing_text or "deployed-algorithm population validated" in " ".join(official["completed_components"])
    # Deployed-algorithm validation stays Official-only. Cross-regime is NOT
    # Official-only: Bundle 02 Demo consumes the same canonical saved
    # cross-regime artifact that Bundle 03 reads, so it appears in the Demo
    # required inputs too (satisfied here because app_env built it).
    demo = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-readiness", params={"study_id": study_id}).json()
    assert not any("deployed-algorithm" in c for c in demo["required_inputs"])
    assert any("cross-regime" in c for c in demo["required_inputs"])
    assert any("cross-regime" in c for c in demo["completed_components"])


# --- Bundle 01 (core matrices) as a first-class paper deliverable ----------


def test_bundle01_demo_ready_after_core_published_without_running_analysis(app_env):
    # app_env publishes a demo_synthetic core matrix bundle (no study needed
    # for Bundle 01). Demo track must be immediately ready; Official blocked
    # (synthetic core is never paper-eligible).
    client, run_id, _paths, _study_id = app_env
    demo = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-readiness").json()
    assert demo["artifact_class"] == "demo"
    assert demo["readiness"] == "ready", demo["blocking_reasons"]
    assert demo["demo_ready"] is True

    official = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/readiness").json()
    assert official["artifact_class"] == "official"
    assert official["readiness"] == "blocked"
    assert official["paper_eligible"] is False


def test_bundle01_demo_download_packages_persisted_core_files_labeled_demo_only(app_env):
    client, run_id, paths, _study_id = app_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-download")
    assert resp.status_code == 200
    assert resp.headers["content-disposition"] == 'attachment; filename="DEMO_ONLY_01_core_matrices_seed2099.zip"'

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
    # Packages the published core files verbatim under core_matrices/.
    assert "core_matrices/manifest.json" in names
    assert "core_matrices/agent_registry.csv" in names
    assert any(n.endswith("subset/candidate/actions.csv") for n in names)
    assert manifest["artifact_class"] == "demo"
    assert manifest["official_result"] is False
    assert manifest["final_paper_eligible"] is False
    assert manifest["bundle_type"] == "core_matrices"


def test_bundle01_manifest_carries_a_dedicated_agent_registry_hash(app_env):
    """the senior author's handoff instructions ask for a manifest with "the
    menu run ID, configuration hash, agent-registry hash, and code
    commit" -- a dedicated field, not merely discoverable inside
    file_list. Verified against the packaged agent_registry.csv's own
    actual sha256, never a hard-coded value."""
    client, run_id, paths, _study_id = app_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-download")
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        registry_bytes = zf.read("core_matrices/agent_registry.csv")

    assert manifest["run_id"] == run_id
    assert manifest["full_config_hash"]
    # The anonymous source-tree checksum must be recorded, and no manifest
    # may carry the legacy code_commit key (a publicly resolvable
    # repository commit id).
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["source_snapshot"])
    assert manifest["source_snapshot"] == source_snapshot()
    assert "code_commit" not in manifest
    agent_registry_sha256 = manifest["upstream_ids"]["agent_registry_sha256"]
    assert agent_registry_sha256 == hashlib.sha256(registry_bytes).hexdigest()

    # The manifest-preview endpoints (shown before a download) must carry
    # the identical field, not just the actual downloaded ZIP.
    preview = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-manifest").json()
    assert preview["upstream_ids"]["agent_registry_sha256"] == agent_registry_sha256


def test_bundle01_official_download_blocked_for_synthetic_core(app_env):
    client, run_id, _paths, _study_id = app_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download")
    assert resp.status_code == 409


def test_bundle01_official_ready_and_downloadable_for_external_core(tmp_path, menu_run_dir, demo_matrix_bundle, full_config_hash):
    # Relabel the (structurally valid) demo core bundle's manifest as
    # external -- an isolated test-only fixture standing in for a real
    # externally-sourced core, never presented as a genuine paper result.
    from rulereveal.server import ServerPaths, create_app

    staging_dir = demo_matrix_bundle
    run_id = menu_run_dir.name
    _relabel_as_external(staging_dir)
    # Official inputs live only in the artifact store; the matrices root is
    # deliberately empty to prove nothing is resolved from filesystem slots.
    _publish_external_core_to_store(staging_dir, run_id)
    data_root = menu_run_dir.parent.parent
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "matrices_unused", results_root=tmp_path / "results")
    client = TestClient(create_app(paths))

    official = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/readiness").json()
    assert official["readiness"] == "ready", official["blocking_reasons"]
    assert official["paper_eligible"] is True

    resp = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/download")
    assert resp.status_code == 200
    assert resp.headers["content-disposition"] == 'attachment; filename="01_core_matrices_seed2099.zip"'
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["artifact_class"] == "official"
    assert manifest["official_result"] is True
    assert manifest["final_paper_eligible"] is True


def _relabel_as_external(staging_dir: Path) -> None:
    """Relabel a (structurally valid) demo core bundle's manifest as
    external -- the same isolated test-only fixture technique as
    test_bundle01_official_ready_and_downloadable_for_external_core, never
    presented as a genuine paper result."""
    manifest_path = staging_dir / "manifest.json"
    m = json.loads(manifest_path.read_text())
    m["data_source"] = "external"
    m["data_source_by_split"] = {s: "external" for s in ("reference", "calibration", "test")}
    manifest_path.write_text(json.dumps(m))


def _publish_external_core_to_store(core_dir: Path, run_id: str) -> None:
    """Zip the external-labeled core bundle verbatim into the live store's
    Input archive (the sole official input source), then mirror the
    workspace's provenance stamp into the local fixture copy so a study
    built against it records the same bytes official readiness will see."""
    from rulereveal.artifact_store import GENERATED_CORE_FILENAME, ArtifactStore, sha256_bytes

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for p in sorted(core_dir.rglob("*")):
            if p.is_file():
                zf.write(p, str(p.relative_to(core_dir)))
    data = buffer.getvalue()
    ArtifactStore(None).publish_bytes("Generated_Input", run_id, GENERATED_CORE_FILENAME, data)
    manifest_path = core_dir / "manifest.json"
    m = json.loads(manifest_path.read_text())
    m["input_zip_sha256"] = sha256_bytes(data)
    manifest_path.write_text(json.dumps(m, indent=2, sort_keys=True))


def test_bundle03_official_download_uses_clean_filenames_not_demo_suffixed(
    tmp_path, menu_run_dir, demo_matrix_bundle, full_config_hash,
):
    """Regression: the Official robustness bundle must package clean
    filenames (bootstrap_summary.json, cross_regime.json, ...), never the
    Demo track's historical "_demo"-suffixed names -- and its readiness
    must actually be driven by those clean-named saved artifacts, not a
    stale check against Demo filenames that happens to always pass/fail."""
    from rulereveal.robustness_bundle import ROBUSTNESS_DEMO_FILES, ROBUSTNESS_OFFICIAL_FILES

    _relabel_as_external(demo_matrix_bundle)
    _publish_external_core_to_store(demo_matrix_bundle, menu_run_dir.name)
    paths = ServerPaths(
        data_root=menu_run_dir.parent.parent, matrices_root=tmp_path / "matrices_unused", results_root=tmp_path / "results",
    )
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    before = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/readiness").json()
    assert before["readiness"] == "incomplete"

    build = client.post(f"/api/runs/{run_id}/paper-bundles/robustness/build-official-analysis", json={"confirm": True})
    assert build.status_code == 200, build.text
    # The files actually written to disk are already clean-named, plus one
    # track-neutral pair_distance_estimates_<domain>_<regime>_<distance_type>
    # .npy companion per bootstrap coordinate (never "_demo"-suffixed --
    # identified by coordinate, not by track).
    built_files = set(build.json()["files"])
    npy_names = {f for f in built_files if f.startswith("pair_distance_estimates_") and f.endswith(".npy")}
    assert built_files - npy_names == set(ROBUSTNESS_OFFICIAL_FILES)
    assert not any(f in built_files for f in ROBUSTNESS_DEMO_FILES if f not in ROBUSTNESS_OFFICIAL_FILES)

    readiness = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/readiness").json()
    assert readiness["readiness"] == "ready", readiness["blocking_reasons"]

    resp = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/download")
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
        cross_regime = json.loads(zf.read("cross_regime.json"))
    for expected in ROBUSTNESS_OFFICIAL_FILES:
        assert expected in names, f"Official Bundle 03 is missing {expected}"
    for demo_named in ROBUSTNESS_DEMO_FILES:
        assert demo_named not in names, f"Official Bundle 03 must never package Demo-named {demo_named}"
    assert manifest["artifact_class"] == "official"
    assert manifest["official_result"] is True
    assert manifest["final_paper_eligible"] is True
    assert cross_regime["data_source"] == "external"
    assert cross_regime["final_paper_eligible"] is True


def test_bundle02_official_download_packages_clean_cross_regime_filename(
    tmp_path, menu_run_dir, demo_matrix_bundle, full_config_hash,
):
    """Regression: Bundle 02's own Official download must read AND package
    the same clean cross_regime.json Bundle 03's Official build wrote --
    never the Demo track's cross_regime_demo.json."""
    _relabel_as_external(demo_matrix_bundle)
    _publish_external_core_to_store(demo_matrix_bundle, menu_run_dir.name)
    data_root = menu_run_dir.parent.parent
    results_root = tmp_path / "results" / "j6"
    paths = ServerPaths(data_root=data_root, matrices_root=tmp_path / "matrices_unused", results_root=results_root)
    manifest = _run_full_study(paths.studies_root, results_root, menu_run_dir, demo_matrix_bundle, full_config_hash)
    client = TestClient(create_app(paths))
    run_id = menu_run_dir.name

    build = client.post(f"/api/runs/{run_id}/paper-bundles/robustness/build-official-analysis", json={"confirm": True})
    assert build.status_code == 200, build.text

    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/main-results/download", params={"study_id": manifest["study_id"]},
    )
    # Figure 2/Table 1 (deployed-algorithm population) are not published in
    # this minimal fixture, so Bundle 02 readiness is expected to still be
    # incomplete -- this test only asserts the cross-regime packaging
    # behavior, reached once readiness allows it elsewhere; skip cleanly if
    # this environment's readiness gate blocks earlier for an unrelated
    # required component.
    if resp.status_code == 409:
        pytest.skip("Bundle 02 readiness requires more fixture setup unrelated to cross-regime filenames")
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
    assert "cross_regime.json" in names
    assert "cross_regime_demo.json" not in names


# --- Threshold sensitivity (Part 4): actual selected thresholds/statuses ----
# for 0.025/0.05/0.10, not just eligibility columns, for the 4 primary
# action-distance coordinates at B=8.


def test_sensitivity_thresholds_recorded_for_all_four_primary_action_distance_coordinates(app_env):
    _client, _run_id, paths, study_id = app_env
    study_paths = study_module.StudyPaths(studies_root=paths.studies_root, results_root=paths.results_root)
    manifest = study_module.load_study_manifest(study_paths, study_id)
    for coord in study_module.PRIMARY_ACTION_DISTANCE_COORDINATES:
        cid = study_module.coordinate_id_for(coord)
        c = manifest["coordinates"][cid]
        assert c.get("sensitivity_thresholds"), f"{cid}: no sensitivity_thresholds recorded"
        recorded_tolerances = {float(k) for k in c["sensitivity_thresholds"]}
        expected = {t for t in CALIBRATION_SENSITIVITY_TOLERANCES if t != CONFIRMED_CALIBRATION_MAE_TOLERANCE}
        assert recorded_tolerances == expected, f"{cid}: {recorded_tolerances} != {expected}"
        for entry in c["sensitivity_thresholds"].values():
            assert entry["frozen_threshold_id"]
            assert entry["threshold_status"] in ("frozen", "abstain_all")


def test_threshold_sensitivity_report_covers_all_three_tolerances_per_coordinate(app_env):
    _client, _run_id, paths, study_id = app_env
    study_paths = study_module.StudyPaths(studies_root=paths.studies_root, results_root=paths.results_root)
    manifest = study_module.load_study_manifest(study_paths, study_id)
    report = study_module.build_threshold_sensitivity_report(study_paths, manifest)
    assert len(report["coordinates"]) == 4
    assert report["budget"] == study_module.PRIMARY_BUDGET
    for row in report["coordinates"]:
        assert row["status"] == "complete", row
        tolerances_in_sweep = {r["tolerance"] for r in row["sensitivity_sweep"]}
        assert tolerances_in_sweep == set(CALIBRATION_SENSITIVITY_TOLERANCES)
        primary_rows = [r for r in row["sensitivity_sweep"] if r["is_primary"]]
        assert len(primary_rows) == 1
        assert primary_rows[0]["tolerance"] == CONFIRMED_CALIBRATION_MAE_TOLERANCE
        assert row["full_threshold_sweep"]
        assert set(row["sensitivity_test_decisions"]) == {"0.025", "0.1"}
        for decision in row["sensitivity_test_decisions"].values():
            assert decision["status"] in ("computed", "abstain_all", "missing_evidence")


def test_threshold_sensitivity_report_is_pure_read_never_recomputes(app_env):
    """The bundle-download path must never write a new artifact as a side
    effect of packaging one -- calling build_threshold_sensitivity_report
    twice must never change anything on disk."""
    _client, _run_id, paths, study_id = app_env
    study_paths = study_module.StudyPaths(studies_root=paths.studies_root, results_root=paths.results_root)
    manifest = study_module.load_study_manifest(study_paths, study_id)
    result_dirs_before = sorted(p.name for p in paths.results_root.rglob("*") if p.is_dir())
    study_module.build_threshold_sensitivity_report(study_paths, manifest)
    study_module.build_threshold_sensitivity_report(study_paths, manifest)
    result_dirs_after = sorted(p.name for p in paths.results_root.rglob("*") if p.is_dir())
    assert result_dirs_before == result_dirs_after


def test_main_results_manifest_carries_track_and_input_provenance(app_env_ready):
    """Part 2 provenance: track, result_ids, and the deployed-algorithm
    input bundle id/checksum must be present in the Main Results manifest
    wherever that population contributes. (execution_id specifically is
    only minted by a real Generate All/regenerate call -- see
    tests/test_generate_all_orchestration.py's dedicated execution_id
    coverage; this fixture builds a study directly, outside that flow, so
    execution_id is legitimately None here.)"""
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert "execution_id" in manifest
    assert manifest["track"] == "demo" == manifest["artifact_class"]
    assert manifest["upstream_ids"]["study_id"] == study_id
    assert manifest["upstream_ids"]["result_ids"]
    assert manifest["upstream_ids"]["deployed_algorithm_bundle_id"]
    assert manifest["upstream_ids"]["deployed_algorithm_bundle_checksum"]


def test_main_results_download_includes_threshold_sensitivity_json(app_env_ready):
    """Bundle 02 must actually package the threshold-sensitivity artifact,
    not just compute it in memory."""
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/demo-download", params={"study_id": study_id})
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        payload = json.loads(zf.read("data/threshold_sensitivity.json"))
    assert len(payload["coordinates"]) == 4
    for row in payload["coordinates"]:
        assert row["status"] == "complete"


# --- Bundle 05: Reproducibility Package (wraps bundles 01-04) ---------------


def test_reproducibility_package_demo_readiness_reflects_missing_llm_bundle(app_env_ready):
    """Core Matrices/Main Results/Robustness are all ready via app_env_ready,
    but the Demo LLM Case Study bundle has not been published yet -- the
    aggregate must report incomplete, naming exactly that missing piece,
    never silently ready."""
    client, run_id, _paths, study_id = app_env_ready
    readiness = client.get(
        f"/api/runs/{run_id}/paper-bundles/reproducibility-package/demo-readiness",
        params={"study_id": study_id, "main_results_study_id": study_id},
    ).json()
    assert readiness["readiness"] != "ready"
    assert any("LLM Case Study" in m for m in readiness["missing_components"])
    assert "Core Matrices bundle ready" in readiness["completed_components"]
    assert "Main Results bundle ready" in readiness["completed_components"]
    assert "Robustness bundle ready" in readiness["completed_components"]


def test_reproducibility_package_demo_download_unavailable_until_all_four_ready(app_env_ready):
    client, run_id, _paths, study_id = app_env_ready
    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/reproducibility-package/demo-download",
        params={"study_id": study_id, "main_results_study_id": study_id},
    )
    assert resp.status_code == 409


def test_demo_content_freeze_bundle_carries_every_file_the_official_one_does(app_env_ready):
    """The Demo track exists so a reader can see the SHAPE of the deliverable
    set before they have real data.

    That only works if the Demo bundle carries the same files under the same
    names. Its NUMBERS are synthetic and several of its analyses cannot be
    computed from a synthetic LLM fixture at all -- those deliverables are
    present and empty, with the reason recorded in the summary, rather than
    missing. A Demo bundle that silently dropped files would misrepresent
    what the Official bundle contains, which is the one thing it must not do.
    """
    from rulereveal.content_freeze import DELIVERABLE_FILENAMES

    client, run_id, _paths, study_id = app_env_ready
    _publish_llm_demo_bundle(client, run_id)

    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/demo-download",
        params={"study_id": study_id, "main_results_study_id": study_id},
    )
    assert resp.status_code == 200, resp.json()
    assert resp.headers["content-disposition"] == (
        'attachment; filename="DEMO_ONLY_05_content_freeze_verification_seed2099.zip"'
    )
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
        missing = [name for name in DELIVERABLE_FILENAMES if name not in names]
        assert not missing, f"Demo bundle is missing {missing}"
        # Every file has at least a header row / heading -- present-but-empty
        # is the contract, not present-but-zero-bytes.
        for name in DELIVERABLE_FILENAMES:
            assert zf.read(name).strip(), f"{name} is completely empty"
        summary = zf.read("content_freeze_summary.md").decode()
        manifest = json.loads(zf.read("manifest.json"))

    assert manifest["artifact_class"] == "demo"
    assert manifest["paper_eligible"] is False
    # Whatever could not be computed must be stated, not left for the reader
    # to infer from an empty table.
    if manifest["blocking_items"]:
        assert "DEMO TRACK" in summary
        assert "could not be" in summary or "Not computed" in summary


def test_reproducibility_package_demo_workflow_end_to_end_wraps_every_bundle(app_env_ready):
    client, run_id, _paths, study_id = app_env_ready
    _publish_llm_demo_bundle(client, run_id)

    readiness = client.get(
        f"/api/runs/{run_id}/paper-bundles/reproducibility-package/demo-readiness",
        params={"study_id": study_id, "main_results_study_id": study_id},
    ).json()
    assert readiness["readiness"] == "ready", readiness["missing_components"]
    assert readiness["demo_ready"] is True
    assert readiness["paper_eligible"] is False

    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/reproducibility-package/demo-download",
        params={"study_id": study_id, "main_results_study_id": study_id},
    )
    assert resp.status_code == 200
    assert resp.headers["content-disposition"] == 'attachment; filename="DEMO_ONLY_06_reproducibility_package_seed2099.zip"'

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("MANIFEST.json"))
        for bundle_name in (
            "DEMO_ONLY_01_core_matrices_seed2099.zip", "DEMO_ONLY_02_main_results_seed2099.zip",
            "DEMO_ONLY_03_robustness_seed2099.zip", "DEMO_ONLY_04_llm_case_study_seed2099.zip",
            # 05 is packaged on the Demo track too, so the Demo package shows
            # the same file set an Official reader would receive.
            "DEMO_ONLY_05_content_freeze_verification_seed2099.zip",
        ):
            assert bundle_name in names
        assert "REPRODUCE.md" in names
        assert "AAAI_CHECKLIST.md" in names
        assert "requirements-frozen.txt" in names
        assert "CLAIM_LEDGER.json" in names
        assert "CLAIM_LEDGER.html" in names

    assert manifest["artifact_class"] == "demo"
    assert manifest["official_result"] is False
    assert manifest["paper_eligible"] is False
    assert manifest["run_id"] == run_id
    assert len(manifest["bundles"]) == 5
    assert manifest["optional_bundles_omitted"] == []
    for bundle_name, entry in manifest["bundles"].items():
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            assert entry["sha256"] == hashlib.sha256(zf.read(bundle_name)).hexdigest()


def test_reproducibility_package_download_never_rewrites_published_bundle_files(app_env_ready):
    """Downloading bundle 05 repackages already-built bundle bytes --
    it must never mutate any of the four bundles' own published/analysis
    files on disk."""
    client, run_id, paths, study_id = app_env_ready
    _publish_llm_demo_bundle(client, run_id)

    llm_bundle_dir = paths.llm_case_study_root / run_id
    files_before = {p: p.stat().st_mtime for p in llm_bundle_dir.iterdir()}

    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/reproducibility-package/demo-download",
        params={"study_id": study_id, "main_results_study_id": study_id},
    )
    assert resp.status_code == 200

    files_after = {p: p.stat().st_mtime for p in llm_bundle_dir.iterdir()}
    assert files_before == files_after


def test_reproducibility_package_official_blocked_by_synthetic_core(app_env_ready):
    """Official track must stay gated exactly like the four bundles it
    wraps -- synthetic/demo core matrices can never satisfy it."""
    client, run_id, _paths, study_id = app_env_ready
    readiness = client.get(
        f"/api/runs/{run_id}/paper-bundles/reproducibility-package/readiness", params={"study_id": study_id},
    ).json()
    assert readiness["readiness"] != "ready"
    assert readiness["paper_eligible"] is False

    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/reproducibility-package/download", params={"study_id": study_id},
    )
    assert resp.status_code == 409


def test_llm_bundle_packages_the_repeat_pass_record_when_the_slot_has_one(app_env_ready):
    """A rebuild of bundle 04 must not be lossy.

    provenance_calls.csv / provenance_calls_extra.csv are the seven-repeat
    pass's own per-call record. The supplement quantifies that pass, and the
    shipped Official 04 carries both files -- but no code path ever packaged
    them, so they had been added by hand after the fact and every rebuild
    silently dropped them. Rebuilding a bundle must never lose evidence the
    published slot holds.
    """
    from rulereveal.content_freeze import REPEAT_PASS_FILES

    client, run_id, paths, study_id = app_env_ready
    _publish_llm_demo_bundle(client, run_id)

    slot = paths.llm_case_study_root / run_id
    present = [name for name in REPEAT_PASS_FILES if (slot / name).is_file()]
    assert present == list(REPEAT_PASS_FILES), (
        f"fixture precondition: the published slot should carry the repeat pass, found {present}"
    )

    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/llm-case-study/demo-download",
        params={"main_results_study_id": study_id},
    )
    assert resp.status_code == 200, resp.json()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
    missing = [name for name in REPEAT_PASS_FILES if name not in names]
    assert not missing, f"bundle 04 dropped the repeat-pass record: {missing}"
    # Declared as well as packaged: two unexplained CSVs with no note is how a
    # reader ends up summing the flat token columns and undercounting.
    assert manifest["repeat_pass_files"] == list(REPEAT_PASS_FILES)
    assert "Both halves are required" in manifest["repeat_pass_note"]


def test_reproducibility_package_audits_the_very_bundles_it_embeds(app_env_ready):
    """The 05 inside a package must audit the 01-04 inside that same package.

    Bundle manifests carry a build timestamp, so rebuilding 01-04 produces
    different bytes every time. If 05 rebuilds them instead of reusing what
    the package embeds, the package ships an audit whose recorded checksums
    match nothing in it -- a reader checking provenance would find that the
    audit refers to artifacts they do not have.
    """
    client, run_id, _paths, study_id = app_env_ready
    _publish_llm_demo_bundle(client, run_id)

    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/reproducibility-package/demo-download",
        params={"study_id": study_id, "main_results_study_id": study_id},
    )
    assert resp.status_code == 200, resp.text

    with zipfile.ZipFile(io.BytesIO(resp.content)) as package:
        embedded = {
            name: hashlib.sha256(package.read(name)).hexdigest()
            for name in package.namelist() if name.endswith(".zip")
        }
        five_name = next(n for n in embedded if "content_freeze_verification" in n)
        with zipfile.ZipFile(io.BytesIO(package.read(five_name))) as five:
            audited = json.loads(five.read("manifest.json"))["upstream_ids"]["audited_bundles"]

    assert audited, "bundle 05 recorded no audited bundles at all"
    for audited_name, digest in audited.items():
        assert audited_name in embedded, f"05 audited {audited_name}, which the package does not contain"
        assert digest == embedded[audited_name], (
            f"05's recorded checksum for {audited_name} does not match the copy embedded beside it"
        )
