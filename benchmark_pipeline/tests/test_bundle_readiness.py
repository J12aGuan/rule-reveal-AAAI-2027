"""Tests for rulereveal.bundle_readiness: the single canonical readiness/
dependency model shared by the dashboard and the bundle-download API for
all three paper-deliverable bundles.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rulereveal.bundle_readiness import (
    BUNDLE_DEPENDENCIES,
    READINESS_BLOCKED,
    READINESS_INCOMPLETE,
    READINESS_READY,
    READINESS_STALE,
    RequiredComponent,
    bundle_id_from_manifest,
    core_matrix_bundle_status,
    core_matrix_blocking_reasons,
    detect_core_matrix_staleness,
    evaluate_bundle_readiness,
    matrix_bundle_checksums,
    upstream_bundle_blocking_reasons,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SEED_2099_RUN_ID = "seed_2099_cfg_8f11d6007bac"
MATRICES_ROOT = REPO_ROOT / "matrices"
MENU_RUN_DIR = REPO_ROOT / "data" / "generated" / "runs" / SEED_2099_RUN_ID

# The 18-agent demo matrix workspace (and the frozen menu run it validates
# against) are development fixtures, not shipped in the lean reviewer
# package; tests that read them skip cleanly there.
requires_repo_demo_matrices = pytest.mark.skipif(
    not (MATRICES_ROOT / SEED_2099_RUN_ID).is_dir() or not MENU_RUN_DIR.is_dir(),
    reason="repository demo matrix workspace / frozen run not present (lean reviewer package)",
)


@requires_repo_demo_matrices
def test_seed_2099_matrices_are_currently_demo_synthetic_and_paper_ineligible():
    # Empirically confirms the premise this whole feature is built on: the
    # currently-published seed-2099 bundle is structurally valid (the demo
    # generator always produces contract-valid data) but NOT paper-eligible
    # because it is demo_synthetic, not externally sourced.
    status = core_matrix_bundle_status(MATRICES_ROOT, SEED_2099_RUN_ID, MENU_RUN_DIR)
    assert status["matrices_dir_exists"] is True
    assert status["data_source"] == "demo_synthetic"
    assert status["final_paper_eligible"] is False


def test_core_matrix_bundle_status_missing_directory(tmp_path):
    status = core_matrix_bundle_status(tmp_path, "seed_9999_cfg_deadbeefdead", tmp_path / "no-such-menu-run")
    assert status["matrices_dir_exists"] is False
    assert status["valid"] is False
    assert status["final_paper_eligible"] is False


def test_matrix_bundle_checksums_missing_dir_is_empty(tmp_path):
    assert matrix_bundle_checksums(tmp_path / "nope") == {}


@requires_repo_demo_matrices
def test_matrix_bundle_checksums_computed_for_real_bundle():
    checksums = matrix_bundle_checksums(MATRICES_ROOT / SEED_2099_RUN_ID)
    assert "manifest.json" in checksums
    assert len(checksums["manifest.json"]) == 64


@requires_repo_demo_matrices
def test_bundle_id_from_manifest_reads_recorded_value():
    bundle_id = bundle_id_from_manifest(MATRICES_ROOT / SEED_2099_RUN_ID)
    assert bundle_id is not None
    assert len(bundle_id) > 0


def test_bundle_id_from_manifest_missing_dir_is_none(tmp_path):
    assert bundle_id_from_manifest(tmp_path / "nope") is None


def test_core_matrix_blocking_reasons_no_bundle_at_all():
    status = {"matrices_dir_exists": False}
    reasons = core_matrix_blocking_reasons(status)
    assert len(reasons) == 1
    assert "No matrix bundle is present" in reasons[0]


def test_core_matrix_blocking_reasons_demo_synthetic():
    status = {
        "matrices_dir_exists": True, "valid": True, "bundle_errors": [],
        "final_paper_eligible": False, "final_paper_ineligible_reason": "the following split(s) are not externally sourced: ['reference']",
    }
    reasons = core_matrix_blocking_reasons(status)
    assert len(reasons) == 1
    assert "not paper-eligible" in reasons[0]


def test_core_matrix_blocking_reasons_valid_and_eligible_is_empty():
    status = {"matrices_dir_exists": True, "valid": True, "bundle_errors": [], "final_paper_eligible": True}
    assert core_matrix_blocking_reasons(status) == []


def test_evaluate_readiness_blocked_when_matrices_not_eligible():
    core_status = {
        "matrices_dir_exists": True, "valid": True, "bundle_errors": [],
        "final_paper_eligible": False, "final_paper_ineligible_reason": "not externally sourced",
    }
    result = evaluate_bundle_readiness(
        bundle_type="main_results", core_matrix_status=core_status,
        required_components=[RequiredComponent("primary grid at B=8", present=True)],
    )
    assert result["readiness"] == READINESS_BLOCKED
    assert result["paper_eligible"] is False
    assert any("not paper-eligible" in r for r in result["blocking_reasons"])


def test_evaluate_readiness_incomplete_when_component_missing():
    core_status = {"matrices_dir_exists": True, "valid": True, "bundle_errors": [], "final_paper_eligible": True}
    result = evaluate_bundle_readiness(
        bundle_type="main_results", core_matrix_status=core_status,
        required_components=[
            RequiredComponent("primary grid at B=8", present=True),
            RequiredComponent("frozen primary threshold", present=False, detail="no threshold has been frozen"),
        ],
    )
    assert result["readiness"] == READINESS_INCOMPLETE
    assert result["missing_components"] == ["frozen primary threshold (no threshold has been frozen)"]
    assert result["completed_components"] == ["primary grid at B=8"]


def test_evaluate_readiness_ready_when_everything_present():
    core_status = {"matrices_dir_exists": True, "valid": True, "bundle_errors": [], "final_paper_eligible": True}
    result = evaluate_bundle_readiness(
        bundle_type="robustness", core_matrix_status=core_status,
        required_components=[RequiredComponent("bootstrap outputs", present=True)],
    )
    assert result["readiness"] == READINESS_READY
    assert result["paper_eligible"] is True
    assert result["blocking_reasons"] == []


def test_evaluate_readiness_stale_overrides_ready():
    core_status = {"matrices_dir_exists": True, "valid": True, "bundle_errors": [], "final_paper_eligible": True}
    result = evaluate_bundle_readiness(
        bundle_type="robustness", core_matrix_status=core_status,
        required_components=[RequiredComponent("bootstrap outputs", present=True)],
        stale_reasons=["matrix bundle file(s) changed since this bundle was built: ['reference_agents.csv']"],
    )
    assert result["readiness"] == READINESS_STALE
    assert result["paper_eligible"] is False


def test_evaluate_readiness_rejects_unknown_bundle_type():
    with pytest.raises(ValueError, match="bundle_type"):
        evaluate_bundle_readiness(bundle_type="not_a_bundle", core_matrix_status={}, required_components=[])


def test_llm_case_study_depends_on_main_results_in_dependency_table():
    assert BUNDLE_DEPENDENCIES["llm_case_study"]["depends_on_bundles"] == ["main_results"]
    assert BUNDLE_DEPENDENCIES["main_results"]["depends_on_bundles"] == []
    assert BUNDLE_DEPENDENCIES["robustness"]["depends_on_bundles"] == []


def test_upstream_bundle_blocking_reasons_unevaluated():
    reasons = upstream_bundle_blocking_reasons("main_results", None)
    assert len(reasons) == 1
    assert "not been evaluated" in reasons[0]


def test_upstream_bundle_blocking_reasons_not_ready():
    reasons = upstream_bundle_blocking_reasons("main_results", {"readiness": READINESS_INCOMPLETE})
    assert len(reasons) == 1
    assert "not ready" in reasons[0]


def test_upstream_bundle_blocking_reasons_ready_is_empty():
    assert upstream_bundle_blocking_reasons("main_results", {"readiness": READINESS_READY}) == []


def test_llm_case_study_readiness_blocked_by_upstream_main_results():
    core_status = {"matrices_dir_exists": True, "valid": True, "bundle_errors": [], "final_paper_eligible": True}
    upstream_reasons = upstream_bundle_blocking_reasons("main_results", {"readiness": READINESS_INCOMPLETE})
    result = evaluate_bundle_readiness(
        bundle_type="llm_case_study", core_matrix_status=core_status,
        required_components=[RequiredComponent("ingested LLM outputs", present=True)],
        upstream_blocking_reasons=upstream_reasons,
    )
    assert result["readiness"] == READINESS_BLOCKED
    assert any("main_results" in r for r in result["blocking_reasons"])


def test_detect_core_matrix_staleness_no_change():
    checksums = {"a.csv": "abc"}
    assert detect_core_matrix_staleness(checksums, dict(checksums)) == []


def test_detect_core_matrix_staleness_detects_change():
    recorded = {"a.csv": "abc", "b.csv": "def"}
    current = {"a.csv": "abc", "b.csv": "changed", "c.csv": "new"}
    reasons = detect_core_matrix_staleness(recorded, current)
    assert any("gained" in r and "c.csv" in r for r in reasons)
    assert any("changed" in r and "b.csv" in r for r in reasons)
