"""Bundles 02 and 03 must read ONE canonical cross-regime artifact.

Reported defect: 02_main_results carried cross-regime readiness fields
hard-coded to False even though 03_robustness already persisted a canonical
cross-regime result. Two bundles that compute (or assume) the same analysis
separately can publish disagreeing wrong-regime numbers.

Fixed at source: rulereveal.cross_regime_analysis owns the canonical
filename, the required-field contract, the loader, and the identity-binding
check. Both bundles' readiness derive from that one artifact -- no hard-coded
flags, and no recomputation during readiness or download.

Source of Truth Section 10 lists correct-/wrong-regime penalties under
02_main_results and the fuller wrong-regime tables under 03_robustness;
Section 12 keeps every Demo artifact demo_synthetic / not paper eligible.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rulereveal.cross_regime_analysis import (
    CANONICAL_CROSS_REGIME_FILENAME,
    CROSS_REGIME_REQUIRED_FIELDS,
    cross_regime_identity_mismatches,
    load_canonical_cross_regime,
)
from rulereveal.main_results_bundle import required_demo_main_results_components
from rulereveal.robustness_bundle import ROBUSTNESS_ARTIFACT_REQUIREMENTS
from rulereveal.server import ServerPaths, create_app
from tests.conftest import REPO_ROOT

RUN_ID = "seed_2099_cfg_8f11d6007bac"
ANALYSIS_REL = Path("results") / "demo_paper_bundle_analysis"


def _demo_robustness_analysis_present() -> bool:
    # Hash-named subdirs are DEMO analyses; "official" belongs to the
    # official track. These integration tests exercise the demo track, so
    # an official-only build must keep them skipped.
    root = REPO_ROOT / ANALYSIS_REL / RUN_ID / "robustness"
    return root.is_dir() and any(p.is_dir() and p.name != "official" for p in root.iterdir())


pytestmark = pytest.mark.skipif(
    not _demo_robustness_analysis_present(),
    reason="built Demo robustness analysis not present in this checkout",
)


@pytest.fixture(scope="module")
def repo_copy(tmp_path_factory) -> Path:
    """Isolated copy of the repo roots -- never the live ones, which other
    tests mutate and which must not be written by a test.

    Deliberately strips the External Core slot (matrices/_alt/<run_id>) and
    any Official-track robustness analysis after copying: this whole file's
    Demo/Official isolation tests are written against the scenario "only
    Demo data has ever been published/built here" (see e.g.
    test_official_cross_regime_cannot_be_satisfied_by_demo_data's own
    docstring, "External Core, which is unpublished here"). The live repo
    now legitimately has a published External core and a completed Official
    robustness build (a real, working Official pipeline run), so copying it
    verbatim would silently invalidate that premise -- stripping those two
    artifacts here restores the intended fixture scenario regardless of how
    far the live repo's own Official pipeline has since progressed.
    """
    root = tmp_path_factory.mktemp("cross_regime")
    for rel in (Path("data") / "generated", Path("matrices"), Path("results") / "j6", ANALYSIS_REL):
        shutil.copytree(REPO_ROOT / rel, root / rel, symlinks=True)
    alt_core = root / "matrices" / "_alt" / RUN_ID
    if alt_core.is_dir():
        shutil.rmtree(alt_core)
    official_robustness = root / ANALYSIS_REL / RUN_ID / "robustness" / "official"
    if official_robustness.is_dir():
        shutil.rmtree(official_robustness)
    return root


def _client(root: Path) -> TestClient:
    return TestClient(create_app(ServerPaths(
        data_root=root / "data" / "generated",
        matrices_root=root / "matrices",
        results_root=root / "results" / "j6",
    )))


def _analysis_dir(root: Path) -> Path:
    # Demo-track directory only (named by the Demo Core matrix bundle id) --
    # never the sibling "official" track directory, which may or may not be
    # present depending on the copied repo state.
    return next(d for d in (root / ANALYSIS_REL / RUN_ID / "robustness").iterdir() if d.name != "official")


def _component(body: dict, needle: str) -> str | None:
    for entry in body["completed_components"] + body["missing_components"]:
        if needle in entry:
            return entry
    return None


# --- One canonical artifact, shared -------------------------------------


def test_bundle02_and_bundle03_name_the_same_canonical_artifact():
    """The robustness artifact spec and the Bundle 02 loader must refer to
    one filename, not two coincidentally-equal literals."""
    assert CANONICAL_CROSS_REGIME_FILENAME in ROBUSTNESS_ARTIFACT_REQUIREMENTS
    spec = ROBUSTNESS_ARTIFACT_REQUIREMENTS[CANONICAL_CROSS_REGIME_FILENAME]
    assert spec["required_fields"] is CROSS_REGIME_REQUIRED_FIELDS, (
        "Bundle 03's field contract must BE the canonical one, not a copy that can drift"
    )


# --- Track-aware filenames (Official uses clean names, Demo keeps "_demo") --


def test_cross_regime_filename_is_track_aware():
    from rulereveal.cross_regime_analysis import (
        CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL,
        cross_regime_filename,
    )

    assert CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL == "cross_regime.json"
    assert cross_regime_filename() == CANONICAL_CROSS_REGIME_FILENAME
    assert cross_regime_filename(official=False) == CANONICAL_CROSS_REGIME_FILENAME
    assert cross_regime_filename(official=True) == CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL
    assert CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL != CANONICAL_CROSS_REGIME_FILENAME


def test_official_and_demo_robustness_requirements_share_components_not_just_filenames():
    """The Official track's artifact spec must be DERIVED from the Demo
    one (same components/required_fields objects), never an independently
    maintained copy that can silently drift on what a component requires."""
    from rulereveal.robustness_bundle import ROBUSTNESS_ARTIFACT_REQUIREMENTS_OFFICIAL

    assert len(ROBUSTNESS_ARTIFACT_REQUIREMENTS_OFFICIAL) == len(ROBUSTNESS_ARTIFACT_REQUIREMENTS)
    assert all("_demo" not in name for name in ROBUSTNESS_ARTIFACT_REQUIREMENTS_OFFICIAL), (
        "Official artifact filenames must never carry the Demo track's _demo suffix"
    )
    demo_specs = sorted(ROBUSTNESS_ARTIFACT_REQUIREMENTS.values(), key=lambda s: s["components"])
    official_specs = sorted(ROBUSTNESS_ARTIFACT_REQUIREMENTS_OFFICIAL.values(), key=lambda s: s["components"])
    assert demo_specs == official_specs


def test_load_canonical_cross_regime_is_track_aware(tmp_path):
    """official=True must read the clean filename, never fall back to (or
    get satisfied by) the Demo track's cross_regime_demo.json."""
    from rulereveal.cross_regime_analysis import CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL

    demo_payload = {f: "matched" if "matched" in f else "shifted" for f in CROSS_REGIME_REQUIRED_FIELDS}
    (tmp_path / CANONICAL_CROSS_REGIME_FILENAME).write_text(json.dumps(demo_payload), encoding="utf-8")

    # A Demo-only artifact must never satisfy an Official-track read.
    payload, reason = load_canonical_cross_regime(tmp_path, official=True)
    assert payload is None
    assert CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL in reason

    # Writing the Official-named file makes the Official-track read succeed,
    # independent of (and without disturbing) the Demo artifact above.
    official_payload = {**demo_payload, "final_paper_eligible": True}
    (tmp_path / CANONICAL_CROSS_REGIME_FILENAME_OFFICIAL).write_text(json.dumps(official_payload), encoding="utf-8")
    payload, reason = load_canonical_cross_regime(tmp_path, official=True)
    assert payload is not None and reason == ""
    assert payload["final_paper_eligible"] is True

    demo_read, _ = load_canonical_cross_regime(tmp_path)
    assert demo_read is not None and demo_read.get("final_paper_eligible") is not True


def test_both_bundles_report_cross_regime_from_the_saved_artifact(repo_copy):
    client = _client(repo_copy)
    demo02 = client.get(f"/api/runs/{RUN_ID}/paper-bundles/main-results/demo-readiness").json()
    demo03 = client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-readiness").json()
    assert _component(demo02, "cross-regime") in demo02["completed_components"]
    assert _component(demo03, "cross-regime") in demo03["completed_components"]


def test_bundle02_demo_cross_regime_is_not_hard_coded(repo_copy, tmp_path):
    """Removing the canonical artifact must flip Bundle 02's cross-regime
    component to missing -- proving it is derived, not a constant."""
    root = tmp_path / "case"
    for rel in (Path("data") / "generated", Path("matrices"), Path("results") / "j6", ANALYSIS_REL):
        shutil.copytree(repo_copy / rel, root / rel, symlinks=True)
    (_analysis_dir(root) / CANONICAL_CROSS_REGIME_FILENAME).unlink()

    body = _client(root).get(f"/api/runs/{RUN_ID}/paper-bundles/main-results/demo-readiness").json()
    entry = _component(body, "cross-regime")
    assert entry in body["missing_components"], entry
    assert CANONICAL_CROSS_REGIME_FILENAME in entry


def test_changing_the_canonical_artifact_invalidates_both_bundles_together(repo_copy, tmp_path):
    """One artifact, one truth: truncating it must make BOTH dependent
    readiness results report cross-regime missing, never just one."""
    root = tmp_path / "case"
    for rel in (Path("data") / "generated", Path("matrices"), Path("results") / "j6", ANALYSIS_REL):
        shutil.copytree(repo_copy / rel, root / rel, symlinks=True)
    path = _analysis_dir(root) / CANONICAL_CROSS_REGIME_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["shifted_suite_under_matched_weights"] = None
    path.write_text(json.dumps(payload), encoding="utf-8")

    client = _client(root)
    demo02 = client.get(f"/api/runs/{RUN_ID}/paper-bundles/main-results/demo-readiness").json()
    demo03 = client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-readiness").json()
    assert _component(demo02, "cross-regime") in demo02["missing_components"]
    assert _component(demo03, "cross-regime") in demo03["missing_components"]
    assert demo03["readiness"] == "incomplete"
    assert client.get(f"/api/runs/{RUN_ID}/paper-bundles/robustness/demo-download").status_code == 409


def test_cross_regime_readiness_binds_run_config_and_core_bundle(repo_copy, tmp_path):
    """Readiness is derived from identity, not mere file existence."""
    root = tmp_path / "case"
    for rel in (Path("data") / "generated", Path("matrices"), Path("results") / "j6", ANALYSIS_REL):
        shutil.copytree(repo_copy / rel, root / rel, symlinks=True)
    path = _analysis_dir(root) / CANONICAL_CROSS_REGIME_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["matrix_bundle_id"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")

    body = _client(root).get(f"/api/runs/{RUN_ID}/paper-bundles/main-results/demo-readiness").json()
    entry = _component(body, "cross-regime")
    assert entry in body["missing_components"]
    assert "Core bundle" in entry


def test_identity_mismatch_helper_flags_each_binding():
    payload = {"run_id": "r", "full_config_hash": "h", "matrix_bundle_id": "b"}
    assert cross_regime_identity_mismatches(payload, run_id="r", full_config_hash="h", matrix_bundle_id="b") == []
    assert cross_regime_identity_mismatches(payload, run_id="other", full_config_hash="h", matrix_bundle_id="b")
    assert cross_regime_identity_mismatches(payload, run_id="r", full_config_hash="other", matrix_bundle_id="b")
    assert cross_regime_identity_mismatches(payload, run_id="r", full_config_hash="h", matrix_bundle_id="other")


def test_loader_never_computes_and_reports_why(tmp_path):
    payload, reason = load_canonical_cross_regime(tmp_path)
    assert payload is None and CANONICAL_CROSS_REGIME_FILENAME in reason
    (tmp_path / CANONICAL_CROSS_REGIME_FILENAME).write_text("{}", encoding="utf-8")
    payload, reason = load_canonical_cross_regime(tmp_path)
    assert payload is None and "missing required field" in reason


def test_demo_components_expose_cross_regime_and_default_to_absent():
    """The Demo component list must include cross-regime, and must not
    default it to satisfied."""
    names = [c.name for c in required_demo_main_results_components(None, figures_generated=False)]
    assert any("cross-regime" in n for n in names)
    component = next(c for c in required_demo_main_results_components(None, figures_generated=False)
                     if "cross-regime" in c.name)
    assert component.present is False


def test_cross_regime_presence_alone_does_not_make_bundle02_ready(repo_copy):
    """Section 10's other Bundle 02 requirements still gate readiness."""
    body = _client(repo_copy).get(f"/api/runs/{RUN_ID}/paper-bundles/main-results/demo-readiness").json()
    assert _component(body, "cross-regime") in body["completed_components"]
    assert body["readiness"] != "ready", "cross-regime alone must not unlock Bundle 02"
    assert body["missing_components"], "other required components must still be reported"


# --- Demo / Official isolation ------------------------------------------


def test_official_cross_regime_cannot_be_satisfied_by_demo_data(repo_copy):
    """A Demo-built cross-regime artifact must never satisfy the Official
    track: Official resolves the External Core, which is unpublished here."""
    body = _client(repo_copy).get(f"/api/runs/{RUN_ID}/paper-bundles/main-results/readiness").json()
    entry = _component(body, "cross-regime")
    assert entry in body["missing_components"], entry
    assert "External" in entry or "external" in entry


def test_official_main_results_never_becomes_paper_eligible_from_demo_data(repo_copy):
    body = _client(repo_copy).get(f"/api/runs/{RUN_ID}/paper-bundles/main-results/readiness").json()
    assert body["paper_eligible"] is False
    assert body["readiness"] in ("blocked", "incomplete")


def test_demo_readiness_never_claims_paper_eligibility(repo_copy):
    client = _client(repo_copy)
    for segment in ("main-results", "robustness"):
        body = client.get(f"/api/runs/{RUN_ID}/paper-bundles/{segment}/demo-readiness").json()
        assert body["paper_eligible"] is False
        assert body["artifact_class"] == "demo"
        assert body["official_result"] is False


def test_demo_analysis_artifacts_are_labeled_not_paper_eligible(repo_copy):
    """Every persisted Demo robustness artifact carries its Demo labels."""
    analysis_dir = _analysis_dir(repo_copy)
    for filename in ROBUSTNESS_ARTIFACT_REQUIREMENTS:
        payload = json.loads((analysis_dir / filename).read_text(encoding="utf-8"))
        if isinstance(payload, list):
            continue
        assert payload.get("final_paper_eligible") is False, f"{filename} lost its not-paper-eligible label"
        assert payload.get("data_source") == "demo_synthetic", f"{filename} lost its demo_synthetic label"
