"""Regression tests for the "Freeze Primary Threshold" button in the Demo
Main Results workflow.

Reported defect: a Demo Core calibration that satisfies the confirmed
primary rule (budget 8, tolerance 0.05, threshold 0.500, accepted 11 of 13,
accepted-calibration MAE 0.008, minimum accepted 10, status "Eligible
threshold found (not yet frozen)") showed **Freeze Primary Threshold
disabled** with no visible reason.

Root cause (frontend only): ``identityLabelsRowHtml`` renders the "Frozen
threshold ID" row inside ``loadCalibration``'s innerHTML, which runs BEFORE
``loadFrozenThreshold`` has fetched the result's actual threshold state. It
therefore read a ``state.frozenThreshold`` that was still ``null`` on a
fresh load (or belonged to the PREVIOUSLY viewed result) and unconditionally
printed "not yet frozen". ``loadFrozenThreshold`` then correctly discovered
the threshold WAS already frozen -- as the Demo Main Results workflow's own
``study.freeze_all_eligible`` step leaves it -- and disabled the button,
putting the reason only in a ``title`` tooltip. The panel contradicted
itself and the disable looked like a bug.

Nothing in the backend gates a Demo freeze: demo/synthetic source data only
makes the OUTPUT demo-classed and never paper-eligible. The tests below
prove both halves -- the DOM behaviour and the backend freeze/binding/
test-evaluation gating -- against a real demo_synthetic matrix bundle.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rulereveal.demo_matrices import generate_demo_matrices
from rulereveal.j2_data import load_rule_reveal_data
from rulereveal.j6 import (
    compute_or_get_calibration_analysis,
    freeze_threshold,
    run_experiment,
    run_test_evaluation,
)
from rulereveal.schemas import (
    CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    MIN_ACCEPTED_CALIBRATION_COUNT,
)
from rulereveal.server import DASHBOARD_HTML_PATH
from rulereveal.study import stage_a_provenance
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
JS_HARNESS = REPO_ROOT / "tests" / "js" / "dashboard_freeze_threshold_gate.mjs"


def _html() -> str:
    return DASHBOARD_HTML_PATH.read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# Frontend: the actual reported defect
# --------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required to run the DOM harness")
def test_js_dom_harness_freeze_button_enabled_for_eligible_demo_calibration():
    """Runs the real dashboard <script> against the exact reported Demo
    calibration and drives the freeze workflow end to end."""
    result = subprocess.run(
        ["node", str(JS_HARNESS), str(REPO_ROOT)], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, f"DOM harness failed:\n{result.stdout}\n{result.stderr}"
    for expected in (
        "PASS eligible, unfrozen Demo calibration leaves Freeze ENABLED",
        "PASS clicking Freeze POSTs a freeze request",
        "PASS freeze binds the exact calibration analysis and confirmed tolerance",
        "PASS the gate reason is rendered BESIDE the button, not tooltip-only",
        "PASS Frozen threshold ID row shows the real id, never a stale 'not yet frozen'",
        "PASS navigating to an unfrozen result re-enables Freeze and clears the reason",
    ):
        assert expected in result.stdout, f"missing check {expected!r} in:\n{result.stdout}"


def test_frozen_threshold_id_row_is_addressable_and_never_asserts_from_unloaded_state():
    html = _html()
    assert 'id="calibration-frozen-threshold-id-cell"' in html, (
        "the Frozen threshold ID cell needs an id so loadFrozenThreshold can correct it "
        "once the real threshold state arrives"
    )
    match = re.search(r"function frozenThresholdIdLabel\(\) \{.*?\n\}", html, re.DOTALL)
    assert match, "frozenThresholdIdLabel is missing"
    label = match.group(0)
    assert "checking" in label, (
        "before the threshold state loads the row must say it is still checking -- "
        "never assert 'not yet frozen' from an unloaded state"
    )
    assert "state.frozenThreshold = null" in html, (
        "loadCalibration must clear the previous result's frozen-threshold state"
    )


def test_freeze_gate_reason_is_rendered_beside_the_button_not_only_as_a_tooltip():
    html = _html()
    assert 'id="freeze-gate-reason"' in html, "the freeze gate needs a visible reason element"
    match = re.search(r"function setFreezeGate\(reason\) \{.*?\n\}", html, re.DOTALL)
    assert match, "setFreezeGate is missing"
    gate = match.group(0)
    assert "btn.disabled = Boolean(reason)" in gate, "the button must be disabled only when a reason exists"
    assert "note.textContent = reason" in gate, "the reason must be written into the visible element"
    assert "note.hidden = !reason" in gate


def test_freeze_button_is_never_disabled_outside_the_single_gate_helper():
    """Every enable/disable of the freeze button must go through
    setFreezeGate, so a disable can never happen without a stated reason."""
    html = _html()
    offenders = [
        line.strip()
        for line in html.splitlines()
        if re.search(r"freezeBtn\s*\.\s*disabled|freeze-threshold-btn\"\)\.disabled", line)
    ]
    assert offenders == [], f"freeze button disabled outside setFreezeGate: {offenders}"


def test_dashboard_never_gates_freezing_on_demo_synthetic_source_data():
    """Demo/synthetic status may mark output as not paper-eligible; it must
    never be a condition on the freeze control."""
    html = _html()
    match = re.search(r"async function loadFrozenThreshold\(.*?\n\}\n", html, re.DOTALL)
    assert match, "loadFrozenThreshold is missing"
    body = match.group(0)
    for token in ("demo_synthetic", "matrix_data_source", "data_source"):
        assert token not in body, f"loadFrozenThreshold must not gate on {token}"
    setter = re.search(r"function setFreezeGate\(reason\) \{.*?\n\}", html, re.DOTALL).group(0)
    for token in ("demo_synthetic", "data_source"):
        assert token not in setter


# --------------------------------------------------------------------------
# Backend: the freeze itself, over a real demo_synthetic bundle
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def demo_menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("freeze_gate_menus")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            # 120 menus is the smallest bank at which the maintained demo
            # agent population reproduces the REPORTED eligible calibration
            # (threshold 0.500, 11 accepted of 13, >= 10 accepted, accepted
            # MAE well under 0.05) rather than abstaining.
            "--output-dir", str(data_dir), "--seed", "70707", "--num-menus", "120", "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture(scope="module")
def demo_matrix_run_dir(tmp_path_factory, demo_menu_run_dir) -> Path:
    matrix_dir = tmp_path_factory.mktemp("freeze_gate_matrices") / demo_menu_run_dir.name
    generate_demo_matrices(demo_menu_run_dir, matrix_dir)
    return matrix_dir


@pytest.fixture(scope="module")
def demo_calibration(tmp_path_factory, demo_menu_run_dir, demo_matrix_run_dir):
    """A real, computed Demo calibration analysis at the confirmed primary
    tolerance -- the Demo Main Results shape (budget 8, rulereveal_direct,
    subset / matched_deployment, action / graded)."""
    results_root = tmp_path_factory.mktemp("freeze_gate_results")
    config = {
        "menu_run_dir": str(demo_menu_run_dir), "matrix_run_dir": str(demo_matrix_run_dir),
        "output_dir": str(results_root), "domain": "subset",
        "deployment_condition": "matched_deployment", "distance_type": "action",
        "mode": "graded", "budget_max": 8, "seed": 0,
        "methods": [{"name": "rulereveal_direct"}],
    }
    result_dir = run_experiment(config)
    data = load_rule_reveal_data(demo_menu_run_dir, demo_matrix_run_dir)
    saved_config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
    # The same provenance the server and the batch workflow build, so the
    # frozen artifact's identity bindings are the real ones.
    provenance = stage_a_provenance(result_dir, str(result_dir.relative_to(results_root)), saved_config)
    analysis = compute_or_get_calibration_analysis(
        result_dir, "rulereveal_direct", data, "subset", "matched_deployment",
        provenance, CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    )
    assert analysis["status"] == "computed", analysis
    return {
        "result_dir": result_dir, "analysis": analysis, "data": data,
        "matrix_run_dir": demo_matrix_run_dir,
    }


def test_demo_bundle_is_demo_synthetic(demo_matrix_run_dir):
    manifest = json.loads((demo_matrix_run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_source"] == "demo_synthetic"


def test_eligible_demo_calibration_meets_the_confirmed_primary_rule(demo_calibration):
    """The reported calibration: budget 8, tolerance 0.05, threshold 0.500,
    11 accepted of 13, minimum accepted 10, accepted MAE well within 0.05 --
    "Eligible threshold found (not yet frozen)"."""
    analysis = demo_calibration["analysis"]
    suggested = analysis["suggested_threshold"]
    assert suggested["status"] == "threshold_found", suggested
    assert analysis["num_calibration_agents"] == 13
    assert suggested["threshold"] == 0.5
    assert suggested["num_accepted"] == 11
    assert suggested["num_abstained"] == 2
    assert analysis["budget"] == 8
    assert suggested["maximum_calibration_mae"] == CONFIRMED_CALIBRATION_MAE_TOLERANCE
    assert suggested["minimum_accepted_count"] == MIN_ACCEPTED_CALIBRATION_COUNT
    assert suggested["num_accepted"] >= MIN_ACCEPTED_CALIBRATION_COUNT
    assert suggested["calibration_accepted_mae"] <= CONFIRMED_CALIBRATION_MAE_TOLERANCE


def test_demo_synthetic_data_does_not_block_freezing(demo_calibration):
    """The reported requirement: a current Demo calibration at budget 8 and
    tolerance 0.05 is freezable, and the freeze is demo-classed rather than
    refused."""
    analysis = demo_calibration["analysis"]
    frozen = freeze_threshold(
        analysis["analysis_dir"], analysis["calibration_analysis_id"], CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    )
    assert frozen["status"] == "frozen"
    assert frozen["rule_status"] == "confirmed_primary"
    assert frozen["already_frozen"] is False


def test_freeze_binds_dataset_result_configuration_and_calibration_analysis(demo_calibration):
    analysis = demo_calibration["analysis"]
    saved = json.loads((analysis["analysis_dir"] / "calibration_analysis.json").read_text(encoding="utf-8"))
    frozen = freeze_threshold(
        analysis["analysis_dir"], analysis["calibration_analysis_id"], CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    )
    # Bound to the exact Demo Core dataset...
    assert frozen["calibration_registry_checksum"] == saved["calibration_registry_checksum"]
    assert frozen["reference_registry_checksum"] == saved["reference_registry_checksum"]
    assert frozen["matrix_bundle_checksum"] == saved["matrix_bundle_checksum"]
    # ...the selected-menu result...
    assert frozen["selected_menu_checksum"] == saved["selected_menu_checksum"]
    assert frozen["result_id"] == saved["result_id"]
    assert frozen["menu_run_id"] == saved["menu_run_id"]
    # ...the configuration...
    assert (frozen["budget"], frozen["domain"], frozen["deployment_condition"]) == (8, "subset", "matched_deployment")
    assert (frozen["distance_type"], frozen["distance_mode"], frozen["method"]) == ("action", "graded", "rulereveal_direct")
    # ...the calibration analysis, and the confirmed-primary track.
    assert frozen["calibration_analysis_id"] == analysis["calibration_analysis_id"]
    assert frozen["rule_status"] == "confirmed_primary"
    assert frozen["maximum_calibration_mae"] == CONFIRMED_CALIBRATION_MAE_TOLERANCE
    assert frozen["minimum_accepted_count"] == MIN_ACCEPTED_CALIBRATION_COUNT


def test_test_evaluation_is_blocked_until_the_freeze_succeeds(demo_calibration):
    """Test evaluation needs the frozen artifact -- it can never run from a
    calibration analysis alone."""
    analysis = demo_calibration["analysis"]
    never_frozen_dir = analysis["analysis_dir"] / "thresholds" / ("0" * 64)
    with pytest.raises(Exception):
        run_test_evaluation(
            demo_calibration["result_dir"], "rulereveal_direct", never_frozen_dir, "0" * 64,
            demo_calibration["data"], "subset", "matched_deployment",
        )


def test_frozen_threshold_is_usable_only_by_the_matching_demo_test_evaluation(demo_calibration):
    analysis = demo_calibration["analysis"]
    frozen = freeze_threshold(
        analysis["analysis_dir"], analysis["calibration_analysis_id"], CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    )
    evaluation = run_test_evaluation(
        demo_calibration["result_dir"], "rulereveal_direct", frozen["threshold_dir"],
        frozen["frozen_threshold_id"], demo_calibration["data"], "subset", "matched_deployment",
    )
    # The evaluation is bound to exactly this frozen threshold and this
    # Demo dataset -- not to "whatever threshold is latest".
    assert evaluation["frozen_threshold_id"] == frozen["frozen_threshold_id"]
    assert evaluation["frozen_threshold"] == frozen["threshold"]
    assert evaluation["calibration_analysis_id"] == frozen["calibration_analysis_id"]
    assert evaluation["result_id"] == frozen["result_id"]

    # A different domain/deployment pairing is a different coordinate and
    # must not be evaluable under this threshold.
    with pytest.raises(Exception):
        run_test_evaluation(
            demo_calibration["result_dir"], "rulereveal_direct", frozen["threshold_dir"],
            frozen["frozen_threshold_id"], demo_calibration["data"], "scheduling", "matched_deployment",
        )
