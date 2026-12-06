"""Tests for the tie-validation audit deliverable (bundle 07).

Offline tests cover the verdict logic, overlay mechanics, sampling
consistency, and bundle determinism. Live-store tests validate the published
bundle: the historical witness must support all three manuscript values, the
current default must not, and every differing witness action must be proven
co-optimal from the Seed-derived tie structure.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from rulereveal import tie_validation as tv


def test_support_verdicts_historical_values_supported():
    results = {
        "wrong_regime_penalty_scheduling_action_b16": 2.0204081641025456,
        "residual_ratio_scheduling_random": 112.25058278752137,
        "baseline_ratio_low": 53.18,
        "baseline_ratio_high": 233.82,
    }
    support = tv._support_verdicts(results)
    assert support["wrong_regime_penalty_scheduling_action_b16"]["supported"]
    assert support["residual_ratio_scheduling_random"]["supported"]
    assert support["baseline_ratio_range_scheduling"]["supported"]
    assert support["baseline_ratio_range_scheduling"]["computed_formatted"] == "53.18-233.82"


def test_support_verdicts_current_default_not_supported():
    results = {
        "wrong_regime_penalty_scheduling_action_b16": 2.0851063840200177,
        "residual_ratio_scheduling_random": 113.48500000674234,
        "baseline_ratio_low": 53.67,
        "baseline_ratio_high": 237.46,
    }
    support = tv._support_verdicts(results)
    assert not support["wrong_regime_penalty_scheduling_action_b16"]["supported"]
    assert not support["residual_ratio_scheduling_random"]["supported"]
    assert not support["baseline_ratio_range_scheduling"]["supported"]


def test_support_verdicts_tolerate_degenerate_none():
    support = tv._support_verdicts({
        "wrong_regime_penalty_scheduling_action_b16": None,
        "residual_ratio_scheduling_random": None,
        "baseline_ratio_low": None,
        "baseline_ratio_high": None,
    })
    assert not any(entry["supported"] for entry in support.values())


def _cells():
    return [
        {"bank": "candidate", "agent_index": 1, "menu_id": "M-1",
         "consistency_group": "g1", "selected_action": "a",
         "co_optimal_actions": ["a", "b"],
         "co_optimal_features": [[1.0, 2.0], [2.0, 1.0]]},
        {"bank": "candidate", "agent_index": 2, "menu_id": "M-1",
         "consistency_group": "g1", "selected_action": "a",
         "co_optimal_actions": ["a", "b"],
         "co_optimal_features": [[1.0, 2.0], [2.0, 1.0]]},
        {"bank": "candidate", "agent_index": 3, "menu_id": "M-2",
         "consistency_group": "g2", "selected_action": "x",
         "co_optimal_actions": ["x", "y", "z"],
         "co_optimal_features": [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]},
    ]


def test_sample_overlays_resolve_consistency_groups_identically():
    for k in range(6):
        overlay = tv._sample_overlays(_cells(), k)
        picks = {}
        for cell in _cells():
            key = (cell["bank"], cell["agent_index"], cell["menu_id"])
            picks[key] = overlay.get(key, cell["selected_action"])
        # both g1 members must resolve to the same action
        assert picks[("candidate", 1, "M-1")] == picks[("candidate", 2, "M-1")]
        for action, cell in zip(picks.values(), _cells()):
            assert action in cell["co_optimal_actions"]


def test_sample_overlays_deterministic_per_index():
    assert tv._sample_overlays(_cells(), 3) == tv._sample_overlays(_cells(), 3)


def test_overlay_frames_only_touches_named_cells():
    base = {"candidate": pd.DataFrame({"agent_id": ["A", "B"], "M-1": ["a", "a"], "M-2": ["x", "y"]})}
    out = tv._overlay_frames(base, {("candidate", 0, "M-1"): "b"})
    assert out["candidate"].iat[0, 1] == "b"
    assert out["candidate"].iat[1, 1] == "a"
    assert out["candidate"].iat[0, 2] == "x"
    # the base frames are untouched (audit overlay never mutates the Core)
    assert base["candidate"].iat[0, 1] == "a"


def _tiny_report():
    results = {
        "wrong_regime_penalty_scheduling_action_b16": 2.02,
        "residual_ratio_scheduling_random": 112.3,
        "baseline_ratios": {"kcenter_menu_diversity": 233.8},
        "baseline_ratio_low": 53.2,
        "baseline_ratio_high": 233.8,
        "suite_jaccard_b4": 1.0,
        "suite_jaccard_b8": 1.0,
        "degenerate_rulereveal_residual": False,
    }
    return {
        "schema_version": "1.0",
        "artifact": "tie_validation",
        "run_id": "seed_2099_cfg_8f11d6007bac",
        "inputs": {"core_matrices_sha256": "0" * 64},
        "scientific_input_binding": {
            "verified": True,
            "seed_scientific_fingerprint": "1" * 64,
            "tie_structure_scientific_sha256": "2" * 64,
            "combined_fingerprint": "3" * 64,
            "witness_file_sha256": "4" * 64,
            "note": "",
        },
        "governing_statement": tv.GOVERNING_STATEMENT,
        "witness_check": {
            "witness_cells": 3, "aligned": True, "n_differing": 1,
            "every_differing_action_co_optimal": True,
            "realization_source": "preserved historical Core",
        },
        "scenarios": {
            "current_default": {"results": results, "support": tv._support_verdicts(results)},
            "historical_witness": {"results": results, "support": tv._support_verdicts(results)},
            "consistent_resolution_samples": {
                "samples": [{"sample_index": 0, "overlay_cells": 0, "results": results}],
            },
        },
        "notes": "",
    }


def test_bundle_bytes_deterministic_and_manifest_checksums_match():
    report = _tiny_report()
    a = tv.build_tie_validation_bundle_bytes(report, source_snapshot="s" * 64)
    b = tv.build_tie_validation_bundle_bytes(report, source_snapshot="s" * 64)
    assert a == b
    with zipfile.ZipFile(io.BytesIO(a)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["bundle_type"] == "tie_validation"
        import hashlib

        for name, digest in manifest["files"].items():
            assert hashlib.sha256(zf.read(name)).hexdigest() == digest
        md = zf.read("tie_validation_report.md").decode("utf-8")
        assert "preserved historical realization does" in md


def test_markdown_contains_governing_statement():
    md = tv._report_markdown(_tiny_report())
    for line in tv.GOVERNING_STATEMENT.strip().splitlines():
        assert line in md


@pytest.mark.skipif(
    os.environ.get("RULEREVEAL_TEST_USE_CONFIGURED_STORE") != "1",
    reason="live-store bundle validation needs the configured artifact store",
)
def test_stored_tie_validation_bundle_supports_paper_values():
    from rulereveal.artifact_store import ArtifactStore

    store = ArtifactStore(None)
    run_id = "seed_2099_cfg_8f11d6007bac"
    stored = store.try_resolve("Output", run_id, tv.TIE_VALIDATION_BUNDLE_FILENAME)
    if stored is None:
        pytest.skip("tie-validation bundle not yet published for this run")
    with zipfile.ZipFile(stored) as zf:
        report = json.loads(zf.read("tie_validation_report.json"))
    wc = report["witness_check"]
    assert wc["aligned"] and wc["n_differing"] == 26
    assert wc["every_differing_action_co_optimal"]
    witness_support = report["scenarios"]["historical_witness"]["support"]
    assert all(entry["supported"] for entry in witness_support.values())
    current_support = report["scenarios"]["current_default"]["support"]
    assert not any(entry["supported"] for entry in current_support.values())
    # sampled scenarios must be labeled sampled, never certified
    desc = report["scenarios"]["consistent_resolution_samples"]["description"]
    assert "not" in desc and "certified" in desc
