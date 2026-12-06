"""Tests for rulereveal.validation_report: the presentation-only grouping,
labeling, and summarization layer over validate_generation_config's and
evaluate_run_requirements's exact structured output.

The critical property this module must preserve is a pure passthrough of
validation outcomes: grouping, labeling, and reordering checks for display
must never change how many checks exist, their requirement identity,
targets, actual values, statuses, or the overall valid/freeze result.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from rulereveal.generation_validation import validate_generation_config
from rulereveal.run_requirements import evaluate_run_requirements
from rulereveal.schemas import BANKS, DOMAINS
from rulereveal.validation_report import (
    build_postgeneration_report,
    build_pregeneration_report,
    format_domain_bank,
    humanize_label,
)
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"


@pytest.fixture(scope="module")
def small_run_dir(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("validation_report_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "77001", "--num-menus", "6", "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture(scope="module")
def pregeneration_validation():
    return validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, 2029, runs_root=None)


@pytest.fixture(scope="module")
def postgeneration_result(small_run_dir):
    return evaluate_run_requirements(small_run_dir)


# --- humanize_label / format_domain_bank -----------------------------------------


def test_humanize_label_replaces_known_internal_tokens():
    assert humanize_label("candidate_standard") == "standard candidate"
    assert humanize_label("candidate_stress") == "stress candidate"
    assert humanize_label("deployment_template") == "paired deployment template"
    assert humanize_label("risk_range") == "item-risk range"
    assert humanize_label("deadline_range") == "deadline range"


def test_humanize_label_generically_humanizes_unknown_snake_case():
    assert humanize_label("some_new_field") == "some new field"


def test_humanize_label_leaves_plain_text_and_numbers_untouched():
    assert humanize_label("500") == "500"
    assert humanize_label("Seed is a valid integer") == "Seed is a valid integer"
    assert humanize_label("60.7%") == "60.7%"


def test_format_domain_bank_labels():
    assert format_domain_bank("subset", "candidate") == "Subset selection — Candidate"
    assert format_domain_bank("subset", None) == "Subset selection"
    assert format_domain_bank(None, None) == "—"


# --- Pre-generation report: regression (counts/statuses never change) -----------


def test_pregeneration_report_preserves_check_count(pregeneration_validation):
    report = build_pregeneration_report(pregeneration_validation)
    total_in_sections = sum(len(s["checks"]) for s in report["sections"])
    assert total_in_sections == len(pregeneration_validation["checks"])
    assert report["summary"]["total"] == len(pregeneration_validation["checks"])


def test_pregeneration_report_preserves_requirement_identity_target_actual_status(pregeneration_validation):
    report = build_pregeneration_report(pregeneration_validation)
    by_requirement = {c["requirement"]: c for s in report["sections"] for c in s["checks"]}
    assert set(by_requirement) == {c["requirement"] for c in pregeneration_validation["checks"]}
    for original in pregeneration_validation["checks"]:
        grouped = by_requirement[original["requirement"]]
        assert grouped["target"] == original["target"]
        assert grouped["actual"] == original["actual"]
        assert grouped["status"] == original["status"]
        assert grouped["explanation"] == original["explanation"]


def test_pregeneration_report_preserves_overall_valid(pregeneration_validation):
    report = build_pregeneration_report(pregeneration_validation)
    assert report["summary"]["valid"] == pregeneration_validation["valid"]


def test_pregeneration_report_no_checks_dropped_to_other_bucket(pregeneration_validation):
    # Every check the current validator produces is classified by a named
    # section rule; "Other checks" existing at all would mean a check isn't
    # covered by the documented grouping.
    report = build_pregeneration_report(pregeneration_validation)
    titles = [s["title"] for s in report["sections"]]
    assert "Other checks" not in titles


def test_pregeneration_report_expected_sections_present(pregeneration_validation):
    report = build_pregeneration_report(pregeneration_validation)
    titles = {s["title"] for s in report["sections"]}
    assert titles == {
        "Configuration files", "Bank structure", "Distribution shifts",
        "Parameter validity", "Reproducibility",
    }


def test_pregeneration_report_summary_counts_match_pass_fail_tally(pregeneration_validation):
    report = build_pregeneration_report(pregeneration_validation)
    checks = pregeneration_validation["checks"]
    assert report["summary"]["passed"] == sum(1 for c in checks if c["status"] == "pass")
    assert report["summary"]["failed"] == sum(1 for c in checks if c["status"] == "fail")
    assert report["summary"]["warned"] == sum(1 for c in checks if c["status"] == "warn")


def test_pregeneration_report_needs_attention_is_only_fail_and_warn(pregeneration_validation):
    report = build_pregeneration_report(pregeneration_validation)
    for c in report["needs_attention"]:
        assert c["status"] in ("fail", "warn")


def test_pregeneration_report_fails_shown_before_warns():
    # Build a synthetic validation dict with a warn followed by a fail to
    # confirm ordering doesn't just preserve original list order.
    synthetic = {
        "valid": False,
        "predicted_run_id": "seed_1_cfg_000000000000",
        "configuration_hash": "0" * 64,
        "existing_run": None,
        "checks": [
            {"requirement": "A", "target": "t", "actual": "a", "status": "warn", "explanation": "e"},
            {"requirement": "B", "target": "t", "actual": "a", "status": "fail", "explanation": "e"},
        ],
    }
    report = build_pregeneration_report(synthetic)
    statuses = [c["status"] for c in report["needs_attention"]]
    assert statuses == ["fail", "warn"]


def test_pregeneration_report_plain_language_labels_hide_raw_snake_case(pregeneration_validation):
    report = build_pregeneration_report(pregeneration_validation)
    for section in report["sections"]:
        for c in section["checks"]:
            for raw_token in ("candidate_standard", "candidate_stress", "deployment_template", "risk_range", "deadline_range"):
                assert raw_token not in c["display_requirement"], (raw_token, c["display_requirement"])
            # Raw requirement is still available for technical-detail disclosure.
            assert "requirement" in c


# --- Post-generation report: regression (counts/statuses never change) ----------


def test_postgeneration_report_preserves_check_count(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    total = (
        sum(len(s["checks"]) for s in report["sections"])
        + len(report["oracle_size_comparison"])
        + len(report["paired_deployment_shift"]) * 2  # action-change + size-change check per domain
        + len(report["empty_oracle_share"])  # one check per bank
    )
    assert total == len(postgeneration_result["checks"])
    assert report["summary"]["total"] == len(postgeneration_result["checks"])


def test_postgeneration_report_preserves_requirement_identity_target_actual_status(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    grouped_checks = [c for s in report["sections"] for c in s["checks"]] + report["oracle_size_comparison"]

    def _key(c):
        return (c["requirement"], c.get("domain"), c.get("bank"))

    grouped_by_key = {_key(c): c for c in grouped_checks}
    original_by_key = {_key(c): c for c in postgeneration_result["checks"]}
    new_dedicated_table_requirements = {
        "Paired oracle-action change rate", "Paired oracle-size change rate", "Empty-oracle share",
    }
    original_by_key = {
        key: c for key, c in original_by_key.items() if key[0] not in new_dedicated_table_requirements
    }
    assert set(grouped_by_key) == set(original_by_key)
    for key, original in original_by_key.items():
        grouped = grouped_by_key[key]
        assert grouped["target"] == original["target"]
        assert grouped["actual"] == original["actual"]
        assert grouped["status"] == original["status"]
        assert grouped["explanation"] == original["explanation"]


def test_postgeneration_report_preserves_overall_valid(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    assert report["summary"]["valid"] == postgeneration_result["valid"]


def test_postgeneration_report_freeze_eligible_is_independent_of_active_valid():
    # A synthetic "active" result that passes, but freeze_eligible explicitly
    # forced False -- proving the report never derives freeze eligibility
    # from the active checks itself.
    synthetic = {"valid": True, "profile": {}, "checks": []}
    report = build_postgeneration_report(synthetic, freeze_eligible=False)
    assert report["summary"]["valid"] is True
    assert report["summary"]["freeze_eligible"] is False
    assert "does not qualify" in report["summary"]["freeze_message"]


def test_postgeneration_report_expected_sections_present(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    titles = {s["title"] for s in report["sections"]}
    assert titles == {
        "Bank sizes and composition", "Menu quality", "Pairing and controlled shifts",
        "Integrity and reproducibility",
    }


def test_postgeneration_report_oracle_comparison_has_exactly_six_rows(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    assert len(report["oracle_size_comparison"]) == 6
    assert all(c["requirement"] == "Largest oracle-action-size share" for c in report["oracle_size_comparison"])


def test_postgeneration_report_six_bank_overview_has_all_domain_bank_combinations(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    combos = {(r["domain"], r["bank"]) for r in report["six_bank_overview"]}
    assert combos == {(d, b) for d in DOMAINS for b in BANKS}
    assert len(report["six_bank_overview"]) == 6


def test_postgeneration_report_six_bank_overview_values_come_from_checks_not_recomputed(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    checks_by_domain_bank_req = {
        (c["domain"], c["bank"], c["requirement"]): c for c in postgeneration_result["checks"] if c.get("domain") and c.get("bank")
    }
    for row in report["six_bank_overview"]:
        count_req = {
            "candidate": "Candidate menu count", "matched_deployment": "Matched deployment menu count",
            "shifted_deployment": "Shifted deployment menu count",
        }[row["bank"]]
        original = checks_by_domain_bank_req[(row["domain"], row["bank"], count_req)]
        assert row["menu_count"] == original["actual"]
        share_req = checks_by_domain_bank_req.get((row["domain"], row["bank"], "Largest oracle-action-size share"))
        if share_req is not None:
            assert row["largest_oracle_size_share"] == share_req["actual"]


def test_postgeneration_report_paired_deployment_shift_table(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    rows = report["paired_deployment_shift"]
    assert {row["domain"] for row in rows} == set(DOMAINS)
    for row in rows:
        assert set(row.keys()) == {
            "domain", "display_domain", "valid_pairs", "display_valid_pairs",
            "oracle_action_changed_count", "oracle_action_changed_rate", "display_oracle_action_changed",
            "oracle_size_changed_count", "oracle_size_changed_rate", "display_oracle_size_changed",
            "pairing_problems", "display_pairing_problems", "status",
        }
        assert row["status"] in ("pass", "fail")
        original = postgeneration_result["paired_deployment_shift"]
        source = next(r for r in original if r["domain"] == row["domain"])
        assert row["valid_pairs"] == source["valid_pairs"]
        assert row["oracle_action_changed_count"] == source["oracle_action_changed_count"]
        assert row["oracle_size_changed_count"] == source["oracle_size_changed_count"]


def test_postgeneration_report_empty_oracle_share_table_has_six_rows(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    rows = report["empty_oracle_share"]
    assert len(rows) == 6
    combos = {(row["domain"], row["bank"]) for row in rows}
    assert combos == {(d, b) for d in DOMAINS for b in BANKS}
    for row in rows:
        assert set(row.keys()) == {
            "domain", "bank", "display_domain", "display_bank", "empty_oracle_count", "total_menus",
            "share", "display_share", "required_max_share", "display_required", "status",
        }
        assert row["status"] in ("pass", "fail")


def test_postgeneration_report_six_bank_status_reflects_worst_check_for_that_bank(postgeneration_result, small_run_dir, tmp_path):
    import json
    import shutil

    import pandas as pd

    from rulereveal.generators.common import sha256_of_file

    # load_and_validate_run_manifest checks manifest["run_id"] against the
    # directory *name* itself -- keep the same basename, only the parent differs.
    corrupted = tmp_path / "six_bank_status_test" / small_run_dir.name
    shutil.copytree(small_run_dir, corrupted)
    summary_path = corrupted / "candidate" / "subset" / "menu_summary.csv"
    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    accepted_mask = summary_df["accepted"].astype(str) == "True"
    summary_df.loc[accepted_mask, "oracle_action_size"] = 1  # force 100% share -> fail
    summary_df.to_csv(summary_path, index=False)
    manifest_path = corrupted / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["banks"]["subset"]["candidate"]["checksums"]["menu_summary_csv"] = sha256_of_file(summary_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    result = evaluate_run_requirements(corrupted)
    report = build_postgeneration_report(result)
    row = next(r for r in report["six_bank_overview"] if r["domain"] == "subset" and r["bank"] == "candidate")
    assert row["status"] == "fail"


def test_postgeneration_report_needs_attention_shows_fail_before_pass_and_warn(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    ranks = {"fail": 0, "warn": 1}
    seen_ranks = [ranks[c["status"]] for c in report["needs_attention"]]
    assert seen_ranks == sorted(seen_ranks)


def test_postgeneration_report_plain_language_labels_hide_raw_snake_case(postgeneration_result):
    report = build_postgeneration_report(postgeneration_result)
    all_checks = [c for s in report["sections"] for c in s["checks"]] + report["oracle_size_comparison"]
    for c in all_checks:
        assert "candidate_standard" not in c["display_requirement"]
        assert "deployment_template" not in c["display_requirement"]
