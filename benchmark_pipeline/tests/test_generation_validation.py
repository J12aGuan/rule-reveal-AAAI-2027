"""Tests for rulereveal.generation_validation.validate_generation_config:
the structured, non-raising pre-generation checklist."""

from __future__ import annotations

import copy

import pytest
import yaml

from rulereveal.generation_validation import validate_generation_config
from tests.conftest import SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH


def _raw(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _by_requirement(checks, needle):
    return [c for c in checks if needle.lower() in c["requirement"].lower()]


def test_valid_configuration_reports_valid_and_identity(tmp_path):
    result = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=12345, runs_root=tmp_path / "runs")
    assert result["valid"] is True
    assert result["predicted_run_id"].startswith("seed_12345_cfg_")
    assert len(result["configuration_hash"]) == 64
    assert all(c["status"] in ("pass", "warn") for c in result["checks"])


def test_deterministic_run_id_is_stable_across_calls(tmp_path):
    r1 = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=777, runs_root=tmp_path / "runs")
    r2 = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=777, runs_root=tmp_path / "runs")
    assert r1["predicted_run_id"] == r2["predicted_run_id"]
    assert r1["configuration_hash"] == r2["configuration_hash"]


def test_malformed_yaml_reported_as_failing_check(tmp_path):
    bad_path = tmp_path / "bad_subset.yaml"
    bad_path.write_text("this: [is: not, valid: yaml", encoding="utf-8")
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    assert result["valid"] is False
    assert result["predicted_run_id"] is None
    assert any(c["status"] == "fail" for c in result["checks"])


def test_missing_file_reported_as_failing_check(tmp_path):
    result = validate_generation_config(tmp_path / "does_not_exist.yaml", SCHEDULING_CONFIG_PATH, seed=1)
    assert result["valid"] is False
    assert any("file not found" in c["actual"] for c in result["checks"])


def test_missing_required_field_reported_as_failing_check(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    del data["oracle_tie_count_threshold"]
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    assert result["valid"] is False
    assert any("required fields" in c["requirement"].lower() for c in result["checks"] if c["status"] == "fail")


def test_wrong_candidate_count_reported(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["candidate_standard_menus"] = 100  # was 250 -- total no longer 500
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    assert result["valid"] is False
    count_checks = _by_requirement(result["checks"], "candidate count is 500")
    assert any(c["status"] == "fail" for c in count_checks)
    split_checks = _by_requirement(result["checks"], "250 standard")
    assert any(c["status"] == "fail" for c in split_checks)


def test_wrong_deployment_template_count_reported(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["deployment_templates"] = 500  # was 1000
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    matched = _by_requirement(result["checks"], "matched deployment count")
    shifted = _by_requirement(result["checks"], "shifted deployment count")
    assert any(c["status"] == "fail" for c in matched)
    assert any(c["status"] == "fail" for c in shifted)


def test_parity_mismatch_standard_vs_matched_range_reported(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["deployment_template"]["matched_risk_range"] = [0.99, 1.0]  # no longer equals candidate_standard.risk_range
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    assert result["valid"] is False
    parity_checks = _by_requirement(result["checks"], "standard candidate range equals matched")
    assert any(c["status"] == "fail" for c in parity_checks)


def test_shift_only_variable_violation_reported(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["candidate_stress"]["reward_range"] = [999, 1000]  # an extra, unexpected difference from standard
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    shift_checks = _by_requirement(result["checks"], "shift changes only risk")
    assert any(c["status"] == "fail" for c in shift_checks)


def test_shift_that_changes_nothing_is_rejected(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["candidate_stress"]["risk_range"] = copy.deepcopy(data["candidate_standard"]["risk_range"])
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    shift_checks = _by_requirement(result["checks"], "shift changes only risk")
    assert any(c["status"] == "fail" for c in shift_checks)


def test_inverted_range_reported(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["candidate_standard"]["reward_range"] = [20, 5]  # min > max
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    range_checks = _by_requirement(result["checks"], "ranges are ordered")
    assert any(c["status"] == "fail" for c in range_checks)


def test_nonpositive_attempt_limit_reported(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["max_generation_attempts_per_menu"] = 0
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    checks = _by_requirement(result["checks"], "generation-attempt limit is positive")
    assert any(c["status"] == "fail" for c in checks)


def test_nonpositive_min_feasible_actions_reported(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["min_feasible_actions"] = -1
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    checks = _by_requirement(result["checks"], "minimum feasible actions is positive")
    assert any(c["status"] == "fail" for c in checks)


def test_oracle_tie_fraction_out_of_range_reported(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["oracle_tie_fraction_threshold"] = 1.5
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    checks = _by_requirement(result["checks"], "oracle_tie_fraction_threshold is in")
    assert any(c["status"] == "fail" for c in checks)


def test_negative_oracle_tie_count_threshold_reported(tmp_path):
    data = _raw(SUBSET_CONFIG_PATH)
    data["oracle_tie_count_threshold"] = -5
    bad_path = _write(tmp_path, "subset.yaml", data)
    result = validate_generation_config(bad_path, SCHEDULING_CONFIG_PATH, seed=1)
    checks = _by_requirement(result["checks"], "oracle_tie_count_threshold is nonnegative")
    assert any(c["status"] == "fail" for c in checks)


def test_seed_out_of_range_reported(tmp_path):
    result = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=-1, runs_root=tmp_path / "runs")
    seed_checks = _by_requirement(result["checks"], "seed is a valid integer")
    assert any(c["status"] == "fail" for c in seed_checks)
    assert result["valid"] is False


def test_no_existing_run_when_directory_absent(tmp_path):
    result = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=42, runs_root=tmp_path / "runs")
    assert result["valid"] is True
    assert result["existing_run"]["status"] == "none"


def test_existing_run_is_reported_separately_from_config_validity_never_fails_it(tmp_path):
    # An empty/garbage directory at the predicted run ID (no manifest.json
    # at all) is "corrupted" -- but this must never be folded into the
    # config-validity checklist, per the fix: configuration validity and
    # run-ID availability are reported independently.
    runs_root = tmp_path / "runs"
    result = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=42, runs_root=runs_root)
    run_id = result["predicted_run_id"]
    (runs_root / run_id).mkdir(parents=True)

    collided = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=42, runs_root=runs_root)
    assert collided["valid"] is True  # config is still valid -- unrelated to what's on disk
    assert not any("collide" in c["requirement"].lower() for c in collided["checks"])
    assert collided["existing_run"]["status"] == "corrupted"


def test_existing_run_none_when_runs_root_not_given():
    # Existing-run reporting is opt-in (requires runs_root); omitting it
    # must not itself be treated as a failure or produce stale info.
    result = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=42)
    assert result["valid"] is True
    assert result["existing_run"] is None


def test_valid_identical_existing_run_reported_and_does_not_fail_config(tmp_path):
    import subprocess
    import sys

    from tests.conftest import REPO_ROOT

    runs_root = tmp_path / "data" / "runs"
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(tmp_path / "data"), "--seed", "9001", "--num-menus", "5", "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    validated = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=9001, runs_root=runs_root)
    assert validated["valid"] is True
    existing = validated["existing_run"]
    assert existing["status"] == "valid_identical"
    assert existing["run_id"] == validated["predicted_run_id"]
    assert existing["run_status"] == "sample"  # --num-menus makes it a sample, never auto-frozen


def test_frozen_identical_existing_run_reported(tmp_path):
    import json
    import subprocess
    import sys

    from tests.conftest import REPO_ROOT

    runs_root = tmp_path / "data" / "runs"
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(tmp_path / "data"), "--seed", "9002", "--num-menus", "5", "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = list(runs_root.iterdir())
    assert len(run_dirs) == 1
    manifest_path = run_dirs[0] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run_status"] = "frozen"  # simulate manual freeze
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    validated = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=9002, runs_root=runs_root)
    assert validated["valid"] is True
    assert validated["existing_run"]["status"] == "frozen_identical"
    assert validated["existing_run"]["run_status"] == "frozen"


def test_corrupted_existing_run_checksum_mismatch_reported(tmp_path):
    import subprocess
    import sys

    from tests.conftest import REPO_ROOT

    runs_root = tmp_path / "data" / "runs"
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(tmp_path / "data"), "--seed", "9003", "--num-menus", "5", "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = list(runs_root.iterdir())
    menus_path = run_dirs[0] / "candidate" / "subset" / "menus.csv"
    menus_path.write_text(menus_path.read_text(encoding="utf-8") + "\ntampered\n", encoding="utf-8")

    validated = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=9003, runs_root=runs_root)
    assert validated["valid"] is True  # config validity is untouched by on-disk corruption
    existing = validated["existing_run"]
    assert existing["status"] == "corrupted"
    assert "checksum" in existing["explanation"].lower()


def test_hash_mismatch_same_directory_name_different_config(tmp_path):
    import json
    import subprocess
    import sys

    from tests.conftest import REPO_ROOT

    runs_root = tmp_path / "data" / "runs"
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(tmp_path / "data"), "--seed", "9004", "--num-menus", "5", "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = list(runs_root.iterdir())
    manifest_path = run_dirs[0] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Simulate a short-hash collision: same directory name, but a
    # deliberately different recorded full_config_hash (still a genuine
    # 64-hex-char string, still a valid prefix match with short_config_hash,
    # so only the actual-vs-recorded comparison in describe_existing_run
    # catches this -- not load_and_validate_run_manifest's own checks).
    fake_full_hash = manifest["short_config_hash"] + "0" * (64 - len(manifest["short_config_hash"]))
    manifest["full_config_hash"] = fake_full_hash
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    validated = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=9004, runs_root=runs_root)
    assert validated["valid"] is True
    existing = validated["existing_run"]
    assert existing["status"] == "hash_mismatch"
    assert existing["existing_full_config_hash"] == fake_full_hash


def test_archived_run_is_reported_as_none_and_can_be_regenerated(tmp_path):
    import subprocess
    import sys

    from tests.conftest import REPO_ROOT

    runs_root = tmp_path / "data" / "runs"
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(tmp_path / "data"), "--seed", "9005", "--num-menus", "5", "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = list(runs_root.iterdir())
    run_id = run_dirs[0].name

    # Simulate the archive workflow's own effect: move the run dir out of
    # the active runs/ tree (mirrors rulereveal.server's archive endpoint).
    import shutil

    trash_root = tmp_path / "data" / "_trash" / "runs"
    trash_root.mkdir(parents=True)
    shutil.move(str(run_dirs[0]), str(trash_root / run_id))

    validated = validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, seed=9005, runs_root=runs_root)
    assert validated["valid"] is True
    assert validated["existing_run"]["status"] == "none"
    assert validated["predicted_run_id"] == run_id
