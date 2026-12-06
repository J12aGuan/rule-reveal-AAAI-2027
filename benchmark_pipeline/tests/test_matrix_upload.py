"""Tests for rulereveal.matrix_upload: safe ZIP staging + validation for
the matrix producer's (or demo) matrix bundles.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from rulereveal.demo_matrices import generate_demo_matrices
from rulereveal.matrix_upload import (
    BundleSecurityError,
    cleanup_abandoned_staging_dirs,
    compose_hybrid_bundle,
    derive_bundle_id,
    optional_bundle_paths,
    required_bundle_paths,
    stage_bundle,
    validate_staged_bundle,
)
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("upload_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "80808", "--num-menus", str(NUM_MENUS), "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture(scope="module")
def valid_bundle_zip(tmp_path_factory, menu_run_dir) -> Path:
    """A real, fully-valid demo bundle, zipped up exactly as a user would upload it."""
    tmp_path = tmp_path_factory.mktemp("bundle_source")
    source_dir = tmp_path / "matrices" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, source_dir)

    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in source_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(source_dir))
    return zip_path


def _stage(zip_path: Path, dest_root: Path, run_id: str) -> Path:
    staged_dir = dest_root / run_id
    stage_bundle(zip_path, staged_dir)
    return staged_dir


def test_required_and_optional_paths_match_contract():
    required = required_bundle_paths()
    assert len(required) == 14
    assert "reference_agents.csv" in required
    assert "manifest.json" in required
    assert sum(1 for p in required if p.endswith("/actions.csv")) == 6
    assert sum(1 for p in required if p.endswith("/regret.csv")) == 6
    optional = optional_bundle_paths()
    assert "agent_registry.csv" in optional
    assert "heldout_predictions.csv" in optional
    assert sum(1 for p in optional if p.endswith("/raw_regret.csv")) == 6
    assert sum(1 for p in optional if p.endswith("/evaluation_actions.csv")) == 2  # one per domain, candidate only
    assert sum(1 for p in optional if p.endswith("/evaluation_deployment_regret.csv")) == 4  # 2 domains x 2 deployment banks


def test_valid_bundle_stages_and_validates(valid_bundle_zip, menu_run_dir, tmp_path):
    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is True
    assert result["data_source"] == "demo_synthetic"
    assert all(
        f["status"] == "provenance_verified" for f in result["files"] if f["status"] not in ("missing", "not_applicable")
    )
    # heldout_predictions.csv is legacy-only and absent from this demo bundle
    # -- never presented as a missing deliverable.
    heldout = next(f for f in result["files"] if f["path"] == "heldout_predictions.csv")
    assert heldout["status"] == "not_applicable"
    assert heldout["requirement"] == "legacy_only"


def test_missing_required_file_reported(valid_bundle_zip, menu_run_dir, tmp_path):
    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    (staged / "subset" / "candidate" / "regret.csv").unlink()
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is False
    missing = [f for f in result["files"] if f["status"] == "missing"]
    assert any(f["path"] == "subset/candidate/regret.csv" for f in missing)


def test_tampered_regret_value_rejected_by_oracle_recompute(valid_bundle_zip, menu_run_dir, tmp_path):
    """A regret cell that is internally proportional-looking but does not
    match an independent oracle recompute from the frozen menu run's own
    item/constraint data must be rejected -- not merely accepted because
    it is numerically in [0, 1] and proportional to menu_summary.csv's
    best/worst bounds (see rulereveal.j2_data.validate_actions_feasible_and_regret_exact).
    """
    import pandas as pd

    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    path = staged / "subset" / "candidate" / "regret.csv"
    df = pd.read_csv(path)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = 0.0 if df.loc[0, menu_col] != 0.0 else 0.5
    df.to_csv(path, index=False)
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is False
    assert any("independently recomputed" in e for e in result["bundle_errors"])


def test_infeasible_chosen_action_rejected_by_oracle_recompute(valid_bundle_zip, menu_run_dir, tmp_path):
    """An actions.csv cell referencing only real items on its menu, but
    exceeding that menu's own capacity/max_selected constraint, must be
    rejected as infeasible -- membership-only validation would have
    silently accepted it.
    """
    import pandas as pd

    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    items_df = pd.read_csv(menu_run_dir / "candidate" / "subset" / "items.csv")
    actions_path = staged / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(actions_path)
    menu_col = df.columns[1]
    all_item_ids = sorted(items_df.loc[items_df["menu_id"] == menu_col, "item_id"].tolist())
    # Every real item id on the menu, selected together -- guaranteed to
    # violate capacity/max_selected for any nontrivially-sized menu.
    df.loc[0, menu_col] = "subset:" + "|".join(all_item_ids)
    df.to_csv(actions_path, index=False)
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is False
    assert any("not a feasible action" in e for e in result["bundle_errors"])


def test_wrong_matrix_orientation_reported(valid_bundle_zip, menu_run_dir, tmp_path):
    import pandas as pd

    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    path = staged / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path)
    df.T.to_csv(path)  # transpose -- breaks the agent_id-first-column contract
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is False


def test_wrong_run_id_reported(valid_bundle_zip, menu_run_dir, tmp_path):
    import json

    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    manifest_path = staged / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run_id"] = "seed_1_cfg_000000000000"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is False
    assert any("does not match" in e for e in result["bundle_errors"])


def test_wrong_full_config_hash_reported(valid_bundle_zip, menu_run_dir, tmp_path):
    import json

    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    manifest_path = staged / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["full_config_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is False
    assert any("provenance mismatch" in e.lower() for e in result["bundle_errors"])


def test_malformed_action_reported(valid_bundle_zip, menu_run_dir, tmp_path):
    import pandas as pd

    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    path = staged / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str)
    menu_col = [c for c in df.columns if c != "agent_id"][0]
    df.loc[0, menu_col] = "not_a_canonical_action"
    df.to_csv(path, index=False)
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is False


def test_invalid_regret_reported(valid_bundle_zip, menu_run_dir, tmp_path):
    import pandas as pd

    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    path = staged / "subset" / "candidate" / "regret.csv"
    df = pd.read_csv(path)
    menu_col = [c for c in df.columns if c != "agent_id"][0]
    df.loc[0, menu_col] = 1.5  # out of [0, 1]
    df.to_csv(path, index=False)
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is False
    invalid = [f for f in result["files"] if f["status"] == "invalid"]
    assert any(f["path"] == "subset/candidate/regret.csv" for f in invalid)


# --- ZIP security ---------------------------------------------------------------


def _make_zip(tmp_path: Path, name: str, builder) -> Path:
    zip_path = tmp_path / name
    with zipfile.ZipFile(zip_path, "w") as zf:
        builder(zf)
    return zip_path


def test_path_traversal_rejected_and_nothing_written(tmp_path):
    zip_path = _make_zip(tmp_path, "traversal.zip", lambda zf: zf.writestr("../../etc/passwd", "evil"))
    staged = tmp_path / "staged"
    with pytest.raises(BundleSecurityError, match="traversal"):
        stage_bundle(zip_path, staged)
    assert not any(staged.rglob("*"))


def test_absolute_path_rejected(tmp_path):
    zip_path = _make_zip(tmp_path, "abs.zip", lambda zf: zf.writestr("/etc/passwd", "evil"))
    staged = tmp_path / "staged"
    with pytest.raises(BundleSecurityError, match="absolute path"):
        stage_bundle(zip_path, staged)
    assert not any(staged.rglob("*"))


def test_symlink_member_rejected(tmp_path):
    def builder(zf):
        info = zipfile.ZipInfo("reference_agents.csv")
        info.external_attr = 0o120777 << 16
        zf.writestr(info, "/etc/passwd")

    zip_path = _make_zip(tmp_path, "symlink.zip", builder)
    staged = tmp_path / "staged"
    with pytest.raises(BundleSecurityError, match="symlink"):
        stage_bundle(zip_path, staged)
    assert not any(staged.rglob("*"))


def test_duplicate_archive_member_rejected(tmp_path):
    def builder(zf):
        zf.writestr("reference_agents.csv", "a")
        zf.writestr("reference_agents.csv", "b")

    zip_path = _make_zip(tmp_path, "dup.zip", builder)
    staged = tmp_path / "staged"
    with pytest.raises(BundleSecurityError, match="duplicate"):
        stage_bundle(zip_path, staged)
    assert not any(staged.rglob("*"))


def test_unexpected_path_rejected_even_when_not_first_member(tmp_path):
    def builder(zf):
        zf.writestr("reference_agents.csv", "a,b\n")
        zf.writestr("manifest.json", "{}")
        zf.writestr("some/unexpected/path.csv", "x")

    zip_path = _make_zip(tmp_path, "unexpected.zip", builder)
    staged = tmp_path / "staged"
    with pytest.raises(BundleSecurityError, match="unexpected path"):
        stage_bundle(zip_path, staged)
    # Nothing partially extracted -- not even the two files that came before
    # the bad one in archive order.
    assert not any(staged.rglob("*"))


def test_executable_like_filename_rejected(tmp_path):
    zip_path = _make_zip(tmp_path, "exe.zip", lambda zf: zf.writestr("reference_agents.csv.sh", "#!/bin/sh"))
    staged = tmp_path / "staged"
    with pytest.raises(BundleSecurityError, match="executable"):
        stage_bundle(zip_path, staged)


def test_executable_permission_bits_rejected(tmp_path):
    def builder(zf):
        info = zipfile.ZipInfo("reference_agents.csv")
        info.external_attr = 0o100755 << 16  # regular file, executable bits set
        zf.writestr(info, "a,b\n")

    zip_path = _make_zip(tmp_path, "exec_bits.zip", builder)
    staged = tmp_path / "staged"
    with pytest.raises(BundleSecurityError, match="executable"):
        stage_bundle(zip_path, staged)


def test_oversized_member_rejected(tmp_path, monkeypatch):
    import rulereveal.matrix_upload as mu

    monkeypatch.setattr(mu, "MAX_MEMBER_SIZE", 10)
    zip_path = _make_zip(tmp_path, "big.zip", lambda zf: zf.writestr("reference_agents.csv", "x" * 1000))
    staged = tmp_path / "staged"
    with pytest.raises(BundleSecurityError, match="too large"):
        mu.stage_bundle(zip_path, staged)


def test_too_many_members_rejected(tmp_path, monkeypatch):
    import rulereveal.matrix_upload as mu

    monkeypatch.setattr(mu, "MAX_ARCHIVE_MEMBERS", 2)

    def builder(zf):
        zf.writestr("reference_agents.csv", "a")
        zf.writestr("manifest.json", "{}")
        zf.writestr("agent_registry.csv", "a")

    zip_path = _make_zip(tmp_path, "many.zip", builder)
    staged = tmp_path / "staged"
    with pytest.raises(BundleSecurityError, match="too many"):
        mu.stage_bundle(zip_path, staged)


def test_valid_bundle_stages_cleanly_after_security_checks(valid_bundle_zip, tmp_path, menu_run_dir):
    staged = tmp_path / "staged_ok" / menu_run_dir.name
    result_dir = stage_bundle(valid_bundle_zip, staged)
    assert result_dir == staged
    assert (staged / "reference_agents.csv").exists()
    assert (staged / "manifest.json").exists()


# --- derive_bundle_id: canonical content-based bundle ID for external uploads --


def _write_toy_bundle_dir(root: Path, content: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "reference_agents.csv").write_text(content, encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"run_id": "seed_1_cfg_abc", "bundle_id": None}), encoding="utf-8")
    return root


def test_derive_bundle_id_is_deterministic_for_identical_content(tmp_path):
    dir_a = _write_toy_bundle_dir(tmp_path / "a", "agent_id,agent_index\nA1,0\n")
    dir_b = _write_toy_bundle_dir(tmp_path / "b", "agent_id,agent_index\nA1,0\n")
    id_a = derive_bundle_id(dir_a, "seed_1_cfg_abc", "cfg_hash_1")
    id_b = derive_bundle_id(dir_b, "seed_1_cfg_abc", "cfg_hash_1")
    assert id_a == id_b
    # Calling it again on the same directory is also stable.
    assert derive_bundle_id(dir_a, "seed_1_cfg_abc", "cfg_hash_1") == id_a


def test_derive_bundle_id_changes_with_content(tmp_path):
    dir_a = _write_toy_bundle_dir(tmp_path / "a", "agent_id,agent_index\nA1,0\n")
    dir_c = _write_toy_bundle_dir(tmp_path / "c", "agent_id,agent_index\nA2,0\n")
    id_a = derive_bundle_id(dir_a, "seed_1_cfg_abc", "cfg_hash_1")
    id_c = derive_bundle_id(dir_c, "seed_1_cfg_abc", "cfg_hash_1")
    assert id_a != id_c


def test_derive_bundle_id_changes_with_run_or_config_identity(tmp_path):
    dir_a = _write_toy_bundle_dir(tmp_path / "a", "agent_id,agent_index\nA1,0\n")
    base = derive_bundle_id(dir_a, "seed_1_cfg_abc", "cfg_hash_1")
    assert derive_bundle_id(dir_a, "seed_2_cfg_abc", "cfg_hash_1") != base
    assert derive_bundle_id(dir_a, "seed_1_cfg_abc", "cfg_hash_2") != base


def test_derive_bundle_id_ignores_manifest_json_itself(tmp_path):
    # manifest.json is excluded (self-referential) -- changing ITS content
    # (e.g. a differently-worded null bundle_id) must not change the derived
    # id, only changes to the real content files should.
    dir_a = _write_toy_bundle_dir(tmp_path / "a", "agent_id,agent_index\nA1,0\n")
    id_before = derive_bundle_id(dir_a, "seed_1_cfg_abc", "cfg_hash_1")
    (dir_a / "manifest.json").write_text(json.dumps({"run_id": "seed_1_cfg_abc", "bundle_id": None, "extra": "field"}), encoding="utf-8")
    id_after = derive_bundle_id(dir_a, "seed_1_cfg_abc", "cfg_hash_1")
    assert id_before == id_after


def test_demo_matrices_manifest_has_bundle_id(menu_run_dir, tmp_path):
    matrix_dir = tmp_path / "demo_bundle_id" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, matrix_dir)
    manifest = json.loads((matrix_dir / "manifest.json").read_text())
    assert manifest.get("bundle_id")


# --- Hybrid bundle composition (external + demo fallback, per split) ------------


def _demo_generate_factory(menu_run_dir: Path):
    def demo_generate(missing_splits, target_dir: Path, target_run_id: str) -> dict:
        return generate_demo_matrices(menu_run_dir, target_dir, splits=tuple(missing_splits), run_id=target_run_id)
    return demo_generate


def test_compose_hybrid_bundle_reference_only_external_fills_calibration_test_via_demo(tmp_path, menu_run_dir):
    # External bundle supplies ONLY reference agents (splits=("reference",)).
    external_dir = tmp_path / "external" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, external_dir, splits=("reference",))

    matrices_root = tmp_path / "matrices_root"
    result = compose_hybrid_bundle(
        menu_run_dir, matrices_root, menu_run_dir.name, external_dir, _demo_generate_factory(menu_run_dir),
    )
    assert result["status"] == "composed"
    assert result["data_source_by_split"]["reference"] == "external"
    assert result["data_source_by_split"]["calibration"] == "demo_synthetic"
    assert result["data_source_by_split"]["test"] == "demo_synthetic"

    final_dir = Path(result["final_dir"])
    assert (final_dir / "reference_agents.csv").exists()
    assert (final_dir / "subset" / "candidate" / "evaluation_actions.csv").exists()
    manifest = json.loads((final_dir / "manifest.json").read_text())
    assert manifest["data_source"] == "hybrid"
    assert "bundle_id" in manifest

    # The original external bundle must be completely untouched.
    assert not (external_dir / "subset" / "candidate" / "evaluation_actions.csv").exists()


def test_compose_hybrid_bundle_never_mutates_external_staged_dir(tmp_path, menu_run_dir):
    external_dir = tmp_path / "external" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, external_dir, splits=("reference",))
    before = {p.relative_to(external_dir) for p in external_dir.rglob("*") if p.is_file()}

    compose_hybrid_bundle(
        menu_run_dir, tmp_path / "matrices_root", menu_run_dir.name, external_dir, _demo_generate_factory(menu_run_dir),
    )
    after = {p.relative_to(external_dir) for p in external_dir.rglob("*") if p.is_file()}
    assert before == after


def test_compose_hybrid_bundle_all_external_reports_single_source_not_hybrid(tmp_path, menu_run_dir):
    external_dir = tmp_path / "external" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, external_dir)  # all three splits present externally

    result = compose_hybrid_bundle(
        menu_run_dir, tmp_path / "matrices_root", menu_run_dir.name, external_dir, _demo_generate_factory(menu_run_dir),
    )
    assert result["status"] == "composed"
    assert set(result["data_source_by_split"].values()) == {"external"}
    manifest = json.loads((Path(result["final_dir"]) / "manifest.json").read_text())
    assert manifest["data_source"] == "external"


def test_compose_hybrid_bundle_fallback_disabled_reports_honest_unavailable_state(tmp_path, menu_run_dir):
    external_dir = tmp_path / "external" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, external_dir, splits=("reference",))

    result = compose_hybrid_bundle(
        menu_run_dir, tmp_path / "matrices_root", menu_run_dir.name, external_dir, _demo_generate_factory(menu_run_dir),
        demo_fallback_enabled=False,
    )
    assert result["status"] == "incomplete_fallback_disabled"
    assert set(result["missing_splits"]) == {"calibration", "test"}


def test_compose_hybrid_bundle_no_external_uses_full_demo_fallback(tmp_path, menu_run_dir):
    result = compose_hybrid_bundle(
        menu_run_dir, tmp_path / "matrices_root", menu_run_dir.name, None, _demo_generate_factory(menu_run_dir),
    )
    assert result["status"] == "composed"
    assert set(result["data_source_by_split"].values()) == {"demo_synthetic"}


# --- Redesigned checklist: validation status / source / eligibility separated ---


def test_checklist_separates_validation_status_source_requirement_and_details(valid_bundle_zip, menu_run_dir, tmp_path):
    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is True
    assert result["data_source"] == "demo_synthetic"
    assert result["final_paper_eligible"] is False
    assert "split_composition" in result
    for f in result["files"]:
        assert "requirement" in f and "source" in f and "details" in f
        # The word "valid" must never appear as a Source value -- validity and
        # source are separate concepts, never conflated.
        assert f["source"] not in ("Bundle valid", "valid", "invalid")


def test_complete_demo_bundle_is_valid_but_not_final_eligible(valid_bundle_zip, menu_run_dir, tmp_path):
    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    result = validate_staged_bundle(staged, menu_run_dir)
    assert result["valid"] is True
    assert result["data_source"] == "demo_synthetic"
    assert result["final_paper_eligible"] is False
    for split in ("reference", "calibration", "test"):
        assert result["split_composition"][split]["source"] == "demo_synthetic"
    assert set(result["still_needed_from_producer"]) == {
        "reference agents (currently demo_synthetic)",
        "calibration agents (currently demo_synthetic)",
        "test agents (currently demo_synthetic)",
    }


def test_heldout_predictions_is_legacy_only_not_a_missing_requirement(valid_bundle_zip, menu_run_dir, tmp_path):
    staged = _stage(valid_bundle_zip, tmp_path / "staging", menu_run_dir.name)
    result = validate_staged_bundle(staged, menu_run_dir)
    heldout = next(f for f in result["files"] if f["path"] == "heldout_predictions.csv")
    assert heldout["requirement"] == "legacy_only"
    assert heldout["status"] == "not_applicable"
    assert "does not need to provide" in heldout["details"]


def test_hybrid_bundle_displays_source_by_split(tmp_path, menu_run_dir):
    from rulereveal.demo_matrices import generate_demo_matrices

    external_dir = tmp_path / "external" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, external_dir, splits=("reference",))

    def demo_generate(missing_splits, target_dir, target_run_id):
        return generate_demo_matrices(menu_run_dir, target_dir, splits=tuple(missing_splits), run_id=target_run_id)

    matrices_root = tmp_path / "matrices_root"
    compose_result = compose_hybrid_bundle(menu_run_dir, matrices_root, menu_run_dir.name, external_dir, demo_generate)
    assert compose_result["status"] == "composed"

    result = validate_staged_bundle(Path(compose_result["final_dir"]), menu_run_dir)
    assert result["valid"] is True
    assert result["data_source"] == "hybrid"
    assert result["split_composition"]["reference"]["source"] == "external"
    assert result["split_composition"]["calibration"]["source"] == "demo_synthetic"
    assert result["split_composition"]["test"]["source"] == "demo_synthetic"
    assert result["final_paper_eligible"] is False
    assert "calibration" in " ".join(result["still_needed_from_producer"])
    assert "test" in " ".join(result["still_needed_from_producer"])
    assert "reference" not in " ".join(result["still_needed_from_producer"])


def test_still_needed_from_producer_reflects_external_provenance_only(tmp_path, menu_run_dir):
    from rulereveal.demo_matrices import generate_demo_matrices

    external_dir = tmp_path / "external" / menu_run_dir.name
    generate_demo_matrices(menu_run_dir, external_dir)  # all three splits, but "demo" labeled as external for this test
    # Relabel the manifest as if it were a genuine external delivery.
    manifest_path = external_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["data_source"] = "external"
    manifest["data_source_by_split"] = {"reference": "external", "calibration": "external", "test": "external"}
    manifest_path.write_text(json.dumps(manifest))

    result = validate_staged_bundle(external_dir, menu_run_dir)
    assert result["valid"] is True
    assert result["final_paper_eligible"] is True
    assert result["still_needed_from_producer"] == []


# --- cleanup_abandoned_staging_dirs -------------------------------------------


def _make_uuid_staging_entry(staging_root: Path, staging_id: str, age_seconds: float) -> Path:
    entry = staging_root / staging_id
    (entry / "seed_0001_cfg_deadbeefdead").mkdir(parents=True)
    (entry / "seed_0001_cfg_deadbeefdead" / "manifest.json").write_text("{}")
    old_time = time.time() - age_seconds
    os.utime(entry, (old_time, old_time))
    return entry


def test_cleanup_removes_only_old_unrecognized_abandoned_dirs(tmp_path):
    staging_root = tmp_path / "_staging"
    staging_root.mkdir()
    old_id = "11111111-1111-1111-1111-111111111111"
    _make_uuid_staging_entry(staging_root, old_id, age_seconds=48 * 3600)

    removed = cleanup_abandoned_staging_dirs(staging_root, active_staging_ids=set(), min_age_seconds=24 * 3600)
    assert removed == [str(staging_root / old_id)]
    assert not (staging_root / old_id).exists()


def test_cleanup_never_removes_an_active_staging_id(tmp_path):
    staging_root = tmp_path / "_staging"
    staging_root.mkdir()
    active_id = "22222222-2222-2222-2222-222222222222"
    _make_uuid_staging_entry(staging_root, active_id, age_seconds=48 * 3600)

    removed = cleanup_abandoned_staging_dirs(staging_root, active_staging_ids={active_id}, min_age_seconds=24 * 3600)
    assert removed == []
    assert (staging_root / active_id).exists()


def test_cleanup_never_removes_entries_younger_than_min_age(tmp_path):
    staging_root = tmp_path / "_staging"
    staging_root.mkdir()
    young_id = "33333333-3333-3333-3333-333333333333"
    _make_uuid_staging_entry(staging_root, young_id, age_seconds=60)

    removed = cleanup_abandoned_staging_dirs(staging_root, active_staging_ids=set(), min_age_seconds=24 * 3600)
    assert removed == []
    assert (staging_root / young_id).exists()


def test_cleanup_never_removes_an_unrecognized_name(tmp_path):
    staging_root = tmp_path / "_staging"
    staging_root.mkdir()
    weird_dir = staging_root / "not-a-uuid-at-all"
    weird_dir.mkdir()
    (weird_dir / "some_file.txt").write_text("x")
    old_time = time.time() - 48 * 3600
    os.utime(weird_dir, (old_time, old_time))

    removed = cleanup_abandoned_staging_dirs(staging_root, active_staging_ids=set(), min_age_seconds=24 * 3600)
    assert removed == []
    assert weird_dir.exists()


def test_cleanup_never_removes_anything_outside_staging_root(tmp_path):
    """Path-containment guard: a symlink inside staging_root that points
    outside it must never cause an out-of-root deletion, even if the
    symlink's own name matches the expected UUID pattern.
    """
    staging_root = tmp_path / "_staging"
    staging_root.mkdir()
    outside_target = tmp_path / "outside_secret"
    outside_target.mkdir()
    (outside_target / "do_not_delete.txt").write_text("precious")

    escaping_id = "44444444-4444-4444-4444-444444444444"
    symlink_path = staging_root / escaping_id
    symlink_path.symlink_to(outside_target, target_is_directory=True)
    old_time = time.time() - 48 * 3600
    os.utime(str(symlink_path), (old_time, old_time), follow_symlinks=False)

    removed = cleanup_abandoned_staging_dirs(staging_root, active_staging_ids=set(), min_age_seconds=24 * 3600)
    assert removed == []
    assert outside_target.exists()
    assert (outside_target / "do_not_delete.txt").exists()


def test_cleanup_is_idempotent(tmp_path):
    staging_root = tmp_path / "_staging"
    staging_root.mkdir()
    old_id = "55555555-5555-5555-5555-555555555555"
    _make_uuid_staging_entry(staging_root, old_id, age_seconds=48 * 3600)

    first = cleanup_abandoned_staging_dirs(staging_root, active_staging_ids=set(), min_age_seconds=24 * 3600)
    second = cleanup_abandoned_staging_dirs(staging_root, active_staging_ids=set(), min_age_seconds=24 * 3600)
    assert len(first) == 1
    assert second == []


def test_cleanup_removes_abandoned_zip_from_interrupted_upload(tmp_path):
    staging_root = tmp_path / "_staging"
    staging_root.mkdir()
    zip_id = "66666666-6666-6666-6666-666666666666"
    zip_path = staging_root / f"{zip_id}.zip"
    zip_path.write_bytes(b"not a real zip -- interrupted mid-write")
    old_time = time.time() - 48 * 3600
    os.utime(zip_path, (old_time, old_time))

    removed = cleanup_abandoned_staging_dirs(staging_root, active_staging_ids=set(), min_age_seconds=24 * 3600)
    assert removed == [str(zip_path)]
    assert not zip_path.exists()


def test_cleanup_on_nonexistent_staging_root_returns_empty(tmp_path):
    assert cleanup_abandoned_staging_dirs(tmp_path / "does_not_exist", active_staging_ids=set()) == []
