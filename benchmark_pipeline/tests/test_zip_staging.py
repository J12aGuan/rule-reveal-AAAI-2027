"""Tests for rulereveal.zip_staging: the generic, content-agnostic ZIP
bundle safety/staging infrastructure shared by every bundle-upload flow
(matrix, deployed-algorithm, LLM case-study).
"""

from __future__ import annotations

import zipfile

import pytest

from rulereveal.zip_staging import (
    BundleSecurityError,
    cleanup_abandoned_staging_dirs,
    normalize_member_path,
    stage_zip_bundle,
)


def _make_zip(tmp_path, name, builder):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        builder(zf)
    return path


def test_stage_zip_bundle_extracts_expected_files(tmp_path):
    zip_path = _make_zip(tmp_path, "b.zip", lambda zf: zf.writestr("a.csv", "1,2\n"))
    staged = stage_zip_bundle(zip_path, tmp_path / "staged", expected_paths={"a.csv"})
    assert (staged / "a.csv").read_text() == "1,2\n"


def test_stage_zip_bundle_rejects_unexpected_path(tmp_path):
    zip_path = _make_zip(tmp_path, "b.zip", lambda zf: zf.writestr("evil.csv", "x"))
    with pytest.raises(BundleSecurityError, match="unexpected path"):
        stage_zip_bundle(zip_path, tmp_path / "staged", expected_paths={"a.csv"})


def test_stage_zip_bundle_rejects_traversal(tmp_path):
    zip_path = _make_zip(tmp_path, "b.zip", lambda zf: zf.writestr("../escape.csv", "x"))
    with pytest.raises(BundleSecurityError, match="traversal"):
        stage_zip_bundle(zip_path, tmp_path / "staged", expected_paths={"escape.csv"})


def test_stage_zip_bundle_rejects_too_many_members(tmp_path):
    def builder(zf):
        zf.writestr("a.csv", "1")
        zf.writestr("b.csv", "2")

    zip_path = _make_zip(tmp_path, "b.zip", builder)
    with pytest.raises(BundleSecurityError, match="too many"):
        stage_zip_bundle(zip_path, tmp_path / "staged", expected_paths={"a.csv", "b.csv"}, max_members=1)


def test_stage_zip_bundle_rejects_oversized_member(tmp_path):
    zip_path = _make_zip(tmp_path, "b.zip", lambda zf: zf.writestr("a.csv", "x" * 100))
    with pytest.raises(BundleSecurityError, match="too large"):
        stage_zip_bundle(zip_path, tmp_path / "staged", expected_paths={"a.csv"}, max_member_size=10)


def test_stage_zip_bundle_rejects_duplicate_member(tmp_path):
    path = tmp_path / "b.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("a.csv", "1")
        zf.writestr("a.csv", "2")
    with pytest.raises(BundleSecurityError, match="duplicate"):
        stage_zip_bundle(path, tmp_path / "staged", expected_paths={"a.csv"})


def test_normalize_member_path_rejects_absolute_path():
    with pytest.raises(BundleSecurityError, match="absolute path"):
        normalize_member_path("/etc/passwd")


def test_normalize_member_path_accepts_relative_nested_path():
    assert normalize_member_path("a/b/c.csv") == "a/b/c.csv"


def test_cleanup_abandoned_staging_dirs_skips_active_ids(tmp_path):
    staging_id = "11111111-1111-1111-1111-111111111111"
    (tmp_path / staging_id).mkdir()
    removed = cleanup_abandoned_staging_dirs(tmp_path, active_staging_ids={staging_id}, min_age_seconds=0)
    assert removed == []
    assert (tmp_path / staging_id).is_dir()


def test_cleanup_abandoned_staging_dirs_removes_inactive_old_entries(tmp_path):
    staging_id = "22222222-2222-2222-2222-222222222222"
    (tmp_path / staging_id).mkdir()
    removed = cleanup_abandoned_staging_dirs(tmp_path, active_staging_ids=set(), min_age_seconds=0)
    assert len(removed) == 1
    assert not (tmp_path / staging_id).exists()


def test_cleanup_abandoned_staging_dirs_ignores_unrecognized_names(tmp_path):
    (tmp_path / "not-a-uuid").mkdir()
    removed = cleanup_abandoned_staging_dirs(tmp_path, active_staging_ids=set(), min_age_seconds=0)
    assert removed == []
    assert (tmp_path / "not-a-uuid").is_dir()
