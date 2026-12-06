"""Tests for rulereveal.path_sanitizer.PathSanitizer -- the single
mechanism that scrubs local absolute filesystem paths out of user-facing
PDFs/API payloads (see rulereveal.server's one shared instance).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rulereveal.path_sanitizer import PathSanitizer, REDACTED_PATH_LABEL


@pytest.fixture()
def sanitizer(tmp_path):
    repo_root = tmp_path / "repo"
    (repo_root / "configs").mkdir(parents=True)
    matrices_root = tmp_path / "elsewhere" / "matrices"
    matrices_root.mkdir(parents=True)
    results_root = repo_root / "results" / "j6"
    results_root.mkdir(parents=True)
    return PathSanitizer(
        repo_root=repo_root,
        named_roots={"<matrices-root>": matrices_root, "<results-root>": results_root, "<preview-root>": None},
    ), repo_root, matrices_root, results_root


def test_repo_rooted_path_becomes_repository_relative(sanitizer):
    s, repo_root, _matrices_root, _results_root = sanitizer
    text = f"No file at {repo_root / 'configs' / 'subset_generation.yaml'}."
    out = s.sanitize_text(text)
    assert "configs/subset_generation.yaml" in out
    assert str(repo_root) not in out


def test_named_root_becomes_bracket_label_not_relative_path(sanitizer):
    s, _repo_root, matrices_root, _results_root = sanitizer
    text = f"matrices at {matrices_root / 'seed_1_cfg_abc' / 'reference_agents.csv'}"
    out = s.sanitize_text(text)
    assert "<matrices-root>" in out
    assert str(matrices_root) not in out


def test_results_root_becomes_bracket_label(sanitizer):
    s, _repo_root, _matrices_root, results_root = sanitizer
    text = f"wrote {results_root / 'seed_1_cfg_abc' / 'config.json'}"
    out = s.sanitize_text(text)
    assert "<results-root>" in out
    assert str(results_root) not in out


def test_none_named_root_is_skipped_without_error(sanitizer):
    s, _repo_root, _matrices_root, _results_root = sanitizer
    assert s.sanitize_text("nothing path-shaped here") == "nothing path-shaped here"


def test_home_directory_is_redacted(sanitizer, monkeypatch):
    s, _repo_root, _matrices_root, _results_root = sanitizer
    home = Path.home()
    text = f"config lives at {home / 'stray' / 'file.yaml'}"
    out = s.sanitize_text(text)
    assert str(home) not in out


@pytest.mark.parametrize("path_text", [
    "/Users/someone/Desktop/other-project/configs/x.yaml",
    "/home/someone/other-project/configs/x.yaml",
])
def test_unix_home_style_paths_outside_known_roots_are_redacted(sanitizer, path_text):
    s, _repo_root, _matrices_root, _results_root = sanitizer
    out = s.sanitize_text(f"No file at {path_text}.")
    assert path_text not in out
    assert REDACTED_PATH_LABEL in out


def test_windows_style_paths_are_redacted(sanitizer):
    s, _repo_root, _matrices_root, _results_root = sanitizer
    text = r"No file at C:\Users\someone\rulereveal\configs\subset_generation.yaml."
    out = s.sanitize_text(text)
    assert "C:\\Users" not in out
    assert REDACTED_PATH_LABEL in out


@pytest.mark.parametrize("path_text", [
    "/tmp/pytest-of-someone/pytest-12/test0/data/runs/seed_1_cfg_abc",
    "/private/var/folders/xy/abcdefg/T/pytest-of-someone/data/runs/seed_1_cfg_abc",
])
def test_temp_directory_paths_are_redacted(sanitizer, path_text):
    s, _repo_root, _matrices_root, _results_root = sanitizer
    out = s.sanitize_text(f"Run directory {path_text} has no manifest.json")
    assert path_text not in out
    assert REDACTED_PATH_LABEL in out


def test_non_string_values_pass_through_sanitize_text(sanitizer):
    s, _repo_root, _matrices_root, _results_root = sanitizer
    assert s.sanitize_text(None) is None
    assert s.sanitize_text(42) == 42
    assert s.sanitize_text("") == ""


def test_sanitize_value_recurses_through_dict_list_tuple(sanitizer):
    s, repo_root, matrices_root, _results_root = sanitizer
    value = {
        "checks": [
            {"explanation": f"No file at {repo_root / 'configs' / 'subset_generation.yaml'}."},
            {"nested": (str(matrices_root / "x"), 5, None)},
        ],
        "count": 3,
    }
    out = s.sanitize_value(value)
    assert "configs/subset_generation.yaml" in out["checks"][0]["explanation"]
    assert str(repo_root) not in out["checks"][0]["explanation"]
    assert out["checks"][1]["nested"][1] == 5
    assert out["checks"][1]["nested"][2] is None
    assert "<matrices-root>" in out["checks"][1]["nested"][0]
    assert out["count"] == 3


def test_sanitize_value_sanitizes_dict_keys(sanitizer):
    s, repo_root, _matrices_root, _results_root = sanitizer
    config_checksums = {
        str(repo_root / "configs" / "subset_generation.yaml"): "abc123",
        str(repo_root / "configs" / "scheduling_generation.yaml"): "def456",
    }
    out = s.sanitize_value(config_checksums)
    assert set(out.keys()) == {"configs/subset_generation.yaml", "configs/scheduling_generation.yaml"}
    assert out["configs/subset_generation.yaml"] == "abc123"


def test_never_reveals_repository_root_alone(sanitizer):
    s, repo_root, _matrices_root, _results_root = sanitizer
    out = s.sanitize_text(f"Run directory {repo_root} has no manifest.json")
    assert str(repo_root) not in out
