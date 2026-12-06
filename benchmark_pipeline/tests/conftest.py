"""Shared pytest fixtures: small configs and repo paths for fast tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rulereveal.schemas import SchedulingConfig, SubsetConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBSET_CONFIG_PATH = REPO_ROOT / "configs" / "subset_generation.yaml"
SCHEDULING_CONFIG_PATH = REPO_ROOT / "configs" / "scheduling_generation.yaml"

SMALL_NUM_MENUS = 6


@pytest.fixture(autouse=True)
def _hermetic_artifact_root(tmp_path_factory, monkeypatch):
    """Every test runs against a throwaway live artifact store. No test can
    ever read or write the repository-level reference_artifacts/ by
    accident: rulereveal.artifact_store resolves RULEREVEAL_ARTIFACT_ROOT
    before any repo-relative default. Tests that need a specific root still
    override it explicitly.

    Deliberate escape hatch: setting RULEREVEAL_TEST_USE_CONFIGURED_STORE=1
    keeps the caller's RULEREVEAL_ARTIFACT_ROOT, activating the real-data
    integration checks (e.g. tests/test_content_freeze.py's live-input
    tests) against an explicitly configured store. Never set in CI defaults."""
    import os

    if os.environ.get("RULEREVEAL_TEST_USE_CONFIGURED_STORE") == "1" and os.environ.get("RULEREVEAL_ARTIFACT_ROOT"):
        return Path(os.environ["RULEREVEAL_ARTIFACT_ROOT"])
    root = tmp_path_factory.mktemp("artifact_store")
    monkeypatch.setenv("RULEREVEAL_ARTIFACT_ROOT", str(root))
    return root


@pytest.fixture(scope="session")
def subset_config() -> SubsetConfig:
    with open(SUBSET_CONFIG_PATH, "r", encoding="utf-8") as handle:
        return SubsetConfig.from_dict(yaml.safe_load(handle))


@pytest.fixture(scope="session")
def scheduling_config() -> SchedulingConfig:
    with open(SCHEDULING_CONFIG_PATH, "r", encoding="utf-8") as handle:
        return SchedulingConfig.from_dict(yaml.safe_load(handle))
