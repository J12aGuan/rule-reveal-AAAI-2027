"""Canonical packager for 01_core_matrices_seed2099.zip (and its
DEMO_ONLY_ demo-track counterpart).

Bundle 01 is unique among the four paper deliverables: it requires NO
scientific analysis at all. Once a Core matrix bundle has been uploaded,
validated, and published, Bundle 01 is immediately buildable -- it simply
re-packages the already-persisted published Core files (agent registry,
the six action matrices, the six raw-regret matrices, the six
normalized-regret matrices, the validator-required evaluation files, and
the bundle manifest) into a self-describing paper-deliverable ZIP.

This module NEVER regenerates matrices or runs RuleReveal, calibration, or
any other computation. It only enumerates the files already on disk in the
published matrices/<run_id>/ tree; checksums are computed at build time by
rulereveal.bundle_common.read_bundle_files.
"""
from __future__ import annotations

from pathlib import Path

from rulereveal.bundle_common import BundleFile


def core_matrices_bundle_files(matrices_dir: Path) -> list[BundleFile]:
    """Every file in the published core matrix bundle, packaged under a
    ``core_matrices/`` prefix inside the ZIP, in deterministic path order.
    Raises nothing here -- readiness must already have confirmed the bundle
    is present and valid before this is called.
    """
    if not matrices_dir.is_dir():
        return []
    files: list[BundleFile] = []
    for p in sorted(matrices_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(matrices_dir).as_posix()
            files.append(BundleFile(f"core_matrices/{rel}", p))
    return files
