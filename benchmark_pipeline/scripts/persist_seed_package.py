#!/usr/bin/env python3
"""Persist a run's official Seed package to the live artifact store (CLI).

The exact same core operation the dashboard uses (rulereveal.seed_bundle.
persist_seed_package): build the run's Seed package once -- manifest.json,
every bank CSV the run manifest records, and the post-generation validation
PDF -- and publish it atomically to

    <artifact-root>/Seed/<run_id>/seed_package.zip

Idempotent when the identical package is already stored; a different stored
package for the same run id is a hard conflict and is never replaced.

Usage:
    python scripts/persist_seed_package.py --run-id seed_2099_cfg_8f11d6007bac \\
        [--data-root data/generated] [--artifact-root ../reference_artifacts]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rulereveal import run_catalog  # noqa: E402
from rulereveal.artifact_store import ArtifactConflictError, ArtifactStore, validate_run_id  # noqa: E402
from rulereveal.path_sanitizer import PathSanitizer  # noqa: E402
from rulereveal.seed_bundle import persist_seed_package  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Persist a run's Seed package to the live artifact store.")
    parser.add_argument("--run-id", required=True, help="Explicit canonical run id (never inferred from 'latest').")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "generated",
                        help="Generated-runs root containing runs/<run_id>/.")
    parser.add_argument("--artifact-root", type=Path, default=None,
                        help="Live artifact store root; defaults to RULEREVEAL_ARTIFACT_ROOT or <repo>/reference_artifacts.")
    args = parser.parse_args()

    run_id = validate_run_id(args.run_id)
    records = {r.run_id: r for r in run_catalog.discover_runs(args.data_root / "runs")}
    record = records.get(run_id)
    if record is None:
        print(f"run {run_id} not found under {args.data_root / 'runs'}", file=sys.stderr)
        sys.exit(1)

    store = ArtifactStore(args.artifact_root)
    sanitizer = PathSanitizer(repo_root=REPO_ROOT, named_roots={"<data-root>": args.data_root})
    try:
        published = persist_seed_package(store, record, args.data_root / "validation_profile.json", sanitizer)
    except ArtifactConflictError as exc:
        print(f"CONFLICT: {exc}", file=sys.stderr)
        sys.exit(2)
    state = "reused existing" if published.reused else "published new"
    print(f"{state} Seed package for {run_id}")
    print(f"  path:   {published.path}")
    print(f"  sha256: {published.sha256}")


if __name__ == "__main__":
    main()
