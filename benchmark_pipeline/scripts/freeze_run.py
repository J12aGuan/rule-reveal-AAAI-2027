#!/usr/bin/env python3
"""Freeze a generated menu run from the command line (CLI twin of the
dashboard's POST /api/runs/{run_id}/freeze).

Freezing evaluates the run against the CONFIRMED DEFAULT validation
targets (never a relaxed custom profile) and, only if every requirement
passes, records run_status=frozen + frozen_at in the run's manifest.json.
The recorded bank CSV checksums are never touched. Idempotent: an already-
frozen run reports frozen and exits 0.

Usage:
    python scripts/freeze_run.py --run-id seed_2099_cfg_8f11d6007bac \\
        [--data-root data/generated]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rulereveal import run_catalog  # noqa: E402
from rulereveal.run_identity import is_valid_run_id  # noqa: E402
from rulereveal.run_requirements import evaluate_run_requirements  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze a generated menu run (validate, then record frozen status).")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "generated")
    args = parser.parse_args()

    if not is_valid_run_id(args.run_id):
        sys.exit(f"invalid run id: {args.run_id!r}")
    records = {r.run_id: r for r in run_catalog.discover_runs(args.data_root / "runs")}
    record = records.get(args.run_id)
    if record is None:
        sys.exit(f"run {args.run_id} not found under {args.data_root / 'runs'}")
    if record.manifest.get("run_status") == "frozen":
        print(f"{args.run_id}: already frozen")
        return

    result = evaluate_run_requirements(record.run_dir, profile_overrides=None)
    if not result["valid"]:
        failing = [c["requirement"] for c in result["checks"] if c["status"] == "fail"]
        sys.exit(
            f"cannot freeze: {len(failing)} requirement(s) fail under the "
            f"confirmed default targets: {failing}"
        )

    manifest_path = record.run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run_status"] = "frozen"
    manifest["frozen_at"] = datetime.now(timezone.utc).isoformat()
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(manifest_path)
    print(f"{args.run_id}: frozen (all confirmed default requirements pass)")


if __name__ == "__main__":
    main()
