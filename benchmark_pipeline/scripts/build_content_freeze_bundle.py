#!/usr/bin/env python3
"""Compute the content-freeze deliverables and package Bundle 05.

Usage (the one clean reproduction command for the content-freeze step):

    python scripts/build_content_freeze_bundle.py \\
        --bundles-dir path/to/Output \\
        --menu-banks data/generated/runs/seed_2099_cfg_8f11d6007bac \\
        --llm-slot <workspace-materialized LLM Input dir for the run> \\
        --robustness-dir results/.../robustness/official/<matrix_bundle_id> \\
        --output path/to/Output/05_content_freeze_verification_seed2099.zip

--bundles-dir must contain the four audited bundle ZIPs (01-04). They are
extracted to a temporary directory, analysed, and checksummed; they are
never modified.

--robustness-dir is needed in addition to the 03 bundle because the
replicate-level pair-distance arrays the bootstrap wrote
(pair_distance_estimates_*.npy) are not packaged inside 03; Task 3's mean
absolute pair-distance deviation is computed from them.

--llm-slot is the published LLM dataset slot, which holds the repeat-pass
record (provenance_calls.csv) and the LLM deployment matrices; neither is
packaged inside 04.

This script makes no language-model call, no provider API call, and no
network request of any kind.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rulereveal.bundle_common import BUNDLE_FILENAMES  # noqa: E402
from rulereveal.content_freeze import ContentFreezeSources, run_content_freeze  # noqa: E402
from rulereveal.content_freeze_bundle import (  # noqa: E402
    audited_bundle_checksums,
    build_content_freeze_bundle,
)
from rulereveal.source_snapshot import source_snapshot  # noqa: E402

AUDITED_BUNDLE_TYPES = ("core_matrices", "main_results", "robustness", "llm_case_study")


def _uncommitted_code_paths() -> list[str]:
    """Tracked files under src/ or scripts/ that differ from HEAD.

    A dev-time warning only -- nothing this reports is ever written into
    the bundle. Scoped to the code that actually produces this bundle,
    deliberately not to the whole worktree: this repository's checkout
    normally carries modified or deleted runtime artifacts (generated menu
    banks, previews, published slots, per-run results) that have no bearing
    on the recorded source snapshot. Warning on those too would fire on
    every ordinary run and train a reader to ignore the one case that
    matters -- an edited module whose state the developer did not intend
    to ship.
    """
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "scripts"],
            capture_output=True, text=True, cwd=REPO_ROOT,
        )
    except FileNotFoundError:
        return ["<git unavailable>"]
    if result.returncode != 0:
        return ["<git status failed>"]
    return [line[3:] for line in result.stdout.splitlines() if line.strip() and not line.startswith("??")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundles-dir", required=True, type=Path)
    parser.add_argument("--menu-banks", required=True, type=Path)
    parser.add_argument("--llm-slot", required=True, type=Path)
    parser.add_argument("--robustness-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--staging-dir", type=Path, default=None,
                        help="where to write the deliverables (default: a temporary directory)")
    parser.add_argument("--run-id", default="seed_2099_cfg_8f11d6007bac")
    parser.add_argument(
        "--track", choices=("official", "demo"), default="official",
        help="official (default) enforces every paper-design assertion; demo records a design "
             "shortfall in the deliverable instead of failing, so a Demo bundle still contains "
             "the full file set on synthetic data",
    )
    args = parser.parse_args()

    for bundle_type in AUDITED_BUNDLE_TYPES:
        path = args.bundles_dir / BUNDLE_FILENAMES[bundle_type]
        if not path.is_file():
            raise SystemExit(f"required audited bundle {path.name!r} not found in {args.bundles_dir}")

    with tempfile.TemporaryDirectory(prefix="content-freeze-audit-") as tmp:
        extracted = Path(tmp)
        for bundle_type in AUDITED_BUNDLE_TYPES:
            target = extracted / bundle_type
            with zipfile.ZipFile(args.bundles_dir / BUNDLE_FILENAMES[bundle_type]) as archive:
                archive.extractall(target)

        sources = ContentFreezeSources(
            core_matrices=extracted / "core_matrices",
            main_results=extracted / "main_results",
            # The bootstrap's replicate-level .npy arrays live beside the
            # robustness run's own output, not inside the 03 ZIP, so Task 3
            # reads them from the run directory the caller names.
            robustness=args.robustness_dir,
            llm_case_study=extracted / "llm_case_study",
            menu_banks=args.menu_banks,
            llm_published_slot=args.llm_slot,
            run_id=args.run_id,
            official=args.track == "official",
        )

        staging = args.staging_dir or (extracted / "deliverables")
        snapshot = source_snapshot()
        dirty = _uncommitted_code_paths()
        if dirty:
            print(
                f"WARNING: {len(dirty)} tracked code file(s) differ from HEAD ({', '.join(dirty[:5])}"
                f"{', ...' if len(dirty) > 5 else ''}). The recorded source snapshot describes the "
                "edited working tree, not any committed state. Commit first if that is not intended.",
                file=sys.stderr,
            )
        result = run_content_freeze(sources, staging, source_snapshot=snapshot)

        core_manifest = json.loads((extracted / "core_matrices" / "manifest.json").read_text(encoding="utf-8"))
        zip_bytes = build_content_freeze_bundle(
            result,
            run_id=core_manifest.get("run_id", args.run_id),
            full_config_hash=core_manifest.get("full_config_hash", ""),
            matrix_bundle_id=core_manifest.get("matrix_bundle_id"),
            source_snapshot=snapshot,
            analysis_implementation_version=str(core_manifest.get("analysis_implementation_version", "")),
            audited_bundle_checksums=audited_bundle_checksums(args.bundles_dir),
            official=args.track == "official",
            data_source=core_manifest.get("data_source") or (
                "external" if args.track == "official" else "demo_synthetic"
            ),
            menu_bank_hash=core_manifest.get("menu_bank_hash"),
            agent_registry_hash=core_manifest.get("agent_registry_hash"),
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(zip_bytes)
    print(f"wrote {args.output} ({len(zip_bytes):,} bytes)")
    print(f"CONTENT-FREEZE STATUS: {result.status}")
    for index, item in enumerate(result.blocking_items, start=1):
        print(f"  blocking {index}: {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
