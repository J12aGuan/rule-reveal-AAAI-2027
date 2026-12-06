#!/usr/bin/env python3
"""Assemble the ONE immutable reproducibility package (Work Packet J10),
numbered 06, from the already-built, already-verified official bundles.

Usage (the "one clean reproduction command" for the packaging step):

    python scripts/build_reproducibility_package.py \\
        --bundles-dir path/to/Output \\
        --output path/to/Output/06_reproducibility_package_seed2099.zip

--bundles-dir must contain 01_core_matrices_seed2099.zip,
02_main_results_seed2099.zip, 03_robustness_seed2099.zip, and
04_llm_case_study_seed2099.zip (produced by rulereveal.server's
build-official-analysis / download-official endpoints -- see
portable_validator/README.md for that upstream step, which this script does
NOT redo: it packages already-computed, already-checksummed bundles, it
never recomputes a scientific result).

05_content_freeze_verification_seed2099.zip (scripts/build_content_freeze_
bundle.py) is packaged too when it is present in --bundles-dir, and its
absence is recorded in MANIFEST.json's optional_bundles_omitted rather
than passing silently.

The actual packaging logic lives in rulereveal.reproducibility_package,
shared with the dashboard's own "Reproducibility Package" bundle card
(Paper Deliverables tab) so the CLI and the UI button can never diverge in
what they produce.

Output: one ZIP containing every packaged bundle unchanged, a MANIFEST.json
(per-bundle sha256 + the registry/menu-bank/source-snapshot
identity), REPRODUCE.md (the exact upstream commands that produced each
bundle), AAAI_CHECKLIST.md, requirements-frozen.txt (pinned dependency
versions), and CLAIM_LEDGER.json/.html (copied straight out of
03_robustness's own claim_audit.json/.html -- the SAME claim-to-source
ledger, never a second one).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rulereveal.bundle_common import BUNDLE_FILENAMES  # noqa: E402
from rulereveal.reproducibility_package import (  # noqa: E402
    BUNDLE_TYPE_ORDER,
    OPTIONAL_BUNDLE_TYPE_ORDER,
    build_reproducibility_package,
)
from rulereveal.source_snapshot import source_snapshot  # noqa: E402

BUNDLE_FILENAMES_ON_DISK = tuple(BUNDLE_FILENAMES[bundle_type] for bundle_type in BUNDLE_TYPE_ORDER)


def build_from_bundles_dir(bundles_dir: Path) -> bytes:
    bundle_bytes: dict[str, bytes] = {}
    for bundle_type, filename in zip(BUNDLE_TYPE_ORDER, BUNDLE_FILENAMES_ON_DISK):
        path = bundles_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"required bundle {filename!r} not found in {bundles_dir}")
        bundle_bytes[bundle_type] = path.read_bytes()

    # Bundle 05 is packaged when it has been built for this run and skipped
    # (recorded in MANIFEST.json's optional_bundles_omitted) when it has
    # not, so an older bundles-dir still produces a valid package.
    for bundle_type in OPTIONAL_BUNDLE_TYPE_ORDER:
        path = bundles_dir / BUNDLE_FILENAMES[bundle_type]
        if path.is_file():
            bundle_bytes[bundle_type] = path.read_bytes()

    frozen_requirements = REPO_ROOT / "requirements-frozen.txt"
    requirements_bytes = frozen_requirements.read_bytes() if frozen_requirements.is_file() else b""

    return build_reproducibility_package(
        bundle_bytes, official=True, requirements_frozen_bytes=requirements_bytes, source_snapshot=source_snapshot(),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    package_bytes = build_from_bundles_dir(args.bundles_dir)
    args.output.write_bytes(package_bytes)
    print(f"wrote {args.output} ({len(package_bytes)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
