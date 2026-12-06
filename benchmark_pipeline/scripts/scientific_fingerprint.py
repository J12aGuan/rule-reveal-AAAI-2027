#!/usr/bin/env python3
"""Compute and verify the run's scientific-input fingerprint (CLI).

Default mode prints the fingerprint of the live store's Seed package (and,
when present, the tie structure) and verifies the historical-witness
binding. Exit codes:

    0  fingerprint computed; binding (if checked) verified
    3  scientific-input mismatch: the witness is bound to different
       scientific inputs and must be rejected / re-validated
    1  ordinary error (missing artifacts, malformed inputs, ...)

The fingerprint ignores harmless timestamp and packaging differences by
construction; only Seed CSV content, configuration identity and the tie
structure's scientific content enter it.

``--write-binding`` regenerates docs/provenance/historical_tie_witness.binding.json
from the live artifacts. That is an audit act, NOT part of the reviewer
reproduction flow: it must only follow a full re-validation of the witness
(bundle 07 co-optimality proof) against the new inputs.

Usage:
    python scripts/scientific_fingerprint.py --run-id seed_2099_cfg_8f11d6007bac
    python scripts/scientific_fingerprint.py --run-id ... --skip-binding
    python scripts/scientific_fingerprint.py --run-id ... --write-binding
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rulereveal.artifact_store import (  # noqa: E402
    ArtifactMissingError,
    ArtifactStore,
    SEED_PACKAGE_FILENAME,
    validate_run_id,
)
from rulereveal.scientific_fingerprint import (  # noqa: E402
    ScientificInputMismatchError,
    build_binding,
    compute_fingerprint,
    default_binding_path,
    load_binding,
    verify_binding,
)
from rulereveal.tie_validation import (  # noqa: E402
    GENERATED_TIE_FILENAME,
    default_witness_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scientific-input fingerprint (compute / verify binding).")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--artifact-root", type=Path, default=None,
                        help="Live artifact store root; defaults to RULEREVEAL_ARTIFACT_ROOT or <repo>/reference_artifacts.")
    parser.add_argument("--skip-binding", action="store_true",
                        help="Only print the fingerprint; do not verify the witness binding.")
    parser.add_argument("--write-binding", action="store_true",
                        help="AUDIT ONLY: rewrite the witness binding from the live artifacts.")
    args = parser.parse_args()

    run_id = validate_run_id(args.run_id)
    store = ArtifactStore(args.artifact_root)
    seed_zip = store.resolve("Seed", run_id, SEED_PACKAGE_FILENAME)
    tie_zip = store.try_resolve("Generated_Input", run_id, GENERATED_TIE_FILENAME)

    fp = compute_fingerprint(seed_zip, tie_zip)
    print(json.dumps(fp.as_dict(), indent=2, sort_keys=True))

    if args.write_binding:
        if tie_zip is None:
            raise ArtifactMissingError(
                store.run_dir("Generated_Input", run_id) / GENERATED_TIE_FILENAME,
                "tie structure (required to write the witness binding)",
            )
        binding = build_binding(
            run_id=run_id, seed_zip=seed_zip, tie_zip=tie_zip, witness_path=default_witness_path()
        )
        default_binding_path().write_text(
            json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"binding written: {default_binding_path()}")
        return

    if args.skip_binding:
        return
    if tie_zip is None:
        print("tie structure not generated yet; binding not checked (rerun after "
              "producing Generated_Input to verify the witness binding)")
        return
    try:
        verify_binding(
            load_binding(),
            run_id=run_id,
            seed_zip=seed_zip,
            tie_zip=tie_zip,
            witness_path=default_witness_path(),
        )
    except ScientificInputMismatchError as exc:
        print(f"SCIENTIFIC-INPUT MISMATCH: {exc}", file=sys.stderr)
        sys.exit(3)
    print("witness binding verified: scientific inputs match the validated witness")


if __name__ == "__main__":
    main()
