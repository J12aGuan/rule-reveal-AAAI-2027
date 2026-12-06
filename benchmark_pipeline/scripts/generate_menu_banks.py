#!/usr/bin/env python3
"""Generate one RuleReveal menu-bank run from YAML configuration.

Usage:
    python scripts/generate_menu_banks.py \\
        --subset-config configs/subset_generation.yaml \\
        --scheduling-config configs/scheduling_generation.yaml \\
        --output-dir data/generated \\
        --seed 2027 \\
        --preview-output-dir previews \\
        --menus-per-preview 5

--output-dir is the *generated-runs root* (data/generated), not a single
run's directory. Every unique combination of (root seed, subset config,
scheduling config, generator version) gets its own run directory at
data/generated/runs/<run_id>/ and is never overwritten by a run with a
different seed or configuration; --preview-output-dir works the same way
for previews/runs/<run_id>/. Run identity is computed by
src/rulereveal/run_identity.py.

Six banks are produced per run: for each of the two domains, one 500-menu
candidate bank (250 standard + 250 stress, candidate_condition field) and
1,000 paired matched_deployment/shifted_deployment menus (sharing a
base_menu_id, differing only in item risk or job deadline -- see
docs/MENU_BANK_DESIGN.md). Every generation attempt (accepted or rejected
by the oracle-tie/feasibility filter) is logged to that bank's
menu_summary.csv; rejected attempts are never published in menus.csv.

Use --num-menus to override every bank's target menu count uniformly (for
smoke testing only -- not part of run identity, so reusing an existing run
ignores it).

If the resolved run already exists and passes validation, it is reused
(not regenerated) unless --force is given; --force replaces only that
exact run directory, never any other run (--force is a CLI-only escape
hatch -- the dashboard's Generate tab never exposes it; see
rulereveal.server's /api/generate-run, which always refuses to overwrite an
existing active run). All six banks for a new or forced run are generated
and validated in memory first, then written into a temporary sibling
directory and atomically published -- so a failed run never leaves
partially written output. Once a run's CSVs are published (or reused), its
six HTML previews are regenerated automatically by reading those CSVs
(pass --skip-previews to disable this), and both catalogs
(data/generated/catalog.json, previews/catalog.json) plus
previews/index.html are rebuilt. CSV/manifest generation and preview
generation are separate completion stages: a preview failure never deletes
or touches the already-published CSVs, but still causes a nonzero exit.

A run's manifest.json records run_status: "sample" if any bank's actual
menu count is below its full configured target (--num-menus was used, or a
future --sample-size workflow), else "generated" -- generation never marks
a run "frozen" on its own, even when every bank hits its full target count.
Freezing is always a separate, explicit, manual action (see the dashboard's
Runs view / rulereveal.server's /api/runs/{run_id}/freeze); only a
"frozen" run's config hash should ever be treated as final-compatible when
attaching the matrix producer's matrices (see docs/J2_DATA_CONTRACT.md and the
dashboard's provisional/generated/frozen labeling).

The actual generation logic (config parity checks, per-bank generation,
atomic publish, catalog/preview rebuild) lives in
src/rulereveal/generation_runner.py, so it can also be called in-process
from the dashboard's background generation job -- this script is a thin
CLI wrapper around rulereveal.generation_runner.generate_run().
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rulereveal.generation_runner import generate_run  # noqa: E402
from rulereveal.generators.common import positive_int  # noqa: E402
from rulereveal.validation import ValidationError  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one RuleReveal menu-bank run.")
    parser.add_argument("--subset-config", type=Path, required=True)
    parser.add_argument("--scheduling-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Generated-runs root (e.g. data/generated).")
    parser.add_argument("--seed", type=int, required=True, help="Root seed for deterministic generation.")
    parser.add_argument(
        "--num-menus", type=int, default=None,
        help="Override candidate_standard_menus, candidate_stress_menus, and deployment_templates "
             "uniformly (for smoke testing). Not part of run identity: reusing an existing run ignores this.",
    )
    parser.add_argument(
        "--preview-output-dir", type=Path, default=Path("previews"),
        help="Preview root (e.g. previews). Defaults to previews.",
    )
    parser.add_argument(
        "--menus-per-preview", type=positive_int, default=5,
        help="How many menus to display per preview page. Must be a positive integer. Defaults to 5.",
    )
    parser.add_argument(
        "--skip-previews", action="store_true",
        help="Generate/validate and catalog the run without regenerating HTML previews.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="If the resolved run already exists, atomically regenerate and replace it. "
             "Never affects any other run. CLI-only -- never exposed by the dashboard.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    stages_seen: list[str] = []

    def on_stage(stage: str) -> None:
        stages_seen.append(stage)
        print(f"[{stage}]", file=sys.stderr)

    try:
        result = generate_run(
            subset_config_path=args.subset_config,
            scheduling_config_path=args.scheduling_config,
            seed=args.seed,
            output_dir=args.output_dir,
            preview_output_dir=None if args.skip_previews else args.preview_output_dir,
            num_menus=args.num_menus,
            menus_per_preview=args.menus_per_preview,
            skip_previews=args.skip_previews,
            force=args.force,
            on_stage=on_stage,
        )
    except ValidationError as exc:
        if "reusing_existing_run" in stages_seen:
            print(f"Existing run failed validation: {exc}\nRerun with --force to regenerate it.", file=sys.stderr)
        else:
            print(f"Generation failed: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        if "rendering_previews" in stages_seen:
            print(f"Menu-bank generation succeeded, but HTML preview generation failed: {exc}", file=sys.stderr)
        else:
            print(f"Menu-bank generation failed: {exc}", file=sys.stderr)
        sys.exit(1)

    run_id = result["run_id"]
    if "reusing_existing_run" in stages_seen:
        print(f"Run {run_id} already exists and is valid; reusing it.")
    elif "replacing_existing_run" in stages_seen:
        print(f"Replacing existing run {run_id} (--force)")
    else:
        print(f"Creating new run {run_id}")
    print(f"Run ID: {run_id}")
    print(f"  root seed: {args.seed}")
    print(f"  config hash: {result['full_config_hash']} (short: {result['short_config_hash']})")
    print(f"  run status: {result['run_status']}")
    print(f"  data dir: {result['run_dir']}")
    for line in result["summary_lines"]:
        print(f"  {line}")
    print(f"  manifest: {result['run_dir'] / 'manifest.json'}")
    print(f"  data catalog: {result['catalog_path']}")

    if args.skip_previews:
        print("  previews: skipped (--skip-previews)")
        return

    preview_results = result.get("preview_results", [])
    print(f"  previews: {result['preview_run_dir']} ({len(preview_results)} files)")
    for preview_result in preview_results:
        print(f"    {preview_result.path} ({preview_result.num_displayed} of {preview_result.num_total} menus)")

    print(f"  preview catalog: {result['preview_catalog_path']}")
    print(f"  preview index: {result['preview_index_path']}")
    print(f"  experiment setup page: {result['experiment_setup_path']}")


if __name__ == "__main__":
    main()
