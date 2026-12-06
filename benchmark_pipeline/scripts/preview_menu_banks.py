#!/usr/bin/env python3
"""Generate self-contained HTML previews for one or all saved runs.

Usage (single run, unambiguous run ID -- preferred):
    python scripts/preview_menu_banks.py \\
        --data-dir data/generated \\
        --output-dir previews \\
        --run-id seed_2027_cfg_19f89a80c421 \\
        --menus-per-bank 5

Usage (single run, seed + short config hash):
    python scripts/preview_menu_banks.py --seed 2027 --config-hash 19f89a80c421

Usage (every valid saved run):
    python scripts/preview_menu_banks.py --all-runs

This reads whatever CSV content currently exists for the selected run(s)
under --data-dir/runs/, so if generate_menu_banks.py's automatic preview
regeneration was skipped (via --skip-previews) or a run's CSVs were edited
by hand, running this command brings that run's HTML previews back in
sync. Afterward, previews/index.html and both catalogs
(data/generated/catalog.json, previews/catalog.json) are rebuilt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rulereveal import run_catalog  # noqa: E402
from rulereveal.generators.common import positive_int  # noqa: E402
from rulereveal.run_identity import SHORT_HASH_LENGTH, is_valid_run_id  # noqa: E402
from rulereveal.validation import ValidationError  # noqa: E402
from rulereveal.visualization import (  # noqa: E402
    RunContext,
    generate_experiment_setup_page,
    generate_preview_index,
    generate_run_previews,
)

_HEX_DIGITS = set("0123456789abcdef")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render HTML previews for one or all saved runs.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--output-dir", type=Path, default=Path("previews"))
    parser.add_argument("--menus-per-bank", type=positive_int, default=5)
    parser.add_argument("--run-id", type=str, default=None, help="Unambiguous run selector, e.g. seed_2027_cfg_19f89a80c421.")
    parser.add_argument("--seed", type=int, default=None, help="Use together with --config-hash.")
    parser.add_argument("--config-hash", type=str, default=None, help="Short (12 hex char) config hash; use with --seed.")
    parser.add_argument("--all-runs", action="store_true", help="Regenerate previews for every valid saved run.")
    args = parser.parse_args()

    selectors = [
        bool(args.run_id),
        bool(args.seed is not None or args.config_hash is not None),
        args.all_runs,
    ]
    if sum(selectors) == 0:
        parser.error("specify exactly one of --run-id, --seed/--config-hash, or --all-runs")
    if sum(selectors) > 1:
        parser.error("--run-id, --seed/--config-hash, and --all-runs are mutually exclusive")
    if selectors[1] and (args.seed is None or args.config_hash is None):
        parser.error("--seed and --config-hash must be given together")
    if args.config_hash is not None:
        chash = args.config_hash.lower()
        if len(chash) != SHORT_HASH_LENGTH or not set(chash) <= _HEX_DIGITS:
            parser.error(f"--config-hash must be exactly {SHORT_HASH_LENGTH} hex characters, got {args.config_hash!r}")
        args.config_hash = chash
    if args.run_id is not None and not is_valid_run_id(args.run_id):
        parser.error(f"--run-id {args.run_id!r} is not a valid run ID (expected seed_<int>_cfg_<12 hex characters>)")

    return args


def _resolve_run_id(args: argparse.Namespace) -> str:
    if args.run_id is not None:
        return args.run_id
    return f"seed_{args.seed}_cfg_{args.config_hash}"


def main() -> None:
    args = _parse_args()
    runs_root = args.data_dir / "runs"
    preview_runs_root = args.output_dir / "runs"

    if args.all_runs:
        records = run_catalog.discover_runs(runs_root)
        if not records:
            print(f"No valid runs found under {runs_root}")
            return
        target_records = records
    else:
        run_id = _resolve_run_id(args)
        run_dir = runs_root / run_id
        try:
            record = run_catalog.load_and_validate_run_manifest(run_dir)
        except ValidationError as exc:
            print(f"Cannot preview run {run_id}: {exc}", file=sys.stderr)
            sys.exit(1)
        target_records = [record]

    for record in target_records:
        run_preview_dir = preview_runs_root / record.run_id
        run_context = RunContext(
            run_id=record.run_id, root_seed=record.root_seed, short_config_hash=record.short_config_hash
        )
        results = generate_run_previews(record.run_dir, run_preview_dir, args.menus_per_bank, run_context)
        for result in results:
            print(f"Wrote {result.path} ({result.num_displayed} of {result.num_total} menus)")

    # Rebuild previews/index.html and both catalogs from whatever is now on disk.
    all_records = run_catalog.discover_runs(runs_root)
    data_catalog = run_catalog.build_data_catalog(all_records)
    run_catalog.write_catalog(data_catalog, args.data_dir / "catalog.json")

    preview_catalog = run_catalog.build_preview_catalog(all_records, preview_runs_root)
    run_catalog.write_catalog(preview_catalog, args.output_dir / "catalog.json")
    index_path = generate_preview_index(args.output_dir, preview_catalog)
    experiment_setup_path = generate_experiment_setup_page(args.output_dir, all_records)

    print(f"Data catalog: {args.data_dir / 'catalog.json'}")
    print(f"Preview catalog: {args.output_dir / 'catalog.json'}")
    print(f"Preview index: {index_path}")
    print(f"Experiment setup page: {experiment_setup_path}")


if __name__ == "__main__":
    main()
