#!/usr/bin/env python3
"""Run J2 (deployment-weighted distances and pair weights) for one configuration.

Usage:
    python scripts/run_j2.py \\
        --menu-run-dir data/generated/runs/<run_id> \\
        --matrix-run-dir matrices/<run_id> \\
        --output-dir results/j2 \\
        --domain subset \\
        --deployment-condition matched_deployment \\
        --distance-type regret \\
        --mode graded

--output-dir is the shared **J2 results root** (e.g. results/j2), not a
single run's directory -- the run ID is always taken from the menu run's
own manifest and appended by this script itself, never left to the
caller's --output-dir convention (see "Result identity" below).

--menu-run-dir is one run of scripts/generate_menu_banks.py output.
--matrix-run-dir is the matrix producer's exported matrices for the *same* run_id --
one reference_agents.csv plus, per bank, a labeled actions.csv and
regret.csv (see docs/J2_DATA_CONTRACT.md; there is no menu_ids.csv or
the matrix producer-facing .npy -- menu IDs are the actions.csv/regret.csv column
headers). The data contract is always fully validated
(src/rulereveal/j2_data.py) before any calculation runs, and a mismatched
run_id between the two directories is rejected outright. J2's own result
matrices below (action_distance.npy etc.) are a separate, internal .npy
format unaffected by this.

--epsilon is required (and must be in [0, 1]) only in --mode threshold; it
must not be given at all in --mode graded (rejected, not silently
ignored -- see src/rulereveal/j2.py's build_pair_weights policy).
--deployment-weights is optional; uniform weights (1 / num_deployment_menus)
are used by default.

Matched-deployment and shifted-deployment are never combined: exactly one
--deployment-condition drives the distance calculation for this run. Both
action_distance and regret_distance are always computed and saved
regardless of --distance-type (so, e.g., a max-regret baseline run later
still has candidate regret and both deployment distances on hand), but only
--distance-type's matrix (selected_distance.npy) feeds pair_weights.

Result identity: results are published atomically under a directory keyed
by *both* the (menu run, domain, deployment condition, distance type,
mode, epsilon) configuration *and* a short hash of every input's actual
content (agent priors, resolved deployment weights, and the candidate +
selected-deployment actions.csv/regret.csv files) --

    <output-dir>/<run_id>/<domain>/<deployment-condition>/<distance-type>/<mode>/inputs_<hash12>/
    <output-dir>/<run_id>/<domain>/<deployment-condition>/<distance-type>/threshold/eps_<epsilon>/inputs_<hash12>/

so two different run IDs, or the same configuration re-run after editing
priors/weights/matrices, can never silently overwrite each other's result
-- each distinct input content gets its own inputs_<hash12> directory, and
old ones are left in place. Re-running with byte-identical inputs resolves
to the same inputs_<hash12> directory and republishes it (matching the
menu generator's own "same identity, same output" convention). Every result's config.json records the run_id/config that produced it and
runtime.json records the exact checksums that went into the hash, so
(for a future dashboard) a configuration's status relative to the
*current* source files can be classified by recomputing today's expected
inputs_<hash12> and checking what exists on disk for that configuration:
current (an inputs_<hash12> matching today's hash exists), stale (that
configuration directory exists but only contains other, non-matching
inputs_<hash12> subdirectories -- something changed since they were
computed), or missing (the configuration directory doesn't exist at all).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rulereveal import deployment_weights, j2  # noqa: E402
from rulereveal.generators.common import sha256_of_file  # noqa: E402
from rulereveal.j2_data import load_rule_reveal_data, validate_rule_reveal_data  # noqa: E402
from rulereveal.schemas import (  # noqa: E402
    DEPLOYMENT_WEIGHT_COLUMNS,
    MENU_COVERAGE_COLUMNS,
    PAIR_INDEX_COLUMNS,
    PAIR_WEIGHTS_COLUMNS,
)
from rulereveal.source_snapshot import source_snapshot  # noqa: E402
from rulereveal.validation import ValidationError  # noqa: E402

DOMAIN_CHOICES = ("subset", "scheduling")
DEPLOYMENT_CHOICES = ("matched_deployment", "shifted_deployment")
DISTANCE_CHOICES = ("action", "regret")
MODE_CHOICES = ("graded", "threshold")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run J2 for one (domain, deployment condition, distance, mode) configuration.")
    parser.add_argument("--menu-run-dir", type=Path, required=True)
    parser.add_argument("--matrix-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Shared J2 results root, e.g. results/j2 (run_id is appended automatically).")
    parser.add_argument("--domain", choices=DOMAIN_CHOICES, required=True)
    parser.add_argument("--deployment-condition", choices=DEPLOYMENT_CHOICES, required=True)
    parser.add_argument("--distance-type", choices=DISTANCE_CHOICES, required=True)
    parser.add_argument("--mode", choices=MODE_CHOICES, required=True)
    parser.add_argument("--epsilon", type=float, default=None, help="Required in threshold mode; must not be given in graded mode.")
    parser.add_argument("--deployment-weights", type=Path, default=None, help="Optional custom deployment-weight CSV. Defaults to uniform.")
    args = parser.parse_args()

    if args.mode == "threshold":
        if args.epsilon is None:
            parser.error("--epsilon is required when --mode threshold")
        if not (0.0 <= args.epsilon <= 1.0):
            parser.error(f"--epsilon must be between 0 and 1, got {args.epsilon}")
    elif args.epsilon is not None:
        parser.error("--epsilon must not be given when --mode graded (graded mode never uses epsilon)")

    return args


def _source_snapshot() -> str | None:
    """Anonymous checksum of the producing source tree. Deliberately not a
    git commit id (publicly resolvable); see rulereveal.source_snapshot."""
    return source_snapshot()


def _sha256_of_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _input_content_hash(checksums: dict) -> str:
    """Short, deterministic hash of every input's content, for result identity.

    Combines the run_id, config selectors, and every input checksum
    (agent priors, resolved deployment weights, candidate + selected
    deployment actions.csv/regret.csv) into one hash -- so a result
    directory's identity changes whenever *any* of these change, and never
    otherwise. Dict is sorted before hashing so key order never matters.
    """
    canonical = json.dumps(checksums, sort_keys=True, separators=(",", ":"))
    return _sha256_of_text(canonical)[:12]


def _result_dir(output_dir: Path, run_id: str, args: argparse.Namespace, input_hash: str) -> Path:
    parts = [output_dir, run_id, args.domain, args.deployment_condition, args.distance_type, args.mode]
    result_dir = Path(*[str(p) for p in parts])
    if args.mode == "threshold":
        result_dir = result_dir / f"eps_{args.epsilon:.4f}"
    return result_dir / f"inputs_{input_hash}"


def main() -> None:
    args = _parse_args()
    started_at = datetime.now(timezone.utc)
    start_time = time.monotonic()

    try:
        data = load_rule_reveal_data(args.menu_run_dir, args.matrix_run_dir)
        validation_summary = validate_rule_reveal_data(data)
    except ValidationError as exc:
        print(f"J2 data-contract validation failed: {exc}", file=sys.stderr)
        sys.exit(1)

    run_id = data["manifest"]["run_id"]
    domain_data = data["domains"][args.domain]
    candidate_bank = domain_data["banks"]["candidate"]
    deployment_bank = domain_data["banks"][args.deployment_condition]

    reference_agents_df = data["reference_agents"].sort_values("agent_index", kind="mergesort").reset_index(drop=True)
    prior = reference_agents_df["current_prior"].to_numpy(dtype=float)
    num_agents = len(reference_agents_df)

    candidate_menu_ids = domain_data["menu_bank_menu_ids"]["candidate"]
    deployment_menu_ids = domain_data["menu_bank_menu_ids"][args.deployment_condition]

    weights_context = f"{args.domain}/{args.deployment_condition}"
    try:
        weights_df = deployment_weights.resolve_deployment_weights(
            deployment_menu_ids, args.deployment_weights, weights_context
        )
    except ValidationError as exc:
        print(f"Invalid deployment weights: {exc}", file=sys.stderr)
        sys.exit(1)
    weights_vec = deployment_weights.weight_vector(weights_df)

    # Both distances are always computed from the *same* single deployment
    # bank (matched OR shifted, never combined) so the unused one is still
    # available on disk for later analysis.
    action_distance = j2.compute_action_distance(deployment_bank["actions"], weights_vec)
    regret_distance = j2.compute_regret_distance(deployment_bank["regret"], weights_vec)
    selected_distance = action_distance if args.distance_type == "action" else regret_distance

    epsilon = args.epsilon if args.mode == "threshold" else None
    try:
        pair_weights = j2.build_pair_weights(selected_distance, prior, args.mode, epsilon=epsilon)
    except ValueError as exc:
        print(f"Invalid J2 configuration: {exc}", file=sys.stderr)
        sys.exit(1)

    coverage = j2.build_menu_coverage(candidate_bank["actions"])
    pair_index = j2.build_pair_index(num_agents)

    # --- Assemble human-readable CSV outputs ---------------------------------

    agent_ids = reference_agents_df["agent_id"].tolist()
    pair_index_rows = [
        {"pair_bit_index": k, "agent_i_index": i, "agent_i_id": agent_ids[i], "agent_j_index": j, "agent_j_id": agent_ids[j]}
        for k, (i, j) in enumerate(pair_index)
    ]
    pair_index_df = pd.DataFrame(pair_index_rows, columns=PAIR_INDEX_COLUMNS)

    pair_weight_rows = []
    for k, (i, j) in enumerate(pair_index):
        pair_weight_rows.append(
            {
                "agent_i_index": i,
                "agent_i_id": agent_ids[i],
                "agent_j_index": j,
                "agent_j_id": agent_ids[j],
                "distance": float(selected_distance[i, j]),
                "prior_i": float(prior[i]),
                "prior_j": float(prior[j]),
                "pair_weight": float(pair_weights[i, j]),
                "mode": args.mode,
                "epsilon": epsilon,
            }
        )
    pair_weights_csv_df = pd.DataFrame(pair_weight_rows, columns=PAIR_WEIGHTS_COLUMNS)

    coverage_rows = [
        {
            "menu_index": idx,
            "menu_id": menu_id,
            "coverage_bitset_decimal": str(bitset),
            "num_pairs_covered": bin(bitset).count("1"),
        }
        for idx, (menu_id, bitset) in enumerate(zip(candidate_menu_ids, coverage))
    ]
    coverage_df = pd.DataFrame(coverage_rows, columns=MENU_COVERAGE_COLUMNS)

    # --- Result identity: hash every input's actual content up front, so the
    # result path itself (not just a post-hoc checksum record) changes
    # whenever run_id, priors, weights, or matrix content changes. --------

    candidate_matrix_dir = args.matrix_run_dir / args.domain / "candidate"
    deployment_matrix_dir = args.matrix_run_dir / args.domain / args.deployment_condition

    matrix_checksums = {
        "candidate_actions_csv": sha256_of_file(candidate_matrix_dir / "actions.csv"),
        "candidate_regret_csv": sha256_of_file(candidate_matrix_dir / "regret.csv"),
        "deployment_actions_csv": sha256_of_file(deployment_matrix_dir / "actions.csv"),
        "deployment_regret_csv": sha256_of_file(deployment_matrix_dir / "regret.csv"),
    }
    agent_prior_checksum = _sha256_of_text(reference_agents_df.to_csv(index=False))
    deployment_weight_checksum = _sha256_of_text(weights_df.to_csv(index=False))

    input_hash = _input_content_hash(
        {
            "run_id": run_id,
            "domain": args.domain,
            "deployment_condition": args.deployment_condition,
            "distance_type": args.distance_type,
            "mode": args.mode,
            "epsilon": epsilon,
            "agent_prior_checksum": agent_prior_checksum,
            "deployment_weight_checksum": deployment_weight_checksum,
            **matrix_checksums,
        }
    )

    # --- Publish atomically: build in a temp sibling dir, then rename -------

    result_dir = _result_dir(args.output_dir, run_id, args, input_hash)
    tmp_dir = result_dir.parent / f".tmp-{result_dir.name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    try:
        np.save(tmp_dir / "action_distance.npy", action_distance)
        np.save(tmp_dir / "regret_distance.npy", regret_distance)
        np.save(tmp_dir / "selected_distance.npy", selected_distance)
        np.save(tmp_dir / "pair_weights.npy", pair_weights)
        pair_weights_csv_df.to_csv(tmp_dir / "pair_weights.csv", index=False)
        pair_index_df.to_csv(tmp_dir / "pair_index.csv", index=False)
        coverage_df.to_csv(tmp_dir / "menu_coverage.csv", index=False)
        weights_df.to_csv(tmp_dir / "deployment_weights.csv", index=False)
        reference_agents_df.to_csv(tmp_dir / "reference_agents.csv", index=False)

        config = {
            "run_id": run_id,
            "domain": args.domain,
            "deployment_condition": args.deployment_condition,
            "distance_type": args.distance_type,
            "mode": args.mode,
            "epsilon": epsilon,
            "input_hash": input_hash,
            "deployment_weighting": "custom" if args.deployment_weights is not None else "uniform",
            "deployment_weights_source": str(args.deployment_weights) if args.deployment_weights is not None else None,
            "menu_run_dir": str(args.menu_run_dir),
            "matrix_run_dir": str(args.matrix_run_dir),
            "num_agents": num_agents,
            "num_candidate_menus": len(candidate_menu_ids),
            "num_deployment_menus": len(deployment_menu_ids),
            "generator_version": data["manifest"]["generator_version"],
            "full_config_hash": data["manifest"]["full_config_hash"],
        }
        (tmp_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        (tmp_dir / "validation.json").write_text(
            json.dumps(validation_summary, indent=2, sort_keys=True), encoding="utf-8"
        )

        finished_at = datetime.now(timezone.utc)
        runtime = {
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "runtime_seconds": time.monotonic() - start_time,
            "source_snapshot": _source_snapshot(),
            "input_hash": input_hash,
            "agent_prior_checksum": agent_prior_checksum,
            "deployment_weight_checksum": deployment_weight_checksum,
            "matrix_checksums": matrix_checksums,
        }
        (tmp_dir / "runtime.json").write_text(json.dumps(runtime, indent=2, sort_keys=True), encoding="utf-8")

        if result_dir.exists():
            shutil.rmtree(result_dir)
        result_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir.rename(result_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        raise

    print(f"Run ID: {run_id}")
    print(f"  domain: {args.domain}  deployment: {args.deployment_condition}  "
          f"distance: {args.distance_type}  mode: {args.mode}" + (f"  epsilon: {epsilon}" if epsilon is not None else ""))
    print(f"  agents: {num_agents}  candidate menus: {len(candidate_menu_ids)}  deployment menus: {len(deployment_menu_ids)}")
    print(f"  results: {result_dir}")


if __name__ == "__main__":
    main()
