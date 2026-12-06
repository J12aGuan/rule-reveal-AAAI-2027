"""J4: calibration-only cutoff audit, preserving the submitted code path.

``audit_predictions(records, output_dir, source_root=...)`` accepts full-precision
observation dictionaries. Required keys are domain, agent_id, split,
novelty_score, predicted_regret, actual_regret. Optional keys include
population (external groups must be named separately) and represented_family.
Call once per fixed suite/readout/regime, or provide group_fields to distinguish
several configurations. It never selects a threshold using test observations.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
from pathlib import Path
import sys
from collections import defaultdict


def _bool(value):
    return value is True or str(value).lower() in {"true", "1", "yes"}


def _validate(records):
    clean = []
    seen = set()
    for original in records:
        row = dict(original)
        if row.get("split") not in {"calibration", "test"}:
            raise ValueError("Every observation must explicitly identify calibration or test")
        for field in ("domain", "agent_id"):
            if not row.get(field):
                raise ValueError(f"Missing {field}")
        for field in ("novelty_score", "predicted_regret", "actual_regret"):
            row[field] = float(row[field])
            if not math.isfinite(row[field]):
                raise ValueError(f"Non-finite {field} for {row['agent_id']}")
        if not 0 <= row["novelty_score"] <= 1:
            raise ValueError("Normalized Hamming novelty must be in [0, 1]")
        # Called after configuration partitioning; duplicate IDs must never be
        # silently overwritten when dictionaries are made for production code.
        identity = (row["split"], row["agent_id"])
        if identity in seen:
            raise ValueError(f"Duplicate observation: {identity}")
        seen.add(identity)
        row["prediction_error"] = abs(row["predicted_regret"] - row["actual_regret"])
        clean.append(row)
    return clean


def _summary(rows, threshold):
    # Production risk_coverage_curve reduces errors in sorted agent-ID order
    # with Python sum/count. Preserve both details at an eligibility boundary.
    accepted = sorted([r for r in rows if threshold is not None and r["novelty_score"] <= threshold], key=lambda r: r["agent_id"])
    rejected = sorted([r for r in rows if threshold is None or r["novelty_score"] > threshold], key=lambda r: r["agent_id"])
    return {
        "total_count": len(rows), "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "coverage": len(accepted) / len(rows) if rows else None,
        "accepted_mae": sum(r["prediction_error"] for r in accepted) / len(accepted) if accepted else None,
        "rejected_mae": sum(r["prediction_error"] for r in rejected) / len(rejected) if rejected else None,
        "accepted_error_gt_005_count": sum(r["prediction_error"] > .05 for r in accepted),
        "accepted_ids": json.dumps(sorted(r["agent_id"] for r in accepted)),
        "rejected_ids": json.dumps(sorted(r["agent_id"] for r in rejected)),
    }


def select_paper_cutoff(calibration_records, *, maximum_calibration_mae=.05,
                        min_accepted_count=10):
    """Choose the largest eligible observed q; this API rejects any test row."""
    rows = _validate(calibration_records)
    if not rows or any(r["split"] != "calibration" for r in rows):
        raise ValueError("Cutoff selection requires nonempty calibration-only observations")
    if min_accepted_count < 1 or not math.isfinite(maximum_calibration_mae) or maximum_calibration_mae < 0:
        raise ValueError("Minimum count must be positive and MAE tolerance nonnegative/finite")
    grid = sorted({r["novelty_score"] for r in rows})
    feasible = [cutoff for cutoff in grid
                if (summary := _summary(rows, cutoff))["accepted_count"] >= min_accepted_count
                and summary["accepted_mae"] <= maximum_calibration_mae]
    cutoff = max(feasible) if feasible else None
    return {"rule": "paper_largest_observed", "threshold_source": "calibration",
            "threshold": cutoff, "status": "abstain_all" if cutoff is None else "threshold_found",
            "maximum_calibration_mae": maximum_calibration_mae,
            "minimum_accepted_count": min_accepted_count,
            "candidate_grid": grid, "feasible_cutoffs": feasible,
            **_summary(rows, cutoff)}


def _populations(test):
    """Original core gets all/represented/outside rows; external groups stay separate."""
    populations = defaultdict(list)
    for row in test:
        population = row.get("population") or row.get("group")
        if population in {None, "", "core", "original_test", "all_original_test",
                          "represented_family", "outside_family", "represented_family_test", "outside_family_test"}:
            populations["all_original_test"].append(row)
            if "represented_family" in row:
                name = "represented_family_test" if _bool(row["represented_family"]) else "outside_family_test"
                populations[name].append(row)
            elif population in {"represented_family", "outside_family", "represented_family_test", "outside_family_test"}:
                populations[population.removesuffix("_test") + "_test"].append(row)
        else:
            populations[population].append(row)
    return populations


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty result table: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit_predictions(records, output_dir, *, source_root=None,
                      group_fields=("domain",), tolerances=(.025, .05, .10),
                      minimum_counts=(10, 20)):
    """Export submitted sensitivity, explicit paper-rule audit and risk/coverage.

    source_root may be the RuleReveal root or benchmark_pipeline/src directory.
    Output numbers are new reanalyses (A), while submitted-path regeneration is
    labeled R_candidate pending input/provenance checks by the caller.
    """
    if source_root:
        source = Path(source_root)
        if (source / "benchmark_pipeline" / "src").is_dir():
            source = source / "benchmark_pipeline" / "src"
        sys.path.insert(0, str(source))
    novelty = importlib.import_module("rulereveal.novelty")
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row.get(k, "") for k in group_fields)].append(row)
    if not groups:
        raise ValueError("No observations supplied; generated results are unavailable")

    submitted, grid_rows, audit_rows, sensitivity, curves = [], [], [], [], []
    for key, original in sorted(groups.items(), key=lambda item: str(item[0])):
        metadata = dict(zip(group_fields, key))
        rows = _validate(original)
        cal = [r for r in rows if r["split"] == "calibration"]
        test = [r for r in rows if r["split"] == "test"]
        if not cal or not test:
            raise ValueError(f"Both calibration and test observations required: {metadata}")
        q = {r["agent_id"]: r["novelty_score"] for r in cal}
        actual = {r["agent_id"]: r["actual_regret"] for r in cal}
        predicted = {r["agent_id"]: r["predicted_regret"] for r in cal}
        # The submitted function and defaults remain unchanged.
        for row in novelty.compute_threshold_sensitivity(q, actual, predicted):
            submitted.append({**metadata, "evidence_class": "R_candidate", **row})
        observed = sorted(set(q.values()))
        default_grid = sorted(set(observed) | {0., 1.})
        populations = _populations(test)
        for minimum in minimum_counts:
            for tolerance in tolerances:
                default = novelty.select_abstention_threshold_by_max_mae(
                    q, actual, predicted, maximum_calibration_mae=tolerance,
                    min_accepted_count=minimum)
                feasible = []
                for cutoff in default_grid:
                    summary = _summary(cal, cutoff)
                    eligible = summary["accepted_count"] >= minimum and summary["accepted_mae"] is not None and summary["accepted_mae"] <= tolerance
                    if cutoff in observed and eligible:
                        feasible.append(cutoff)
                    grid_rows.append({**metadata, "evidence_class": "A", "tolerance": tolerance,
                        "minimum_accepted_count": minimum, "cutoff": cutoff,
                        "observed_cutoff": cutoff in observed, "eligible": eligible,
                        **summary})
                paper_threshold = max(feasible) if feasible else None
                default_threshold = default["threshold"]
                cal_default = _summary(cal, default_threshold)
                cal_paper = _summary(cal, paper_threshold)
                audit_rows.append({**metadata, "evidence_class": "A", "tolerance": tolerance,
                    "minimum_accepted_count": minimum,
                    "default_candidate_grid": json.dumps(default_grid),
                    "paper_candidate_grid": json.dumps(observed),
                    "paper_feasible_cutoffs": json.dumps(feasible),
                    "default_threshold": default_threshold, "paper_threshold": paper_threshold,
                    "thresholds_equal": default_threshold == paper_threshold,
                    "calibration_accepted_ids_equal": cal_default["accepted_ids"] == cal_paper["accepted_ids"],
                    "default_calibration_count": cal_default["accepted_count"],
                    "paper_calibration_count": cal_paper["accepted_count"],
                    "default_calibration_mae": cal_default["accepted_mae"],
                    "paper_calibration_mae": cal_paper["accepted_mae"]})
                for rule, cutoff in (("submitted_default", default_threshold), ("paper_largest_observed", paper_threshold)):
                    calibration = _summary(cal, cutoff)
                    for population, agents in sorted(populations.items()):
                        sensitivity.append({**metadata, "evidence_class": "A", "rule": rule,
                            "threshold_source": "calibration", "tolerance": tolerance,
                            "minimum_accepted_count": minimum, "threshold": cutoff,
                            "status": "abstain_all" if cutoff is None else "threshold_found",
                            "calibration_accepted_count": calibration["accepted_count"],
                            "calibration_accepted_mae": calibration["accepted_mae"],
                            "population": population, **_summary(agents, cutoff)})
        for split, population, agents in [("calibration", "calibration", cal),
                *[("test", pop, agents) for pop, agents in sorted(populations.items())]]:
            for cutoff in [None, *[i / 8 for i in range(9)]]:
                curves.append({**metadata, "evidence_class": "A", "split": split,
                    "population": population, "threshold": cutoff,
                    "state": "abstain_all" if cutoff is None else "numeric_cutoff",
                    "descriptive_only": True, **_summary(agents, cutoff)})

    output_dir = Path(output_dir)
    tables = {"submitted_protocol_sensitivity.csv": submitted,
              "cutoff_candidate_grid.csv": grid_rows,
              "cutoff_rule_audit.csv": audit_rows,
              "threshold_sensitivity.csv": sensitivity,
              "risk_coverage.csv": curves}
    for filename, rows in tables.items():
        _write_csv(output_dir / filename, rows)
    return {name: len(rows) for name, rows in tables.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--group-fields", default="domain")
    args = parser.parse_args()
    with args.predictions.open(newline="", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
    result = audit_predictions(records, args.output_dir, source_root=args.source_root,
                               group_fields=tuple(args.group_fields.split(",")))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
