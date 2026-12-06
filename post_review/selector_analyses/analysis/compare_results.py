"""Compare two result trees file by file (e.g. a fresh rerun against the shipped results).

CSV files are compared cell by cell: numeric columns within a tolerance
(default |a-b| <= 1e-12 + 1e-9|b|), all other columns exactly. JSON files are
compared recursively, ignoring run-specific keys: timestamps, elapsed time,
study id, cache status, interpreter path, and the whole-file hashes and sizes
of regenerated archives, whose manifests embed timestamps (payload hashes and
scientific fingerprints are still compared). Environment lines (interpreter
and package versions, platform) are reported separately and do not count as
differences. Other files are compared by bytes;
figures (png/svg/pdf) and zip bundles embed render metadata and timestamps,
so a byte difference there is reported but not counted as a failure.

Usage: python analysis/compare_results.py <reference_dir> <candidate_dir> [--report out.json]
Exit code 1 if any CSV/JSON/text file differs beyond tolerance or is missing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

VOLATILE = re.compile(r"(utc|_time|time_|elapsed|seconds|minutes|study_id|cache_status|cache_path|executable|started|updated|created"
                      r"|archive_sha256|core_sha256|manifest_sha256|input_hashes|^bundles$)", re.I)
ENVIRONMENT = re.compile(r"^(environment_ready_line|platform|machine|python)$")
BYTES_ONLY = {".png", ".svg", ".pdf", ".zip", ".gz"}


def compare_csv(a: Path, b: Path, atol: float, rtol: float):
    left = pd.read_csv(a, dtype=str, keep_default_na=False)
    right = pd.read_csv(b, dtype=str, keep_default_na=False)
    if list(left.columns) != list(right.columns):
        return False, {"columns_only_reference": sorted(set(left.columns) - set(right.columns)),
                       "columns_only_candidate": sorted(set(right.columns) - set(left.columns))}
    if len(left) != len(right):
        return False, {"rows_reference": len(left), "rows_candidate": len(right)}
    worst, bad = 0.0, {}
    for column in left.columns:
        x, y = left[column], right[column]
        if x.equals(y):
            continue
        nx, ny = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
        numeric = nx.notna() & ny.notna()
        text_differs = (~numeric & (x != y)).sum()
        close = np.isclose(nx[numeric], ny[numeric], atol=atol, rtol=rtol, equal_nan=True)
        if numeric.any():
            worst = max(worst, float(np.nanmax(np.abs(nx[numeric] - ny[numeric]))))
        if text_differs or not close.all():
            bad[column] = {"text_cells": int(text_differs), "numeric_cells_beyond_tolerance": int((~close).sum())}
    return not bad, {"max_abs_numeric_difference": worst, **({"columns": bad} if bad else {})}


def compare_json(x, y, path="", environment=None):
    if isinstance(x, dict) and isinstance(y, dict):
        out = []
        for key in sorted(set(x) | set(y)):
            if VOLATILE.search(str(key)):
                continue
            if ENVIRONMENT.search(str(key)):
                if environment is not None and x.get(key) != y.get(key):
                    environment.append(f"{path}/{key}: {x.get(key)!r} vs {y.get(key)!r}")
                continue
            if key not in x or key not in y:
                out.append(f"{path}/{key}: present on one side only")
            else:
                out += compare_json(x[key], y[key], f"{path}/{key}", environment)
        return out
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            return [f"{path}: length {len(x)} vs {len(y)}"]
        return [d for i, (u, v) in enumerate(zip(x, y)) for d in compare_json(u, v, f"{path}[{i}]", environment)]
    if isinstance(x, float) or isinstance(y, float):
        try:
            if np.isclose(float(x), float(y), atol=1e-12, rtol=1e-9, equal_nan=True):
                return []
        except (TypeError, ValueError):
            pass
    return [] if x == y else [f"{path}: {str(x)[:80]!r} vs {str(y)[:80]!r}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--atol", type=float, default=1e-12)
    parser.add_argument("--rtol", type=float, default=1e-9)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    files = lambda root: {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    reference, candidate = files(args.reference), files(args.candidate)
    report = {"reference": str(args.reference), "candidate": str(args.candidate),
              "only_in_reference": sorted(reference - candidate), "only_in_candidate": sorted(candidate - reference),
              "identical_bytes": [], "equal_within_tolerance": {}, "different": {}, "bytes_differ_render_only": [],
              "environment_differences": []}
    for name in sorted(reference & candidate):
        a, b = args.reference / name, args.candidate / name
        if a.read_bytes() == b.read_bytes():
            report["identical_bytes"].append(name)
        elif a.suffix in BYTES_ONLY:
            report["bytes_differ_render_only"].append(name)
        elif a.suffix == ".csv":
            ok, detail = compare_csv(a, b, args.atol, args.rtol)
            (report["equal_within_tolerance"] if ok else report["different"])[name] = detail
        elif a.suffix == ".json":
            diffs = compare_json(json.loads(a.read_text()), json.loads(b.read_text()), environment=report["environment_differences"])
            if diffs:
                report["different"][name] = diffs[:20]
            else:
                report["equal_within_tolerance"][name] = "differs only in run-specific keys"
        else:
            report["different"][name] = "text differs"
    summary = {key: len(value) for key, value in report.items() if isinstance(value, (list, dict))}
    print(json.dumps(summary, indent=1))
    for name, detail in report["different"].items():
        print(f"DIFFERENT {name}: {json.dumps(detail)[:400]}")
    for name in report["only_in_reference"]:
        print(f"MISSING in candidate: {name}")
    for line in sorted(set(report["environment_differences"])):
        print(f"ENVIRONMENT (not a difference) {line}")
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    sys.exit(1 if report["different"] or report["only_in_reference"] else 0)


if __name__ == "__main__":
    main()
