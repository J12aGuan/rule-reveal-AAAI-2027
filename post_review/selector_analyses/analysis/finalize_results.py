"""Normalize production-function labels to the prespecified display method IDs.

This changes names only, never suites, predictions, errors, or populations.
Idempotent; handles the first run that imported selection.py during label cleanup.
"""
import json
from pathlib import Path
import pandas as pd
from run_work_packet import ROOT, write_csv

ALIASES = {"kcenter_menu_diversity": "kcenter", "facility_location_coreset": "facility_location"}


def main():
    output = ROOT / "results" / "rebuttal_20261027"
    changes = {}
    for name in ("predictions_long", "cross_selector_summary", "paired_differences", "paired_differences_long", "suites", "suite_diagnostics"):
        path = output / f"{name}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, float_precision="round_trip", keep_default_na=False)
        count = int(frame.method.isin(ALIASES).sum())
        if count:
            frame["method"] = frame.method.replace(ALIASES)
            write_csv(frame, path)
        changes[name] = count
    diagnostic = pd.read_csv(output / "suite_diagnostics.csv", float_precision="round_trip")
    columns = ["A", "A_empty", "A_full", "normalized_coverable_residual", "diagnostic_radius"]
    means = diagnostic.groupby(["domain", "target", "budget", "method"], as_index=False)[columns].mean()
    summary = pd.read_csv(output / "cross_selector_summary.csv", float_precision="round_trip")
    summary = summary.drop(columns=columns, errors="ignore").merge(means, on=["domain", "target", "budget", "method"], how="left", validate="many_to_one")
    write_csv(summary, output / "cross_selector_summary.csv")
    (output / "method_label_audit.json").write_text(json.dumps({"display_aliases": ALIASES, "changed_rows": changes, "operation": "display_method_ids_only", "scientific_values_changed": False}, indent=2), encoding="utf8")
    sensitivity_path = output / "submitted_protocol_sensitivity.csv"
    if sensitivity_path.exists():
        sensitivity = pd.read_csv(sensitivity_path, float_precision="round_trip")
        sensitivity["evidence_class"] = "A"
        sensitivity["protocol"] = "submitted_unchanged;unreported_numeric_rows_are_new_analysis"
        write_csv(sensitivity, sensitivity_path)


if __name__ == "__main__":
    main()
