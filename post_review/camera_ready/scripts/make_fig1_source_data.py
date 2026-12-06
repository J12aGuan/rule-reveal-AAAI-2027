"""Collect the values plotted in Figure 1 into one file.

The submitted pipeline packages source data for Figure 2 but not for Figure 1:
panels (a) and (b) are read from the budget curves of Output bundle 02, and the
five panel-(c) ratios that are not the canonical one (subset, B = 8) are
computed while the bundle is built and are not saved. This script writes all of
them to fig_efficiency_source_data.json, so the figure can be redrawn from this
package alone.

Inputs
  --src      benchmark_pipeline/src of the parent package. Its own function
             rulereveal.main_results_bundle.build_figure1_ambiguity_rows turns
             the budget curves into the rows of panels (a) and (b), unchanged.
  --bundle   an unpacked Output bundle 02 (02_main_results_seed2099): the
             folders <domain>__shifted_deployment__action__graded/ with
             budget_curve.csv, and cross_regime.json.
  --ratios   family_library_analyses/J3/wrong_regime_ratios.csv of this layer.
             Panel (c) is the row "evaluated under lambda = 0 (shifted
             weights), suite selected under lambda = 1 (matched weights)" for
             action distance: matched-suite residual over shifted-suite
             residual, both under shifted weights.
  --out      output directory.

Check made here: the subset, B = 8 ratio, numerator and denominator from
--ratios must equal the canonical values stored in the bundle's
cross_regime.json (relative difference below 1e-9).

Usage
  python make_fig1_source_data.py --src <benchmark_pipeline/src> \
      --bundle <02_main_results_seed2099> --ratios <wrong_regime_ratios.csv> \
      --out <output dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

DOMAINS = ("subset", "scheduling")
BUDGETS_C = (4, 8, 16)


def read_budget_curve(path: Path, domain: str) -> list:
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            row = {"method": r["method"], "budget": int(r["budget"])}
            for key in ("weighted_pair_coverage", "residual_weighted_ambiguity", "se", "mean_minus_1se", "mean_plus_1se"):
                row[key] = float(r[key]) if r.get(key) not in (None, "") else None
            row.update({"domain": domain, "deployment_condition": "shifted_deployment", "distance_type": "action"})
            rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--ratios", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.src)
    from rulereveal import main_results_bundle as mrb  # noqa: E402

    bundle = Path(args.bundle)
    curve_rows = []
    for domain in DOMAINS:
        curve_rows += read_budget_curve(bundle / f"{domain}__shifted_deployment__action__graded" / "budget_curve.csv", domain)
    ambiguity_rows = mrb.build_figure1_ambiguity_rows(curve_rows)
    keep = ("domain", "method", "budget", "residual_weighted_ambiguity", "residual_se_lower", "residual_se_upper",
            "distance_type", "selection_deployment_regime", "evaluation_deployment_regime")
    ambiguity_rows = [{k: r[k] for k in keep} for r in ambiguity_rows]

    penalty_rows = []
    with open(args.ratios, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if (r["distance"] == "action" and float(r["evaluated_under_lambda"]) == 0.0
                    and r["suite_selected_under"] == "lambda=1.0" and int(r["B"]) in BUDGETS_C):
                if r["zero_denominator"] != "False":
                    raise SystemExit("zero denominator in a plotted ratio")
                penalty_rows.append({
                    "domain": r["domain"], "distance_type": "action", "budget": int(r["B"]),
                    "wrong_regime_numerator": float(r["A_S"]),
                    "wrong_regime_denominator": float(r["own_A_S"]),
                    "wrong_regime_penalty_ratio": float(r["ratio_vs_own"]),
                })
    penalty_rows.sort(key=lambda r: (r["domain"], r["budget"]))
    if [(r["domain"], r["budget"]) for r in penalty_rows] != [(d, b) for d in sorted(DOMAINS) for b in BUDGETS_C]:
        raise SystemExit("expected one ratio for each domain and each of B = 4, 8, 16")

    canon = json.loads((bundle / "cross_regime.json").read_text(encoding="utf-8"))
    mine = next(r for r in penalty_rows if r["domain"] == canon["domain"] and r["budget"] == canon["budget"])
    pairs = (
        (mine["wrong_regime_penalty_ratio"], canon["wrong_regime_penalty_ratio_shifted_target"]),
        (mine["wrong_regime_numerator"], canon["matched_suite_under_shifted_weights"]["residual_weighted_ambiguity"]),
        (mine["wrong_regime_denominator"], canon["shifted_suite_under_shifted_weights"]["residual_weighted_ambiguity"]),
    )
    worst = max(abs(a - b) / abs(b) for a, b in pairs)
    if worst > 1e-9:
        raise SystemExit("the canonical cross-regime values differ from the ratio file: %r" % (pairs,))

    # The shifted-weight suite of panel (c) is the RuleReveal suite of panels (a) and (b).
    by_key = {(r["domain"], r["method"], r["budget"]): r["residual_weighted_ambiguity"] for r in ambiguity_rows}
    for r in penalty_rows:
        a = by_key[(r["domain"], "rulereveal_direct", r["budget"])]
        if abs(a - r["wrong_regime_denominator"]) / a > 1e-6:
            raise SystemExit("panel (c) denominator differs from the panel (a)/(b) curve: %r" % (r,))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "note": (
            "Figure 1 source data. figure1_ambiguity_rows: residual deployment-weighted ambiguity under shifted "
            "deployment weights, action distance, graded weights, from budget_curve.csv of Output bundle 02 "
            "(the random rows are the mean of 100 draws; residual_se_lower/upper are that mean minus/plus one "
            "standard error). figure1_penalty_rows: shifted ambiguity of the matched-weight suite divided by "
            "shifted ambiguity of the shifted-weight suite."
        ),
        "canonical_check": {"domain": canon["domain"], "budget": canon["budget"], "largest_relative_difference": worst},
        "figure1_ambiguity_rows": ambiguity_rows,
        "figure1_penalty_rows": penalty_rows,
    }
    (out / "fig_efficiency_source_data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("rows: %d ambiguity, %d penalty; canonical check: largest relative difference %.2e"
          % (len(ambiguity_rows), len(penalty_rows), worst))
    print("wrote", out / "fig_efficiency_source_data.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
