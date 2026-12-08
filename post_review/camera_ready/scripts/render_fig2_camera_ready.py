"""Write the Figure 2 source data of the camera-ready version, and draw it
once with the plotting code of the submitted pipeline.

The figure printed in the paper is drawn from the source data written here by
draw_figures.py (the same values, with lettering of at least 9 pt at the
printed size; ../../tools/check_figure_drawing.py compares that drawing with
the source data). The drawing written by this script,
fig_outoflibrary_pipeline_style.*, shows the same values in the style of the
submitted paper's figure.

Inputs
  1. figure2_source_data.json  -- the Figure 2 source data written by the
     submitted pipeline (bundle 02_main_results, data/).
  2. agents.csv                -- per-configuration results under strict
     INVALID coding (post_review/llm_invalid_rule/results/n3_invalid/).
  3. the submitted package source (benchmark_pipeline/src), whose own
     plotting code (rulereveal.main_results_bundle.render_figure2) is reused
     unchanged.

What changes relative to the submitted figure
  * the 19 language-model rows take their novelty, prediction, regret and
    error from the strict INVALID coding (case-study suite, matched
    deployment, action signature);
  * the language-model risk-coverage series in panel (b) is recomputed from
    those rows with rulereveal.novelty.risk_coverage_curve on the same
    threshold grid;
  * the language-model entries of the two summary blocks of the source data
    (population_summaries and the novelty/error association) are recomputed
    from the corrected rows, after checking that the same formulas reproduce
    the submitted entries from the submitted rows;
  * "Deployed algorithm" is relabelled "External algorithm".
Nothing else is touched: every other row and series is passed through.

Usage
  python render_fig2_camera_ready.py --src <benchmark_pipeline/src> \
      --source-data <figure2_source_data.json> --agents <agents.csv> \
      --out <output dir> [--original]
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import statistics
import sys
from pathlib import Path


def llm_summary(rows: list, template: dict) -> dict:
    """The population_summaries entry for the language-model rows, with the
    field definitions of the submitted pipeline (checked against it below)."""
    accepted = [r for r in rows if r["decision"] == "accept"]
    flagged = [r for r in rows if r["decision"] != "accept"]

    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else None

    nn = mean(r["prediction_error"] for r in rows)
    base = mean(r["signature_free_baseline_error"] for r in rows)
    out = dict(template)
    out.update({
        "count": len(rows),
        "median_novelty": statistics.median(r["novelty_score"] for r in rows),
        "flagged_count": len(flagged),
        "flagged_percentage": 100.0 * len(flagged) / len(rows),
        "nearest_signature_mae": nn,
        "signature_free_baseline_mae": base,
        "mae_improvement_over_baseline": base - nn,
        "accepted_count": len(accepted),
        "accepted_mae": mean(r["prediction_error"] for r in accepted),
        "flagged_mae": mean(r["prediction_error"] for r in flagged),
    })
    return out


def spearman(rows: list) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr([r["novelty_score"] for r in rows], [r["prediction_error"] for r in rows]).statistic)


def close(a, b, tol=1e-9) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--source-data", required=True)
    ap.add_argument("--agents", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--original", action="store_true",
                    help="render the unchanged source data (sanity check)")
    args = ap.parse_args()

    sys.path.insert(0, args.src)
    from rulereveal import main_results_bundle as mrb  # noqa: E402
    from rulereveal import novelty as nov  # noqa: E402
    from rulereveal import paper_style  # noqa: E402

    data = json.loads(Path(args.source_data).read_text(encoding="utf-8"))
    novelty_rows = copy.deepcopy(data["figure2_novelty_rows"])
    risk_rows = copy.deepcopy(data["figure2_risk_coverage_rows"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = "figure2_original_check" if args.original else "fig_outoflibrary_pipeline_style"

    report: dict = {"changed_agents": []}
    if not args.original:
        with open(args.agents, newline="", encoding="utf-8") as fh:
            strict = {
                r["agent_id"]: r for r in csv.DictReader(fh)
                if r["population"] == "final_19_july"
                and r["suite"] == "case_study_matched_action"
                and r["lane"] == "invalid"
            }
        llm_rows = [r for r in novelty_rows if r["origin"] == "llm"]
        if {r["agent_id"] for r in llm_rows} != set(strict):
            raise SystemExit("language-model rosters differ between the two inputs")
        # The summary formulas must reproduce the submitted entries from the submitted rows.
        old_summary = data["population_summaries"]["subset"]["LLM agents"]
        check = llm_summary(llm_rows, old_summary)
        bad = [k for k, v in check.items() if isinstance(v, float) and not close(v, old_summary[k])]
        old_assoc = data["novelty_prediction_error_association_by_population"]["llm_agents"]
        if bad or not close(spearman(llm_rows), old_assoc["value"]):
            raise SystemExit("summary formulas do not reproduce the submitted entries: %s" % bad)
        for row in llm_rows:
            s = strict[row["agent_id"]]
            new = {
                "novelty_score": int(s["novelty"]) / 8.0,
                "predicted_regret": float(s["pred"]),
                "actual_regret": float(s["true_regret"]),
                "prediction_error": float(s["abs_err"]),
                "signature_free_baseline_error": abs(float(s["true_regret"]) - row["signature_free_baseline_prediction"]),
                "decision": "accept" if s["accepted"] in ("True", "1", "true") else "abstain",
            }
            if abs(float(s["tau"]) - float(row["threshold"])) > 1e-12:
                raise SystemExit("cutoff differs for " + row["agent_id"])
            delta = {
                k: (row[k], v) for k, v in new.items()
                if (abs(row[k] - v) > 1e-9 if isinstance(v, float) else row[k] != v)
            }
            if delta:
                report["changed_agents"].append({"agent_id": row["agent_id"], **{k: list(v) for k, v in delta.items()}})
            row.update(new)

        thresholds = sorted({r["threshold"] for r in risk_rows if r["population"] == "llm"})
        curve = nov.risk_coverage_curve(
            {r["agent_id"]: r["novelty_score"] for r in llm_rows},
            {r["agent_id"]: r["prediction_error"] for r in llm_rows},
            thresholds,
        )
        new_llm = mrb.build_figure2_risk_coverage_rows(
            curve, "subset", "llm", distance_type="action", deployment_condition="matched_deployment",
        )
        risk_rows = [r for r in risk_rows if r["population"] != "llm"] + new_llm
        report["llm_risk_coverage"] = new_llm

        # Relabel only; the population key stays "deployed_algorithm".
        mrb._FIGURE2_ORIGIN_SHORT["deployed_algorithm"] = "External"
        paper_style.POPULATION_DISPLAY_LABELS["deployed_algorithm"] = "External algorithm"

    panels = mrb.render_figure2(novelty_rows, risk_rows, combined=True)
    fig = panels["figure2_combined"]
    (out / f"{stem}.pdf").write_bytes(fig.pdf_bytes())
    (out / f"{stem}.png").write_bytes(fig.png_bytes())
    (out / f"{stem}.svg").write_text(str(fig), encoding="utf-8")
    if not args.original:
        data_out = dict(data)
        data_out["figure2_novelty_rows"] = novelty_rows
        data_out["figure2_risk_coverage_rows"] = risk_rows
        summaries = copy.deepcopy(data["population_summaries"])
        summaries["subset"]["LLM agents"] = llm_summary(llm_rows, summaries["subset"]["LLM agents"])
        data_out["population_summaries"] = summaries
        assoc = copy.deepcopy(data["novelty_prediction_error_association_by_population"])
        assoc["llm_agents"]["value"] = spearman(llm_rows)
        data_out["novelty_prediction_error_association_by_population"] = assoc
        report["llm_population_summary"] = summaries["subset"]["LLM agents"]
        report["llm_novelty_error_spearman"] = assoc["llm_agents"]["value"]
        data_out["note"] = (
            "Camera-ready Figure 2 source data: the language-model rows, the "
            "language-model risk-coverage series, and the language-model entries "
            "of population_summaries and of the novelty/error association use "
            "strict INVALID coding; everything else is unchanged from the "
            "submitted source data."
        )
        (out / "fig_outoflibrary_source_data.json").write_text(json.dumps(data_out, indent=1), encoding="utf-8")
        (out / "fig_outoflibrary_changes.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report, indent=1))
    print("wrote", out / f"{stem}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
