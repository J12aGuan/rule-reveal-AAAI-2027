"""Independent CSV-level verification and random-draw descriptive quantiles.

Checks observation records against the frozen plan/population membership. This
is an internal computational audit, never a substitute for coauthor sign-off.
Missing/incomplete grid cells are reported; no primary CSV is changed.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    parser.add_argument("--budgets", default="8,4,16")
    args = parser.parse_args()
    output = args.output_dir
    budgets = [int(x) for x in args.budgets.split(",")]
    plan = json.loads((ROOT / "analysis_plan.json").read_text(encoding="utf8"))["primary"]
    manifest = json.loads((ROOT / "input_manifest.json").read_text(encoding="utf8"))
    frames = {name: pd.read_csv(output / f"{name}.csv", float_precision="round_trip")
              for name in ("predictions_long", "suites", "cross_selector_summary", "paired_differences")}
    predictions, suites, summaries, paired = [frames[n] for n in ("predictions_long", "suites", "cross_selector_summary", "paired_differences")]
    checks = []

    def check(key, passed, details=""):
        checks.append({"check_id":key, "passed":bool(passed), "details":details})

    primary = predictions[predictions.method != "library_mean"].copy()
    primary["represented_family"] = primary.represented_family.astype(str).str.lower().isin(("true", "1"))
    keys = ["domain", "target", "budget", "method", "draw", "readout", "agent_id"]
    check("observations.unique_cell_agent", not primary.duplicated(keys).any())
    check("observations.finite_errors", np.isfinite(primary.absolute_error).all())
    check("observations.absolute_error_identity", np.allclose(primary.absolute_error, abs(primary.predicted_regret-primary.actual_regret), atol=1e-14, rtol=0))
    check("observations.requested_readouts", set(primary.readout) == set(plan["readouts"]))
    for domain in plan["domains"]:
        population = set(manifest["frozen_split"]["membership"][domain]["test"])
        for target in plan["targets"]:
            for budget in budgets:
                cell = primary[(primary.domain==domain) & (primary.target==target) & (primary.budget==budget)]
                label = f"{domain}/{target}/B{budget}"
                check(f"grid.{label}.methods", set(cell.method) == set(plan["selectors"]), str(sorted(set(cell.method))))
                for method in plan["selectors"]:
                    group = cell[cell.method==method]
                    expected_draws = set(range(plan["random_draws"])) if method=="random" else {0}
                    # Deterministic suite draw sentinels may be -1; only the
                    # number of distinct suites matters for deterministic methods.
                    draw_ok = set(group.draw)==expected_draws if method=="random" else group.suite_id.nunique()==1
                    check(f"grid.{label}.{method}.draws", draw_ok)
                    for (draw, readout), observed in group.groupby(["draw", "readout"]):
                        check(f"population.{label}.{method}/{draw}/{readout}", set(observed.agent_id)==population and len(observed)==len(population))
    for row in suites.to_dict("records"):
        selected = json.loads(row["selected_menu_ids"])
        check(f"suite.{row['suite_id']}.budget", len(selected)==int(row["budget"]) and len(selected)==len(set(selected)))
    random_suites = suites[suites.method=="random"]
    for (domain, budget, draw), group in random_suites.groupby(["domain", "budget", "draw"]):
        check(f"random.paired_targets.{domain}/B{budget}/{draw}", group.selected_menu_ids.nunique()==1 and set(group.target)==set(plan["targets"]))

    population_masks = {"all_original_test": lambda f:f,
                        "represented_family_test": lambda f:f[f.represented_family],
                        "original_outside_family_test": lambda f:f[~f.represented_family]}
    summary_keys = ["domain", "target", "budget", "method", "readout"]
    for row in summaries[summaries.method != "library_mean"].to_dict("records"):
        mask = pd.Series(True, index=primary.index)
        for key in summary_keys:
            mask &= primary[key] == row[key]
        group = population_masks[row["population"]](primary[mask])
        averaged = group.groupby("agent_id").absolute_error.mean()
        name = "/".join(str(row[k]) for k in summary_keys)+"/"+row["population"]
        check("summary."+name, len(averaged)==row["agent_count"] and abs(averaged.mean()-row["mae"])<=1e-12)

    # Independently reconstruct paired per-agent differences with random agents
    # averaged across draws before subtracting the frozen competitor errors.
    per_agent = primary.groupby([*summary_keys, "agent_id", "represented_family"], dropna=False).absolute_error.mean().reset_index()
    for row in paired.to_dict("records"):
        mask = pd.Series(True, index=per_agent.index)
        for key in ("domain", "target", "budget", "readout"):
            mask &= per_agent[key] == row[key]
        cell = per_agent[mask]
        method = population_masks[row["population"]](cell[cell.method==row["method"]]).set_index("agent_id").absolute_error
        competitor = population_masks[row["population"]](cell[cell.method==row["competitor"]]).set_index("agent_id").absolute_error
        difference = method-competitor
        check("paired."+"/".join(str(row[k]) for k in ("domain", "target", "budget", "readout", "method", "competitor", "population")),
              len(difference)==row["agent_count"] and difference.notna().all()
              and abs(difference.mean()-row["mean_paired_error_difference"])<=1e-12
              and abs(difference.median()-row["median_paired_error_difference"])<=1e-12)

    random_records = []
    random = primary[primary.method=="random"]
    for key, cell in random.groupby(["domain", "target", "budget", "readout"]):
        for population, subset in population_masks.items():
            draw_mae = subset(cell).groupby("draw").absolute_error.mean()
            random_records.append({**dict(zip(["domain", "target", "budget", "readout"],key)), "population":population,
                                   "draws":len(draw_mae), "median_draw_mae":draw_mae.median(),
                                   "p05_draw_mae":draw_mae.quantile(.05), "p95_draw_mae":draw_mae.quantile(.95),
                                   "mean_draw_mae":draw_mae.mean(), "interpretation":"descriptive random-suite distribution; not a confidence interval"})
    pd.DataFrame(random_records).to_csv(output / "random_draw_quantiles.csv", index=False, float_format="%.17g", lineterminator="\n")

    original_path = output / "original_predictions.csv"
    independent_path = ROOT / "results" / "j0" / "original_independent_check.json"
    if original_path.is_file() and independent_path.is_file():
        original = pd.read_csv(original_path, float_precision="round_trip")
        independently = json.loads(independent_path.read_text(encoding="utf8"))
        lookup = {(r["domain"],r["agent_id"],r["readout"]):r for r in independently["observations"]}
        checked = 0
        for row in original[original.readout.isin(plan["readouts"])].to_dict("records"):
            ref = lookup.get((row["domain"],row["agent_id"],row["readout"]))
            ties = row["nearest_reference_tie_ids"].split("|")
            check(f"independent_original.{row['domain']}/{row['agent_id']}/{row['readout']}", ref is not None and ties==list(ref["nearest_reference_tie_ids"])
                  and abs(row["predicted_regret"]-ref["predicted_regret"])<=1e-14
                  and abs(row["actual_regret"]-ref["actual_regret"])<=1e-14)
            checked += 1
        check("independent_original.complete", checked==len(lookup))
    else:
        check("independent_original.available", False, "Original observation file or independent reference missing")
    hashes = {name:hashlib.sha256((output/f"{name}.csv").read_bytes()).hexdigest() for name in frames}
    record = {"schema":"rulereveal-primary-observation-audit/1", "updated_utc":datetime.now(timezone.utc).isoformat(),
              "budgets":budgets, "input_sha256":hashes, "check_count":len(checks), "passed":sum(c["passed"] for c in checks),
              "failed":sum(not c["passed"] for c in checks), "coauthor_signoff":"pending", "checks":checks}
    (output/"independent_primary_audit.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in record.items() if k!="checks"},indent=2))
    if record["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
