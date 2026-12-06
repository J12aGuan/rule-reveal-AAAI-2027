"""Descriptive per-agent contrasts for the J1 grid (internal class A).

Reads the observation-level outputs of run_work_packet.py and adds, for every
domain/target/budget/readout/population cell:

- RuleReveal versus each prespecified competitor (unweighted disagreement,
  score-profile coreset, and the draw-averaged random selector): per-agent
  win/tie/loss counts, mean and median paired difference;
- RuleReveal's MAE position in the 100-draw random-suite MAE distribution.

Counts over a fixed finite population are descriptive. No p-values or
confidence intervals are reported, and no future-agent accuracy is implied.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMPETITORS = ("unweighted_disagreement", "score_profile_coreset", "random")


def _populations(frame):
    represented = frame.represented_family.map(lambda value: str(value).lower() in ("true", "1"))
    yield "all_original_test", frame
    yield "represented_family_test", frame[represented]
    yield "original_outside_family_test", frame[~represented]


def contrasts(predictions):
    keys = ["domain", "target", "budget", "readout"]
    averaged = (predictions[predictions.method != "library_mean"]
                .groupby(keys + ["agent_id", "represented_family", "method"], dropna=False)
                .absolute_error.mean().reset_index())
    method = averaged[averaged.method == "rulereveal"].drop(columns="method")
    records = []
    for competitor in COMPETITORS:
        other = (averaged[averaged.method == competitor].drop(columns="method")
                 .rename(columns={"absolute_error": "competitor_error"}))
        merged = method.merge(other, on=keys + ["agent_id", "represented_family"], how="inner", validate="one_to_one")
        merged["difference"] = merged.absolute_error - merged.competitor_error
        for key, cell in merged.groupby(keys, sort=True):
            for population, group in _populations(cell):
                if group.empty:
                    continue
                records.append({**dict(zip(keys, key)), "population": population,
                    "method": "rulereveal", "competitor": competitor,
                    "competitor_definition": "per-agent error averaged over 100 draws" if competitor == "random" else "single deterministic suite",
                    "agent_count": len(group),
                    "rulereveal_lower_error": int((group.difference < 0).sum()),
                    "exact_tie": int((group.difference == 0).sum()),
                    "rulereveal_higher_error": int((group.difference > 0).sum()),
                    "mean_paired_difference": float(group.difference.mean()),
                    "median_paired_difference": float(group.difference.median()),
                    "rulereveal_mae": float(group.absolute_error.mean()),
                    "competitor_mae": float(group.competitor_error.mean()),
                    "difference_sign": "rulereveal_minus_competitor;negative_favors_rulereveal",
                    "evidence_class": "A"})
    return pd.DataFrame(records)


def random_position(summary, draws):
    keys = ["domain", "target", "budget", "readout", "population"]
    rulereveal = summary[summary.method == "rulereveal"].set_index(keys).mae
    records = []
    for key, cell in draws.groupby(keys, sort=True):
        if key not in rulereveal.index:
            continue
        value = float(rulereveal.loc[key])
        records.append({**dict(zip(keys, key)), "rulereveal_mae": value, "draws": len(cell),
            "draws_with_lower_mae": int((cell.mae < value).sum()),
            "draws_with_equal_mae": int((cell.mae == value).sum()),
            "draws_with_higher_mae": int((cell.mae > value).sum()),
            "random_median_mae": float(cell.mae.median()),
            "random_p05_mae": float(cell.mae.quantile(.05)),
            "random_p95_mae": float(cell.mae.quantile(.95)),
            "interpretation": "descriptive position among saved random suites; not a test",
            "evidence_class": "A"})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    args = parser.parse_args()
    output = args.output_dir
    predictions = pd.read_csv(output / "predictions_long.csv", float_precision="round_trip",
        usecols=["domain", "target", "budget", "readout", "agent_id", "represented_family", "method", "absolute_error"])
    contrasts(predictions).to_csv(output / "agent_contrasts.csv", index=False, float_format="%.17g", lineterminator="\n")
    summary = pd.read_csv(output / "cross_selector_summary.csv", float_precision="round_trip")
    draws = pd.read_csv(output / "random_draw_distribution.csv", float_precision="round_trip")
    random_position(summary, draws).to_csv(output / "random_draw_position.csv", index=False, float_format="%.17g", lineterminator="\n")
    print(f"wrote {output / 'agent_contrasts.csv'} and {output / 'random_draw_position.csv'}")


if __name__ == "__main__":
    main()
