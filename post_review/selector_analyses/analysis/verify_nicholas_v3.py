"""Checks of the additions in Nicholas's packet v3 (28 Oct) that are not in
verify_fresh_llm*.py: his J2 run on our folds, his agent-level bootstrap
intervals, and the LLM raw-cache versus parsed_actions_LONG.csv difference.

Usage: python analysis/verify_nicholas_v3.py <nicholas_packet>
Outputs in results/nicholas_verification/.
"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "supplementary" / "benchmark_pipeline" / "src"))
from evaluator import CutoffRule, evaluate_suite  # noqa: E402
from input_export import load_inputs  # noqa: E402
from llm_population import load_llm  # noqa: E402

PACKET = Path(sys.argv[1])
RESULTS = ROOT / "results" / "rebuttal_20261027"
OUT = ROOT / "results" / "nicholas_verification"
SELECTOR = {"rulereveal_direct": "rulereveal", "unweighted_disagreement": "unweighted_disagreement",
            "score_profile_coreset": "score_profile_coreset", "kcenter_menu_diversity": "kcenter",
            "facility_location_coreset": "facility_location", "max_average_regret": "max_average_regret"}
report = {}

# 1. His J2 run on our fold assignment versus our split_evaluation.csv.
mine = pd.read_csv(PACKET / "N5" / "j2_on_jiaming_folds_mine.csv", float_precision="round_trip")
ours = pd.read_csv(RESULTS / "split_evaluation.csv", float_precision="round_trip")
ours = ours[ours.decision_scope == "unconditional"]
fold = {"A_con_B_ev": "1", "B_con_A_ev": "2"}
diffs = []
for row in mine.itertuples():
    for population, column in (("represented_family_test", "rep"), ("all_original_test", "all"), ("original_outside_family_test", "out")):
        cell = ours[(ours.domain == row.domain) & (ours.target == row.regime + "_deployment") & (ours.fold.astype(str) == fold[row.fold])
                    & (ours.method == SELECTOR[row.selector]) & (ours.readout == ("action_signature" if row.readout == "action" else "score_nn_l1"))
                    & (ours.population == population)]
        diffs.append(abs(cell.mae.iloc[0] - getattr(row, column)))
report["j2_on_our_folds"] = {"cells": len(diffs), "max_abs_diff": float(max(diffs))}

# 2. Agent-level bootstrap intervals rebuilt from our per-agent errors with his declared seed recipe.
predictions = pd.read_csv(RESULTS / "predictions_long.csv", float_precision="round_trip",
                          usecols=["domain", "target", "budget", "method", "readout", "agent_id", "represented_family", "absolute_error"])
predictions = predictions[(predictions.represented_family.astype(str).str.lower() == "true") & predictions.method.isin(SELECTOR.values())]
inverse = {v: k for k, v in SELECTOR.items()}
predictions["selector"] = predictions.method.map(inverse)
rows = []
for (domain, target, budget, readout), group in predictions.groupby(["domain", "target", "budget", "readout"]):
    regime, short = target.replace("_deployment", ""), {"action_signature": "action", "score_nn_l1": "score"}[readout]
    pivot = group.pivot_table(index="agent_id", columns="selector", values="absolute_error").dropna()
    key = f"20261027|j1_bootstrap|{domain}|{regime}_B{budget}_{short}|0".encode()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(key).digest()[:8], "big")))
    index = rng.integers(0, len(pivot), size=(20000, len(pivot)))
    base = pivot["rulereveal_direct"].to_numpy()
    for selector in pivot.columns:
        errors = pivot[selector].to_numpy()
        means, diff = errors[index].mean(1), (errors - base)[index].mean(1)
        rows.append({"domain": domain, "regime": regime, "B": budget, "readout": short, "selector": selector, "mae": errors.mean(),
                     "mae_ci_lo": np.percentile(means, 2.5), "mae_ci_hi": np.percentile(means, 97.5),
                     "diff_ci_lo": np.percentile(diff, 2.5), "diff_ci_hi": np.percentile(diff, 97.5)})
boot = pd.DataFrame(rows)
boot.to_csv(OUT / "bootstrap_ci_independent.csv", index=False, float_format="%.17g")
his = pd.read_csv(PACKET / "J1" / "bootstrap_ci.csv", float_precision="round_trip")
merged = boot.merge(his, on=["domain", "regime", "B", "readout", "selector"], suffixes=("_ours", "_his"))
report["bootstrap_ci"] = {"rows": len(merged), "max_abs_diff": float(max((merged[c + "_ours"] - merged[c + "_his"]).abs().max()
                                                                       for c in ("mae", "mae_ci_lo", "mae_ci_hi", "diff_ci_lo", "diff_ci_hi")))}

# 3. LLM matrices (raw cache replay, as used by the paper) versus parsed_actions_LONG.csv repetition 0.
store = ROOT / "supplementary" / "reference_artifacts"
derived = zipfile.ZipFile(store / "Generated_Input/seed_2099_cfg_8f11d6007bac/04_llm_derived.zip")
collection = zipfile.ZipFile(store / "Collected_Input/seed_2099_cfg_8f11d6007bac/04_llm_collection.zip")
parsed = pd.read_csv(io.BytesIO(collection.read("parsed_actions_LONG.csv")), dtype=str, keep_default_na=False)
frames = []
for short, bank in (("candidate", "candidate"), ("matched", "matched_deployment"), ("shifted", "shifted_deployment")):
    matrix = pd.read_csv(io.BytesIO(derived.read(f"matrices/llm/subset/{bank}/actions.csv")), dtype=str).set_index("agent_id")
    long = matrix.stack().rename("matrix_action").reset_index().rename(columns={"level_1": "menu_id"})
    long["bank"] = short
    frames.append(long)
cells = pd.concat(frames).merge(parsed[parsed.repetition == "0"], on=["agent_id", "bank", "menu_id"], how="left")
different = cells[cells.parsed_action != cells.matrix_action]
screening = set(parsed[parsed.repetition == "1"].menu_id)
different.to_csv(OUT / "llm_cache_vs_parsed_differences.csv", index=False)
core = load_inputs(ROOT / "supplementary", ROOT / "cache" / "export")["subset"]
ids, candidate, regrets, targets, *_ = load_llm(ROOT / "supplementary", core)
suites = pd.read_csv(RESULTS / "suites.csv")
case = json.loads(suites[(suites.domain == "subset") & (suites.target == "matched_deployment") & (suites.budget == 8)
                         & (suites.method == "rulereveal")].iloc[0].selected_menu_ids)


def evaluate(actions):
    result = evaluate_suite(library_ids=core.reference_ids, selected_menu_ids=case, candidate_actions=actions, candidate_regrets=regrets,
                            construction_targets=core.targets["matched_deployment"], test_targets=targets["matched_deployment"],
                            evaluation_ids=ids, cutoff_rule=CutoffRule("frozen", .375), readouts=("action_signature",))
    return result.set_index("agent_id")


base = evaluate(candidate)
replaced = candidate.copy()
for cell in different.itertuples():
    replaced.at[cell.agent_id, cell.menu_id] = cell.parsed_action
swapped = evaluate(replaced)
on_case = different[different.menu_id.isin(case)]
changed = [a for a in on_case.agent_id if base.at[a, "novelty_score"] != swapped.at[a, "novelty_score"]
           or base.at[a, "predicted_regret"] != swapped.at[a, "predicted_regret"]]
report["llm_cache_vs_parsed"] = {
    "final_config_cells": len(cells), "differing_cells": len(different),
    "all_on_screening_menus": bool(different.menu_id.isin(screening).all()),
    "case_study_cells": len(on_case), "case_study_menus": sorted(on_case.menu_id.unique()),
    "case_study_cells_that_change_prediction": changed,
    "rejected_mae_cache": float(base[base.novelty_score > .375].prediction_error.mean()),
    "rejected_mae_parsed": float(swapped[swapped.novelty_score > .375].prediction_error.mean()),
    "accepted_unchanged": sorted(base[base.novelty_score <= .375].index) == sorted(swapped[swapped.novelty_score <= .375].index)}
(OUT / "nicholas_v3_checks.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
