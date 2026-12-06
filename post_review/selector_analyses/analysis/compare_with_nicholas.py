"""Row-by-row comparison of Nicholas's packet with this package (both directions of
CROSS_VERIFICATION.md section A that are table joins).

Our side: results/nicholas_verification/{n1,n2,proximity,n4}_independent*.csv
(computed by our code from his frozen masks) and results/rebuttal_20261027/
(our production run). His side: the packet's N1, N2, N4 tables, his J1-J3
copies of our grid, and N5/core_member_sha256.csv. A cell is "identical"
when every compared numeric field agrees within 1e-12 and every suite and
tie set is equal.

Usage: python analysis/compare_with_nicholas.py <nicholas_packet>
Outputs: results/nicholas_verification/comparison_with_packet.json and
comparison_mismatches.csv (every row that differs, with both values).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PACKET = Path(sys.argv[1])
OURS = ROOT / "results" / "nicholas_verification"
RESULTS = ROOT / "results" / "rebuttal_20261027"
CORE = ROOT / "supplementary" / "reference_artifacts" / "Generated_Input" / "seed_2099_cfg_8f11d6007bac" / "01_core_matrices.zip"
TOL = 1e-12
SELECTOR = {"rulereveal_direct": "rulereveal", "unweighted_disagreement": "unweighted_disagreement",
            "score_profile_coreset": "score_profile_coreset", "kcenter_menu_diversity": "kcenter",
            "facility_location_coreset": "facility_location", "max_average_regret": "max_average_regret",
            "random (mean of 100)": "random"}
READOUT = {"action": "action_signature", "score": "score_nn_l1"}
POPULATION = {"rep": "represented_family_test", "all": "all_original_test", "out": "original_outside_family_test"}
read = lambda path: pd.read_csv(path, float_precision="round_trip")
report, mismatches = {}, []


def join(block, ours, his, keys, numeric, exact=(), suffixes=("_ours", "_his")):
    """Join on keys; count rows whose numeric fields agree within TOL and exact fields are equal."""
    merged = ours.merge(his, on=keys, how="outer", suffixes=suffixes, indicator=True)
    both = merged[merged._merge == "both"].copy()
    bad = pd.Series(False, index=both.index)
    worst = {}
    for ours_col, his_col in numeric:
        a, b = both[ours_col].astype(float), both[his_col].astype(float)
        diff = (a - b).abs().where(~(a.isna() & b.isna()), 0.0)
        bad |= diff.fillna(np.inf) > TOL
        worst[ours_col] = float(diff.max()) if len(diff) else 0.0
    for ours_col, his_col in exact:
        bad |= both[ours_col].astype(str) != both[his_col].astype(str)
    for _, row in both[bad].iterrows():
        mismatches.append({"block": block, "key": "|".join(str(row[k]) for k in keys),
                           **{f"{c}": row[c] for pair in (*numeric, *exact) for c in pair}})
    report[block] = {"rows_ours": len(ours), "rows_his": len(his), "joined": len(both),
                     "only_ours": int((merged._merge == "left_only").sum()), "only_his": int((merged._merge == "right_only").sum()),
                     "identical": int((~bad).sum()), "differ": int(bad.sum()), "max_abs_diff": worst}


# N1 leave-one-family-out
his = read(PACKET / "N1" / "family_exclusion.csv")
his = his[his.condition != "unavailable"]
fields = ["library_size", "calibration_n", "n_test_family", "mae_family", "mae_full_test_pool", "median_novelty_family",
          "accepted_family", "accepted_mae_family", "accepted_pool", "accepted_mae_pool", "A_S_audit122", "radius_audit122",
          "selected_count", "padding_count", "tau"]
ours = read(OURS / "n1_independent.csv").rename(columns={"A_S_within": "A_S_library", "radius_within": "radius_library"})
join("N1", ours, his, ["domain", "regime", "fold_type", "fold", "condition", "selector", "readout"],
     [(f + "_ours", f + "_his") for f in fields] + [("A_S_library_ours", "A_S_library_his"), ("radius_library_ours", "radius_library_his")],
     [("suite_ours", "suite_his"), ("calibration_status_ours", "calibration_status_his")])

# N2 library size
fields = ["mae_rep", "mae_all", "mae_out", "accepted", "accepted_mae", "A_S_within", "radius_within", "A_S_audit122",
          "radius_audit122", "selected_count", "padding_count", "tau"]
join("N2", read(OURS / "n2_independent.csv"), read(PACKET / "N2" / "library_size_long.csv"),
     ["domain", "regime", "L", "replicate", "selector", "readout"], [(f + "_ours", f + "_his") for f in fields],
     [("suite_ours", "suite_his")])

# N2 proximity and Proposition 6
ours = read(OURS / "proximity_independent.csv").rename(columns={"agent_id": "agent"})
join("proximity", ours, read(PACKET / "N2" / "nearest_deployment_distance.csv"), ["domain", "regime", "agent"],
     [("dmin_reg_ours", "dmin_reg_his"), ("kappa_tie_mean", "kappa_reg_chosen_set"),
      ("kappa_min_over_tied", "kappa_reg_min_over_tied"), ("error", "err")],
     [("nearest_signature_refs_ours", "nearest_signature_refs_his"), ("dmin_ref_ours", "dmin_ref_his")])

# N4 score aliasing
fields = ["all_pairs", "eligible_pairs", "deploy_gap_gt_0.05", "deploy_gap_gt_0.1", "candidate_action_disagreement_gt_0.10"]
join("N4", read(OURS / "n4_score_aliasing_independent.csv"), read(PACKET / "N4" / "score_aliasing.csv"),
     ["domain", "regime", "selector", "nearness", "c"], [(f + "_ours", f + "_his") for f in fields])

# His J1 copy: per-agent predictions of the deterministic selectors, suites, and summary cells (random included)
his = read(PACKET / "J1" / "predictions_long.csv")
his = his[his.selector.isin(SELECTOR) & (his.selector != "random (mean of 100)")].assign(
    method=lambda f: f.selector.map(SELECTOR), target=lambda f: f.regime + "_deployment", readout=lambda f: f.readout.map(READOUT),
    novelty=lambda f: f.nov / f.B).rename(columns={"B": "budget", "agent": "agent_id"})
ours = read(RESULTS / "predictions_long.csv")
ours = ours[ours.method.isin(set(SELECTOR.values()) - {"random"})].assign(novelty=lambda f: f.novelty_score)
join("J1_predictions", ours, his, ["domain", "target", "budget", "method", "readout", "agent_id"],
     [("predicted_regret", "pred"), ("actual_regret", "tgt"), ("prediction_error", "err"), ("novelty_ours", "novelty_his")],
     [("nearest_reference_tie_ids", "near")])
his = pd.read_csv(PACKET / "J1" / "suites.csv").assign(method=lambda f: f.selector.map(SELECTOR), target=lambda f: f.regime + "_deployment").rename(columns={"B": "budget"})
ours = pd.read_csv(RESULTS / "suites.csv")
ours = ours[ours.method.isin(his.method)].assign(suite=lambda f: f.selected_menu_ids.map(lambda s: "|".join(json.loads(s))))
join("J1_suites", ours, his, ["domain", "target", "budget", "method"], [], [("suite_ours", "suite_his")])
his = read(PACKET / "J1" / "cross_selector_summary.csv")
his = his.assign(method=his.selector.map(SELECTOR), target=his.regime + "_deployment", readout=his.readout.map(READOUT)).rename(columns={"B": "budget"})
his = his.melt(id_vars=["domain", "target", "budget", "method", "readout"], value_vars=["mae_rep", "mae_all", "mae_out"], var_name="population", value_name="mae")
his["population"] = his.population.str[4:].map(POPULATION)
summary = read(RESULTS / "cross_selector_summary.csv")
join("J1_summary", summary[summary.method.isin(SELECTOR.values())], his, ["domain", "target", "budget", "method", "readout", "population"],
     [("mae_ours", "mae_his")])

# His J2: fold assignment, and fold-averaged cells on that assignment
his_folds = pd.read_csv(PACKET / "J2" / "deployment_folds.csv", dtype=str)
his_half = {(r.domain, t): r.half for r in his_folds.itertuples() for t in r.templates.split("|")}
ours_folds = pd.read_csv(RESULTS / "deployment_folds.csv", dtype=str)
same_half = [his_half.get((d, t)) == h for d, t, h in zip(ours_folds.domain, ours_folds.template_id, ours_folds.half)]
report["J2_fold_assignment"] = {"templates": len(same_half), "same_half": int(sum(same_half)),
                                "identical_to_ours": bool(all(same_half)) and len(his_half) == len(ours_folds)}
split = read(RESULTS / "split_evaluation.csv")
split = split[(split.fold == "average_of_absolute_errors") & (split.decision_scope == "unconditional")]
his = read(PACKET / "J2" / "split_evaluation_foldavg.csv")
his = his.assign(method=his.selector.map(lambda s: "random" if s.startswith("random") else SELECTOR[s]),
                 target=his.regime + "_deployment", readout=his.readout.map(READOUT))
his = his.melt(id_vars=["domain", "target", "method", "readout"], value_vars=["mae_rep_foldavg", "mae_all_foldavg", "mae_out_foldavg"],
               var_name="population", value_name="mae")
his["population"] = his.population.str[4:7].map(POPULATION)
join("J2_foldavg", split, his, ["domain", "target", "method", "readout", "population"], [("mae_ours", "mae_his")])

# His J3 copy: bank restriction cells
his = read(PACKET / "J3" / "bank_controls.csv")
his = his[(his.selector != "random") & his.replicate.isna() & (his.selection_weights == his.evaluation_target)]
his = his.assign(method=his.selector.map(SELECTOR), target=his.evaluation_target + "_deployment",
                 bank_restriction=his.bank.map({"full_500": "full", "matched_origin_250": "matched_origin", "shifted_origin_250": "shifted_origin"}))
rows = []
for readout, suffix in (("action_signature", "action"), ("score_nn_l1", "score")):
    for population, column in (("represented_family_test", "mae_rep_"), ("all_original_test", "mae_all_")):
        rows.append(his.assign(readout=readout, population=population, mae=his[column + suffix],
                               A_his=his.A_S, radius_his=his.radius)[["domain", "target", "bank_restriction", "method", "readout", "population", "mae", "A_his", "radius_his"]])
bank = read(RESULTS / "bank_controls.csv")
bank = bank[(bank.method != "random") & bank.population.isin(["represented_family_test", "all_original_test"])]
join("J3_bank", bank, pd.concat(rows), ["domain", "target", "bank_restriction", "method", "readout", "population"],
     [("mae_ours", "mae_his"), ("A", "A_his"), ("diagnostic_radius", "radius_his")])

# N0 registry and N5 Core member hashes against our regenerated Core
members = pd.read_csv(PACKET / "N5" / "core_member_sha256.csv", dtype=str)
with zipfile.ZipFile(CORE) as archive:
    ours = {n: hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist() if not n.endswith("/")}
listed = {m: s for m, s in zip(members.member, members.sha256)}
corrected = members[members.member.str.startswith("agent_registry.csv (")]
# manifest.json embeds generation timestamps, so its hash differs on every build and is not compared.
core_rows = [{"member": m, "ours": s, "his": listed.get(m), "identical": s == listed.get(m)} for m, s in sorted(ours.items()) if m != "manifest.json"]
data_members = [r for r in core_rows if r["member"] != "agent_registry.csv"]
report["N5_core_members"] = {
    "members_compared": len(core_rows),
    "data_members_identical": sum(r["identical"] for r in data_members), "data_members": len(data_members),
    "differing_members": [r["member"] for r in core_rows if not r["identical"]],
    "his_corrected_registry_equals_ours": bool(len(corrected)) and corrected.sha256.iloc[0] == ours["agent_registry.csv"]}
registry = pd.read_csv(PACKET / "N0" / "family_registry.csv", dtype=str)
with zipfile.ZipFile(CORE) as archive:
    core_registry = pd.read_csv(io.BytesIO(archive.read("agent_registry.csv")), dtype=str)
labels = registry.merge(core_registry, on=["agent_id", "domain"])
report["N0_family_labels"] = {"agents": len(labels), "label_mismatches": int((labels.original_family != labels.family).sum())}

OURS.mkdir(parents=True, exist_ok=True)
(OURS / "comparison_with_packet.json").write_text(json.dumps({"packet": PACKET.name, "tolerance": TOL, **report,
    "core_member_rows": core_rows}, indent=1, default=str) + "\n", encoding="utf-8")
pd.DataFrame(mismatches).to_csv(OURS / "comparison_mismatches.csv", index=False, float_format="%.17g")
print(json.dumps({"packet": PACKET.name, **report}, indent=1, default=str))
