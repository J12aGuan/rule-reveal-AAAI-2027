#!/usr/bin/env python3
"""Checks split 0 of the 100-split J2 run (results/j2_multi/split_cells.csv) against Jiaming's 168
fold-averaged J2 cells (his split_agent_average_errors.csv: 2 domains x 2 regimes x 7 selectors x 2 readouts
x 3 populations). Usage: j2_multisplit_validate.py ROOT JIAMING_RESULTS_DIR
Output: results/j2_multi/validation_r0.csv"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]); J = Path(sys.argv[2])
cells = pd.read_csv(ROOT / "results/j2_multi/split_cells.csv")
mine = cells[cells.split == 0].copy()
sel = {"rulereveal_direct": "rulereveal", "unweighted_disagreement": "unweighted_disagreement", "kcenter_menu_diversity": "kcenter",
       "facility_location_coreset": "facility_location", "max_average_regret": "max_average_regret",
       "score_profile_coreset": "score_profile_coreset", "random (mean of 100)": "random"}
mine["method"] = mine.selector.map(sel)
mine["target"] = mine.regime + "_deployment"
mine["readout"] = mine.readout.map({"action": "action_signature", "score": "score_nn_l1"})
mine = mine.melt(id_vars=["domain", "target", "method", "readout"], value_vars=["mae_all", "mae_rep", "mae_out"],
                 var_name="population", value_name="mine")
mine["population"] = mine.population.map({"mae_all": "all_original_test", "mae_rep": "represented_family_test", "mae_out": "original_outside_family_test"})

e = pd.read_csv(next(J.rglob("split_agent_average_errors.csv")))
e = e[e.budget == 8]
keys = ["domain", "target", "method", "readout"]
parts = [e.groupby(keys).absolute_error.mean().rename("all_original_test"),
         e[e.represented_family].groupby(keys).absolute_error.mean().rename("represented_family_test"),
         e[~e.represented_family].groupby(keys).absolute_error.mean().rename("original_outside_family_test")]
his = pd.concat(parts, axis=1).reset_index().melt(id_vars=keys, var_name="population", value_name="jiaming")
v = his.merge(mine, on=keys + ["population"], how="outer", indicator=True)
v["absdiff"] = (v.jiaming - v.mine).abs()
v = v[keys + ["population", "jiaming", "mine", "absdiff", "_merge"]]
v.to_csv(ROOT / "results/j2_multi/validation_r0.csv", index=False)
both = v[v._merge == "both"]
print(f"cells compared {len(both)}; joined only on one side {int((v._merge != 'both').sum())}; "
      f"max absdiff {both.absdiff.max():.3g}; cells within 1e-12 {int((both.absdiff <= 1e-12).sum())}")
