#!/usr/bin/env python3
"""N1 aggregate rows: equal-family mean and agent-weighted mean of the removed-family MAE across the
evaluable broad folds (excluded, intact, size-matched mean), per domain, regime, selector, readout,
with counts. Also writes N0/test_roster.csv (fixed test roster with flags)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd, numpy as np
import nk

ROOT = Path(sys.argv[1])
fe = pd.read_csv(ROOT / "results/n1/family_exclusion.csv")
b = fe[(fe.fold_type == "broad") & (fe.condition != "unavailable")].copy()
b["cond"] = b.condition.where(~b.condition.str.startswith("sizematched"), "sizematched_mean")
rows = []
for (dom, regime, sel, ro, cond), g in b.groupby(["domain", "regime", "selector", "readout", "cond"]):
    if cond == "sizematched_mean":
        g = g.groupby("fold").agg(n_test_family=("n_test_family", "first"), mae_family=("mae_family", "mean")).reset_index()
    rows.append(dict(domain=dom, regime=regime, selector=sel, readout=ro, condition=cond, n_folds=len(g), n_agents=int(g.n_test_family.sum()),
                     equal_family_mean_mae=float(g.mae_family.mean()),
                     agent_weighted_mean_mae=float((g.mae_family * g.n_test_family).sum() / g.n_test_family.sum()),
                     folds="|".join(g.fold)))
agg = pd.DataFrame(rows); agg.to_csv(ROOT / "results/n1/family_exclusion_aggregate.csv", index=False)
print(agg[(agg.readout == "action")].sort_values(["domain", "regime", "selector", "condition"]).to_string(index=False))
ros = []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    for a in D.test:
        ros.append(dict(domain=dom, agent_id=a, original_family=D.family[a], broad_family=D.broad[a], represented_family_original=D.rep_flag[a]))
pd.DataFrame(ros).to_csv(ROOT / "results/n0/test_roster.csv", index=False)
print("test roster rows:", len(ros))
