#!/usr/bin/env python3
"""Port of the submitted oracle utility formulas (benchmark_pipeline/src/rulereveal/oracle.py,
docs/MENU_BANK_DESIGN.md section 5) so that candidate-bank regret can be computed for the
held-out agents, whose candidate regret the 01 bundle does not ship.

Verification: recompute the 122 x 500 reference candidate regret matrix from reference actions
and compare cell by cell with the shipped regret.csv. Only if every cell agrees (to the shipped
6-decimal rounding) is the port applied to evaluation_actions.csv.

Output: results/eval_candidate_regret_{domain}.csv (held-out agents x candidate menus)."""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(sys.argv[1])
CORE = ROOT / "data/01_core_matrices_seed2099/core_matrices"
BANK = ROOT / "data/seed_2099_cfg_8f11d6007bac/seed_2099_cfg_8f11d6007bac/candidate"
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)

def norm_regret(chosen, best, worst):
    raw = best - chosen
    denom = best - worst
    normalized = 0.0 if abs(denom) < 1e-9 else raw / denom
    normalized = min(1.0, max(0.0, normalized))
    return round(float(normalized), 6)

def subset_tables():
    menus = pd.read_csv(BANK / "subset/menus.csv").set_index("menu_id")
    items = pd.read_csv(BANK / "subset/items.csv")
    comps = pd.read_csv(BANK / "subset/complementarities.csv")
    summ = pd.read_csv(BANK / "subset/menu_summary.csv").set_index("menu_id")
    it = {m: g.set_index("item_id") for m, g in items.groupby("menu_id")}
    cp = {m: {(r.item_id_1, r.item_id_2): float(r.bonus) for r in g.itertuples()} for m, g in comps.groupby("menu_id")}
    def utility(menu_id, action):
        if action.endswith(":EMPTY"): return 0.0
        ids = action.split(":", 1)[1].split("|")
        g = it[menu_id]; row = menus.loc[menu_id]
        reward = float(g.loc[ids, "reward"].sum()); risk = float(g.loc[ids, "risk"].sum())
        bonus = sum(cp.get(menu_id, {}).get((a, b), 0.0) for a, b in itertools.combinations(sorted(ids), 2))
        cats = g.loc[ids, "category"].value_counts()
        overlap = int(sum(max(0, c - 1) for c in cats))
        return reward + bonus - float(row.risk_coefficient) * risk - float(row.category_overlap_penalty) * overlap
    return utility, summ

def scheduling_tables():
    menus = pd.read_csv(BANK / "scheduling/menus.csv").set_index("menu_id")
    jobs = pd.read_csv(BANK / "scheduling/jobs.csv")
    summ = pd.read_csv(BANK / "scheduling/menu_summary.csv").set_index("menu_id")
    jb = {m: g.set_index("job_id") for m, g in jobs.groupby("menu_id")}
    def utility(menu_id, action):
        if action.endswith(":EMPTY"): return 0.0
        ids = action.split(":", 1)[1].split("|")
        g = jb[menu_id]; row = menus.loc[menu_id]
        sst, ssp, ctc = float(row.setup_switch_time), float(row.setup_switch_penalty), float(row.completion_time_coefficient)
        reward = late = comp = 0.0; switches = 0; elapsed = 0.0; prev = None
        for j in ids:
            r = g.loc[j]
            if prev is not None and r.setup_family != prev:
                elapsed += sst; switches += 1
            elapsed += float(r.processing_time); prev = r.setup_family
            reward += float(r.reward)
            late += max(0.0, elapsed - float(r.deadline)) * float(r.lateness_penalty)
            comp += elapsed
        return reward - late - ssp * switches - ctc * comp
    return utility, summ

for dom, maker in (("subset", subset_tables), ("scheduling", scheduling_tables)):
    utility, summ = maker()
    A = pd.read_csv(CORE / dom / "candidate/actions.csv", index_col=0)
    R = pd.read_csv(CORE / dom / "candidate/regret.csv", index_col=0)
    best = summ.best_feasible_utility; worst = summ.worst_feasible_utility
    rec = pd.DataFrame(index=A.index, columns=A.columns, dtype=float)
    for m in A.columns:
        b, w = float(best[m]), float(worst[m])
        rec[m] = [norm_regret(utility(m, a), b, w) for a in A[m]]
    diff = (rec - R.loc[rec.index, rec.columns]).abs()
    print(f"{dom}: reference regret recomputed; max |diff| = {diff.to_numpy().max():.2e}; cells = {diff.size}; cells off by >1e-6: {int((diff > 1e-6).sum().sum())}")
    assert diff.to_numpy().max() <= 1e-6, "oracle port does not reproduce the shipped regret; stop"
    E = pd.read_csv(CORE / dom / "candidate/evaluation_actions.csv", index_col=0)
    ev = pd.DataFrame(index=E.index, columns=E.columns, dtype=float)
    for m in E.columns:
        b, w = float(best[m]), float(worst[m])
        ev[m] = [norm_regret(utility(m, a), b, w) for a in E[m]]
    ev.to_csv(OUT / f"eval_candidate_regret_{dom}.csv")
    print(f"{dom}: wrote held-out candidate regret {ev.shape}; invalid/EMPTY actions among held-outs: {int(E.apply(lambda c: c.str.endswith(':EMPTY')).sum().sum())} cells")
