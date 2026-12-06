#!/usr/bin/env python3
"""Reciprocal J2 check: run the independent split-half evaluator on Jiaming's fold assignment
(deployment_folds.csv of his package) and compare with his split_evaluation.csv cell by cell.
Deterministic selectors only (random draws use different seeds by construction)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk, jk

ROOT = Path(sys.argv[1]); JR = Path(sys.argv[2]) / "results" / "rebuttal_20261027"
OUT = ROOT / "results" / "n5_crosscheck"; OUT.mkdir(parents=True, exist_ok=True)
B = 8
jf = pd.read_csv(JR / "deployment_folds.csv")
js = pd.read_csv(JR / "split_evaluation.csv")
js = js[(js.decision_scope == "unconditional") & (js.fold.isin(["1", "2"])) & (js.method != "random")]
SEL = {"rulereveal": "rulereveal_direct", "unweighted_disagreement": "unweighted_disagreement", "max_average_regret": "max_average_regret",
       "kcenter": "kcenter_menu_diversity", "facility_location": "facility_location_coreset", "score_profile_coreset": "score_profile_coreset"}
RO = {"action_signature": "action", "score_nn_l1": "score"}
POP = {"represented_family_test": "rep", "all_original_test": "all", "original_outside_family_test": "out"}
rows = []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    f = jf[jf.domain == dom]
    halves = {"matched": (sorted(f[f.half == "A"].matched_menu_id), sorted(f[f.half == "B"].matched_menu_id)),
              "shifted": (sorted(f[f.half == "A"].shifted_menu_id), sorted(f[f.half == "B"].shifted_menu_id))}
    geo = {"kcenter_menu_diversity": jk.kcenter(D, B), "facility_location_coreset": jk.facility_location(D, B),
           "max_average_regret": jk.max_average_regret(D, B), "score_profile_coreset": jk.score_profile_coreset(D, B)}
    for regime in ("matched", "shifted"):
        Adep, Rdep, evR = D.dep(regime); mA, mB = halves[regime]
        mA = [m for m in mA if m in Rdep.columns]; mB = [m for m in mB if m in Rdep.columns]
        for fold, (con, ev) in (("A_con_B_ev", (mA, mB)), ("B_con_A_ev", (mB, mA))):
            Pc = jk.pair_struct_matrices(D, D.refs, Adep[con], Rdep[con])
            S_rr, _, _ = nk.greedy_padded(Pc, B); S_uw, _, _ = nk.greedy_padded(Pc, B, weights="unweighted")
            sel = {"rulereveal_direct": S_rr, "unweighted_disagreement": S_uw} | geo
            for name, S in sel.items():
                for ro in ("action", "score"):
                    t = jk.predict_matrices(D, S, D.test, D.refs, Rdep[con], evR[ev], ro)
                    rows.append(dict(domain=dom, regime=regime, fold=fold, selector=name, readout=ro,
                                     rep=nk.mae(t[t.agent.isin(D.test_rep)]), all=nk.mae(t), out=nk.mae(t[t.agent.isin(D.test_out)]), suite="|".join(S)))
        print(dom, regime, "done", flush=True)
mine = pd.DataFrame(rows); mine.to_csv(OUT / "j2_on_jiaming_folds_mine.csv", index=False)
# compare: his fold '1' and '2' against both orientations; keep the orientation that matches
cmp = []
for r in js.itertuples():
    if r.method not in SEL or r.readout not in RO:
        continue
    tg = {"matched_deployment": "matched", "shifted_deployment": "shifted"}[r.target]
    q = mine[(mine.domain == r.domain) & (mine.regime == tg) & (mine.selector == SEL[r.method]) & (mine.readout == RO[r.readout])]
    vals = {fo: float(q[q.fold == fo][POP[r.population]].iloc[0]) for fo in ("A_con_B_ev", "B_con_A_ev")}
    best = min(vals, key=lambda k: abs(vals[k] - r.mae))
    d = abs(vals[best] - r.mae)
    cmp.append(dict(block="J2_on_his_folds", cell=f"{r.domain}|{tg}|fold{r.fold}|{SEL[r.method]}|{RO[r.readout]}|{r.population}", jiaming=r.mae, nicholas=vals[best],
                    orientation=best, abs_diff=d, status="exact" if d < 1e-9 else "within_1e-4" if d < 1e-4 else "within_5e-4" if d < 5e-4 else "DIFFERS"))
c = pd.DataFrame(cmp); c.to_csv(OUT / "j2_on_jiaming_folds_compare.csv", index=False)
print(c.groupby(["status", "orientation"]).size())
print(c[c.status == "DIFFERS"].to_string(index=False)[:4000])
# orientation consistency: fold '1' should map to one orientation throughout
print(c.groupby([c.cell.str.extract(r"\|(fold\d)\|")[0], "orientation"]).size())
