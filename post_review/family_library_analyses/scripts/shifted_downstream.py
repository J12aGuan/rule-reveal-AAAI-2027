#!/usr/bin/env python3
"""Downstream prediction under the SHIFTED deployment regime, across selectors.

Question: when deployment shifts, does the suite selected with shifted weights predict
shifted deployment regret better than suites that ignore deployment (unweighted,
geometric, score-based, random) and better than the matched-weighted suite?

Same nearest-signature predictor as the paper; references' mean SHIFTED deployment regret
is the prediction; targets are the held-outs' mean shifted deployment regret.
All suites are the official ones recorded in the 02/03 bundles for the shifted coordinate."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import rebuttal_analyses as R

ROOT = Path(sys.argv[1]); B = R.B
rows_all = []
for dom in ("subset", "scheduling"):
    D = R.load(dom)
    Ps = R.pair_struct(D["A"], D["As"], D["Rs"], "action")      # shifted-regime pair structure
    coord_s = f"{dom}__shifted_deployment__action__graded"
    coord_m = f"{dom}__matched_deployment__action__graded"
    sel_s = pd.read_csv(R.MAIN / coord_s / "selected_menus.csv")
    sel_m = pd.read_csv(R.MAIN / coord_m / "selected_menus.csv")
    suites = {}
    suites["rulereveal (shifted weights)"] = list(sel_s[(sel_s.method == "rulereveal_direct") & (sel_s.step <= B)].sort_values("step").menu_id)
    suites["rulereveal (matched weights, wrong regime)"] = list(sel_m[(sel_m.method == "rulereveal_direct") & (sel_m.step <= B)].sort_values("step").menu_id)
    suites["unweighted disagreement"] = list(sel_s[(sel_s.method == "unweighted_disagreement") & (sel_s.step <= B)].sort_values("step").menu_id)
    rb = json.load(open(R.ROB / "remaining_baselines.json"))
    for b in rb["by_domain_regime"][f"{dom}/shifted_deployment/action"]["baselines"]:
        suites[b["method"]] = list(b["selected_menu_ids"])[:B]
    rr = pd.read_csv(R.MAIN / coord_s / "random_repetitions.csv"); rr = rr[rr.budget == B]
    rand = [s.split("|")[:B] for s in rr.selected_menu_ids]
    # sanity: greedy on shifted weights reproduces the official shifted suite
    assert R.greedy(Ps, B) == suites["rulereveal (shifted weights)"], "shifted greedy mismatch"
    def one(name, S):
        t = R.predict(D, S, D["test"], regime="s")
        rep = t[t.agent.isin(D["test_rep"])]; out = t[t.agent.isin(D["test_out"])]
        return dict(domain=dom, selector=name, A_shifted=R.residual(Ps, S), radius=R.radius(Ps, S),
                    mae_rep=R.mae(rep), mae_all=R.mae(t), mae_out=R.mae(out))
    rows = [one(k, v) for k, v in suites.items()]
    rnd = pd.DataFrame([one("random", S) for S in rand])
    rows.append(dict(domain=dom, selector="random (mean of 100)", **{c: float(rnd[c].mean()) for c in ["A_shifted","radius","mae_rep","mae_all","mae_out"]}))
    rows.append(dict(domain=dom, selector="random (std of 100)", **{c: float(rnd[c].std()) for c in ["A_shifted","radius","mae_rep","mae_all","mae_out"]}))
    df = pd.DataFrame(rows)
    print(f"\n=== {dom}: downstream prediction of SHIFTED deployment regret, B=8, same predictor ===")
    print(df.drop(columns="domain").to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    rr_mae = df[df.selector == "rulereveal (shifted weights)"].mae_rep.iloc[0]
    print(f"  random suites with worse represented-family MAE than RuleReveal(shifted): {100*float((rnd.mae_rep > rr_mae).mean()):.0f}% of 100")
    rows_all += rows
pd.DataFrame(rows_all).to_csv(ROOT / "results" / "H_downstream_shifted.csv", index=False)
