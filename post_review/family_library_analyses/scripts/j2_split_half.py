#!/usr/bin/env python3
"""J2: separate deployment-weight estimation from evaluation. Within each domain the 1,000 latent
deployment templates are sorted, permuted once with the frozen task seed, and split into halves A
and B; each matched/shifted pair shares its template so both land in the same half.
Fold 1: A supplies reference pair distances, design weights, reference mean regrets and calibration
targets; B supplies test-agent mean regrets and evaluation pair distances. Fold 2 swaps A and B.
Seven selectors at B=8 (random x100), both regimes, both readouts. Per-agent errors are averaged
across folds before aggregation; the mean absolute difference between each reference agent's A and
B target means is reported as a target-sampling diagnostic.
Outputs: results/j2/deployment_folds.csv, split_evaluation.csv, split_predictions_long.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk, jk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/j2"; OUT.mkdir(parents=True, exist_ok=True)
B = 8; N_RANDOM = 100
folds, rows, longrows = [], [], []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom); halves = jk.template_halves(D, task="J2")
    for h, (tA, tB) in (("A", halves["templates"]),):
        folds.append(dict(domain=dom, half="A", n_templates=len(tA), templates="|".join(tA)))
        folds.append(dict(domain=dom, half="B", n_templates=len(tB), templates="|".join(tB)))
    geo = {"kcenter_menu_diversity": jk.kcenter(D, B), "facility_location_coreset": jk.facility_location(D, B),
           "max_average_regret": jk.max_average_regret(D, B), "score_profile_coreset": jk.score_profile_coreset(D, B)}
    rand = [sorted(nk.rng_for("J2", dom, "candidate", r).choice(len(D.menus), B, replace=False).tolist()) for r in range(N_RANDOM)]
    for regime in ("matched", "shifted"):
        Adep, Rdep, evR = D.dep(regime); mA, mB = halves[regime]
        # target-sampling diagnostic
        diffAB = (Rdep.loc[D.refs, mA].mean(1) - Rdep.loc[D.refs, mB].mean(1)).abs()
        rows.append(dict(domain=dom, regime=regime, fold="diagnostic", selector="reference target means A vs B", readout="",
                         mean_abs_diff_ref_targets=float(diffAB.mean()), max_abs_diff_ref_targets=float(diffAB.max())))
        per_agent = {}   # (selector, readout, agent) -> [err fold1, err fold2]
        for fold, (con, ev) in (("fold1", (mA, mB)), ("fold2", (mB, mA))):
            Pc = jk.pair_struct_matrices(D, D.refs, Adep[con], Rdep[con])        # construction half
            Pe = jk.pair_struct_matrices(D, D.refs, Adep[ev], Rdep[ev])          # evaluation half
            S_rr, _, _ = nk.greedy_padded(Pc, B); S_uw, _, _ = nk.greedy_padded(Pc, B, weights="unweighted")
            sel = {"rulereveal_direct": S_rr, "unweighted_disagreement": S_uw} | geo
            def run(name, S, rep=None):
                dg = nk.diagnostics(Pe, S)
                for ro in ("action", "score"):
                    c = jk.predict_matrices(D, S, D.cal, D.refs, Rdep[con], evR[con], ro)      # calibration targets from construction half
                    tau, _ = nk.calibrate_paper(c)
                    t = jk.predict_matrices(D, S, D.test, D.refs, Rdep[con], evR[ev], ro)     # test targets from evaluation half
                    rp = t[t.agent.isin(D.test_rep)]; sl = nk.selective(t, tau)
                    rows.append(dict(domain=dom, regime=regime, fold=fold, selector=name, replicate=rep, readout=ro,
                                     mae_rep=nk.mae(rp), mae_all=nk.mae(t), mae_out=nk.mae(t[t.agent.isin(D.test_out)]),
                                     tau=tau, accepted=sl["accepted"], accepted_mae=sl["accepted_mae"],
                                     A_S_eval=dg["A_S"], A_empty_eval=dg["A_empty"], radius_eval=dg["radius"], coverable_residual_fraction_eval=dg["coverable_residual_fraction"],
                                     suite="|".join(S)))
                    if rep is None:
                        for x in t.itertuples():
                            per_agent.setdefault((name, ro, x.agent), []).append(x.err)
                            longrows.append(dict(domain=dom, regime=regime, fold=fold, selector=name, readout=ro, agent=x.agent, represented=D.rep_flag[x.agent], nov=x.nov, pred=x.pred, tgt=x.tgt, err=x.err))
            for name, S in sel.items(): run(name, S)
            for r_i, idx in enumerate(rand): run("random", [D.menus[i] for i in idx], r_i)
            print(f"{dom} {regime} {fold} done", flush=True)
        for (name, ro, a), errs in per_agent.items():
            longrows.append(dict(domain=dom, regime=regime, fold="mean_of_folds", selector=name, readout=ro, agent=a, represented=D.rep_flag[a], nov=np.nan, pred=np.nan, tgt=np.nan, err=float(np.mean(errs))))
df = pd.DataFrame(rows); df.to_csv(OUT / "split_evaluation.csv", index=False)
lg = pd.DataFrame(longrows); lg.to_csv(OUT / "split_predictions_long.csv", index=False)
pd.DataFrame(folds).to_csv(OUT / "deployment_folds.csv", index=False)
# fold-averaged summary per selector (per-agent mean of the two folds' absolute errors, then grouped)
m = lg[lg.fold == "mean_of_folds"]
out = []
for (dom, regime, name, ro), g in m.groupby(["domain", "regime", "selector", "readout"]):
    out.append(dict(domain=dom, regime=regime, selector=name, readout=ro, mae_rep_foldavg=nk.mae(g[g.represented]), mae_all_foldavg=nk.mae(g), mae_out_foldavg=nk.mae(g[~g.represented])))
rd = df[df.selector == "random"]
for (dom, regime, ro), g in rd.groupby(["domain", "regime", "readout"]):
    out.append(dict(domain=dom, regime=regime, selector="random (mean of 100, both folds)", readout=ro, mae_rep_foldavg=float(g.mae_rep.mean()), mae_all_foldavg=float(g.mae_all.mean()), mae_out_foldavg=float(g.mae_out.mean())))
fa = pd.DataFrame(out); fa.to_csv(OUT / "split_evaluation_foldavg.csv", index=False)
for (dom, regime, ro), g in fa.groupby(["domain", "regime", "readout"]):
    print(f"\n=== {dom} / {regime} / {ro}: fold-averaged (construction on one half, evaluation on the other) ===")
    for r in g.sort_values("mae_rep_foldavg").itertuples(): print(f"  {r.selector:34s} MAE_rep {r.mae_rep_foldavg:.5f}  MAE_out {r.mae_out_foldavg:.4f}  MAE_all {r.mae_all_foldavg:.5f}")
print(df[df.fold == "diagnostic"].to_string(index=False))
