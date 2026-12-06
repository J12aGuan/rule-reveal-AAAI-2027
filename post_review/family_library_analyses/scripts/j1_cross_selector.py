#!/usr/bin/env python3
"""J1: does the selector improve downstream prediction? Two domains x two regimes x B in {4,8,16}
x seven selectors (RuleReveal action/graded, unweighted disagreement, random x100 PCG64 draws,
maximum average regret, k-center, facility location, score-profile coreset) x two readouts, on the
full reference library with the original calibration split and all original test agents.
Per-agent errors, group MAEs (represented, outside), paired differences vs unweighted and vs the
score-profile selector, the random-draw distribution (per-agent errors averaged over draws for the
paired contrast; draw-level kept), the library-mean null, A(S), radius, normalized coverable residual,
regret-based behavioral distance to the signature-selected reference set (action version unavailable).
Outputs: results/j1/cross_selector_summary.csv, predictions_long.csv, paired_differences.csv, suites.csv,
random_draws.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk, jk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/j1"; OUT.mkdir(parents=True, exist_ok=True)
BUDGETS = (4, 8, 16); N_RANDOM = 100
summary, longrows, suites, draws = [], [], [], []

for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    geo = {"kcenter_menu_diversity": jk.kcenter(D, 16), "facility_location_coreset": jk.facility_location(D, 16),
           "max_average_regret": jk.max_average_regret(D, 16), "score_profile_coreset": jk.score_profile_coreset(D, 16)}
    for B in BUDGETS:
        for k in ("kcenter_menu_diversity", "facility_location_coreset", "max_average_regret"):   # nested greedy sequences
            if B == 8: assert geo[k][:8] == nk.official_suite(D, "matched", k), k
    rand = {B: [sorted(nk.rng_for("J1", dom, "candidate", r).choice(len(D.menus), B, replace=False).tolist()) for r in range(N_RANDOM)] for B in BUDGETS}
    for regime in ("matched", "shifted"):
        P = nk.pair_struct(D, regime, D.refs)
        _, Rdep, evR = D.dep(regime)
        null_mu = float(Rdep.loc[D.refs].mean(1).mean())
        for B in BUDGETS:
            sel = {}
            S_rr, n1, p1 = nk.greedy_padded(P, B)
            S_uw, n2, p2 = nk.greedy_padded(P, B, weights="unweighted")
            if B in (8, 16):
                assert S_rr == nk.official_suite(D, regime, "rulereveal_direct")[:B] or B == 16
            sel["rulereveal_direct"] = (S_rr, n1, p1); sel["unweighted_disagreement"] = (S_uw, n2, p2)
            for k, v in geo.items(): sel[k] = (v[:B], B, 0)
            for name, (S, nsel, npad) in sel.items():
                suites.append(dict(domain=dom, regime=regime, B=B, selector=name, selected_count=nsel, padding_count=npad, suite="|".join(S)))
            per_agent_random = {ro: {a: [] for a in D.test} for ro in ("action", "score")}
            def evaluate(name, S, replicate=None):
                dg = nk.diagnostics(P, S)
                out = {}
                for ro in ("action", "score"):
                    t = nk.predict(D, S, D.test, D.refs, regime, ro)
                    rep = t[t.agent.isin(D.test_rep)]; outf = t[t.agent.isin(D.test_out)]
                    row = dict(domain=dom, regime=regime, B=B, selector=name, replicate=replicate, readout=ro,
                               mae_rep=nk.mae(rep), mae_all=nk.mae(t), mae_out=nk.mae(outf), n_rep=len(rep), n_out=len(outf),
                               median_nov_rep=float(rep.nov.median()), median_kappa_reg_rep=float(rep.kappa_reg.median()),
                               mae_null_rep=float(np.abs(rep.tgt - null_mu).mean()), mae_null_all=float(np.abs(t.tgt - null_mu).mean()),
                               A_S=dg["A_S"], A_empty=dg["A_empty"], A_fullbank=dg["A_fullbank"], radius=dg["radius"],
                               coverable_residual_fraction=dg["coverable_residual_fraction"], selected_count=len(S))
                    out[ro] = (row, t)
                return out
            for name, (S, _, _) in sel.items():
                for ro, (row, t) in evaluate(name, S).items():
                    summary.append(row)
                    for r in t.itertuples():
                        longrows.append(dict(domain=dom, regime=regime, B=B, selector=name, readout=ro, agent=r.agent, represented=D.rep_flag[r.agent],
                                             broad_family=D.broad[r.agent], nov=r.nov, pred=r.pred, tgt=r.tgt, err=r.err, kappa_reg=r.kappa_reg, near=r.near))
            for r_i, idx in enumerate(rand[B]):
                S = [D.menus[i] for i in idx]
                for ro, (row, t) in evaluate("random", S, r_i).items():
                    draws.append(row)
                    for x in t.itertuples(): per_agent_random[ro][x.agent].append(x.err)
            for ro in ("action", "score"):
                rd = pd.DataFrame([d for d in draws if d["domain"] == dom and d["regime"] == regime and d["B"] == B and d["readout"] == ro])
                summary.append(dict(domain=dom, regime=regime, B=B, selector="random (mean of 100)", replicate=None, readout=ro,
                                    mae_rep=float(rd.mae_rep.mean()), mae_all=float(rd.mae_all.mean()), mae_out=float(rd.mae_out.mean()), n_rep=int(rd.n_rep.iloc[0]), n_out=int(rd.n_out.iloc[0]),
                                    median_nov_rep=float(rd.median_nov_rep.median()), median_kappa_reg_rep=float(rd.median_kappa_reg_rep.median()),
                                    mae_null_rep=float(rd.mae_null_rep.iloc[0]), mae_null_all=float(rd.mae_null_all.iloc[0]),
                                    A_S=float(rd.A_S.mean()), A_empty=float(rd.A_empty.iloc[0]), A_fullbank=float(rd.A_fullbank.iloc[0]), radius=float(rd.radius.mean()),
                                    coverable_residual_fraction=float(rd.coverable_residual_fraction.mean()), selected_count=B,
                                    mae_rep_p5=float(np.percentile(rd.mae_rep, 5)), mae_rep_median=float(rd.mae_rep.median()), mae_rep_p95=float(np.percentile(rd.mae_rep, 95))))
                for a in D.test:
                    longrows.append(dict(domain=dom, regime=regime, B=B, selector="random (mean of 100)", readout=ro, agent=a, represented=D.rep_flag[a],
                                         broad_family=D.broad[a], nov=np.nan, pred=np.nan, tgt=np.nan, err=float(np.mean(per_agent_random[ro][a])), kappa_reg=np.nan, near=""))
            print(f"{dom} {regime} B={B} done", flush=True)

summ = pd.DataFrame(summary); summ.to_csv(OUT / "cross_selector_summary.csv", index=False)
lg = pd.DataFrame(longrows); lg.to_csv(OUT / "predictions_long.csv", index=False)
pd.DataFrame(suites).to_csv(OUT / "suites.csv", index=False); pd.DataFrame(draws).to_csv(OUT / "random_draws.csv", index=False)
# paired differences vs unweighted and vs score-profile (per agent, same domain/regime/B/readout)
rows = []
key = ["domain", "regime", "B", "readout", "agent"]
for ref in ("unweighted_disagreement", "score_profile_coreset"):
    base = lg[lg.selector == ref].set_index(key).err
    for name, g in lg[lg.selector != ref].groupby("selector"):
        gg = g.set_index(key); d = gg.err - base.reindex(gg.index)
        for k, sub in d.groupby(level=["domain", "regime", "B", "readout"]):
            rep = gg.loc[sub.index].represented
            rows.append(dict(zip(["domain", "regime", "B", "readout"], k)) | dict(selector=name, versus=ref, n=len(sub),
                        mean_paired_diff_all=float(sub.mean()), median_paired_diff_all=float(sub.median()),
                        mean_paired_diff_rep=float(sub[rep.values].mean()), median_paired_diff_rep=float(sub[rep.values].median()),
                        wins_rep=int((sub[rep.values] < 0).sum()), losses_rep=int((sub[rep.values] > 0).sum())))
pd.DataFrame(rows).to_csv(OUT / "paired_differences.csv", index=False)
for (dom, regime, B, ro), g in summ.groupby(["domain", "regime", "B", "readout"]):
    if B != 8: continue
    print(f"\n=== {dom} / {regime} / B={B} / {ro} readout ===")
    for r in g.sort_values("mae_rep").itertuples():
        print(f"  {r.selector:26s} MAE_rep {r.mae_rep:.5f} MAE_out {r.mae_out:.4f} MAE_all {r.mae_all:.5f}  A(S) {r.A_S:.2e} radius {r.radius:.3f} resid_frac {r.coverable_residual_fraction:.2e}  null_rep {r.mae_null_rep:.4f}")
