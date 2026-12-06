#!/usr/bin/env python3
"""N2: library-size sensitivity and deployment proximity, per the work packet protocol.
Size: L in {32, 64, 96, 122}; twenty frozen stratified masks per reduced size (proportional to
broad-family counts, largest remainder, at least one per family; PCG64 keyed masks shared
across methods and regimes); reselect RuleReveal and unweighted at B=8; recalibrate on the
original calibration split; evaluate the fixed original test pool; report (a) within-retained-
library A and radius with renormalized priors and (b) A and radius on the fixed 122-agent audit
population with original priors. Proximity: for each represented-family test agent, regret
distance to its nearest reference in the full library (d_min) and to the reference set chosen
by the B=8 signature predictor (tie-averaged), both regimes; action-distance versions are
unavailable because held-out deployment actions are not in the submitted matrices.
Outputs: results/n2/library_size.csv, library_size_long.csv, library_size_masks.csv,
nearest_deployment_distance.csv, audit_population_metrics.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/n2"; OUT.mkdir(parents=True, exist_ok=True)
SIZES = (32, 64, 96, 122); N_MASKS = 20
rows, longrows, maskrows, auditrows = [], [], [], []

for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    masks = {}
    for L in SIZES:
        if L == len(D.refs): masks[(L, 0)] = list(D.refs); continue
        for r in range(N_MASKS):
            masks[(L, r)] = nk.stratified_mask(D, L, r, f"n2_size{L}")
    for (L, r), lib in masks.items():
        maskrows.append(dict(domain=dom, L=L, replicate=r, library="|".join(lib),
                             **{f"n_{f}": sum(D.broad[a] == f for a in lib) for f in ("linear_utility", "latent_threshold", "learned_mlp")}))
    for regime in ("matched", "shifted"):
        P_full = nk.pair_struct(D, regime, D.refs)
        for (L, r), lib in masks.items():
            P = nk.pair_struct(D, regime, lib)
            for method, wts in (("rulereveal_direct", None), ("unweighted_disagreement", "unweighted")):
                S, n_sel, n_pad = nk.greedy_padded(P, nk.B, weights=wts)
                dl = nk.diagnostics(P, S); da = nk.diagnostics(P_full, S)
                for readout in ("action", "score"):
                    t = nk.predict(D, S, D.test, lib, regime, readout); c = nk.predict(D, S, D.cal, lib, regime, readout)
                    tau, _ = nk.calibrate_paper(c)
                    rep = t[t.agent.isin(D.test_rep)]; out = t[t.agent.isin(D.test_out)]
                    sel = nk.selective(t, tau); sel_rep = nk.selective(rep, tau)
                    rows.append(dict(domain=dom, regime=regime, L=L, replicate=r, selector=method, readout=readout,
                        mae_rep=nk.mae(rep), mae_all=nk.mae(t), mae_out=nk.mae(out),
                        median_nov_rep=float(rep.nov.median()), exact_match_fraction_rep=float((rep.nov == 0).mean()),
                        tau=tau, accepted=sel["accepted"], coverage=sel["coverage"], accepted_mae=sel["accepted_mae"],
                        accepted_err_gt_005=sel["accepted_err_gt_005"], accepted_rep=sel_rep["accepted"], accepted_mae_rep=sel_rep["accepted_mae"],
                        A_S_within=dl["A_S"], A_empty_within=dl["A_empty"], radius_within=dl["radius"], coverable_residual_fraction_within=dl["coverable_residual_fraction"],
                        A_S_audit122=da["A_S"], A_empty_audit122=da["A_empty"], radius_audit122=da["radius"], coverable_residual_fraction_audit122=da["coverable_residual_fraction"],
                        selected_count=n_sel, padding_count=n_pad, suite="|".join(S)))
                    for x in t.itertuples():
                        longrows.append(dict(domain=dom, regime=regime, L=L, replicate=r, selector=method, readout=readout, agent=x.agent,
                            represented_original=D.rep_flag[x.agent], agent_broad_family=D.broad[x.agent], nov=x.nov, pred=x.pred, tgt=x.tgt, err=x.err,
                            kappa_reg=x.kappa_reg, dmin_reg=x.dmin_reg, tau=tau, accepted=(tau is not None and x.nov_norm <= tau)))
        print(f"{dom} {regime} size study done", flush=True)
        # proximity on the full library with the official RuleReveal suite
        S = nk.official_suite(D, regime, "rulereveal_direct")
        t = nk.predict(D, S, D.test_rep, D.refs, regime, "action")
        for x in t.itertuples():
            auditrows.append(dict(domain=dom, regime=regime, agent=x.agent, family=D.family[x.agent], broad_family=D.broad[x.agent],
                nov=x.nov, nearest_signature_refs=x.near, n_tied=x.n_tied, dmin_reg=x.dmin_reg, dmin_ref=x.dmin_ref,
                kappa_reg_chosen_set=x.kappa_reg, pred=x.pred, tgt=x.tgt, err=x.err, action_distance="unavailable (held-out deployment actions not shipped)"))

df = pd.DataFrame(rows); df.to_csv(OUT / "library_size_long.csv", index=False)
pd.DataFrame(longrows).to_csv(OUT / "library_size_predictions_long.csv", index=False)
pd.DataFrame(maskrows).to_csv(OUT / "library_size_masks.csv", index=False)
prox = pd.DataFrame(auditrows); prox.to_csv(OUT / "nearest_deployment_distance.csv", index=False)

# summaries: median and 10th/90th percentiles over masks
q = lambda s, p: float(np.percentile(s, p))
summ = []
for k, g in df.groupby(["domain", "regime", "L", "selector", "readout"]):
    d = dict(zip(["domain", "regime", "L", "selector", "readout"], k)); d["n_masks"] = len(g)
    for col in ("mae_rep", "mae_all", "mae_out", "accepted_mae", "coverage", "A_S_within", "radius_within", "A_S_audit122", "radius_audit122", "coverable_residual_fraction_audit122"):
        s = g[col].dropna()
        d[f"{col}_median"] = float(s.median()) if len(s) else float("nan")
        d[f"{col}_p10"] = q(s, 10) if len(s) else float("nan"); d[f"{col}_p90"] = q(s, 90) if len(s) else float("nan")
    d["tau_values"] = "|".join(str(x) for x in sorted(g.tau.dropna().unique()))
    summ.append(d)
pd.DataFrame(summ).to_csv(OUT / "library_size.csv", index=False)
ps = []
for k, g in prox.groupby(["domain", "regime"]):
    for col in ("dmin_reg", "kappa_reg_chosen_set"):
        ps.append(dict(domain=k[0], regime=k[1], quantity=col, n=len(g), median=float(g[col].median()), p10=q(g[col], 10), p90=q(g[col], 90),
                       max=float(g[col].max()), count_zero=int((g[col] == 0).sum())))
pd.DataFrame(ps).to_csv(OUT / "audit_population_metrics.csv", index=False)

for k, g in pd.DataFrame(summ).groupby(["domain", "regime", "readout"]):
    print(f"\n=== {k[0]} / {k[1]} / {k[2]} readout: median over masks (p10, p90) ===")
    for _, r in g.sort_values(["selector", "L"]).iterrows():
        print(f"  {r.selector[:10]} L={int(r.L):3d}: MAE_rep {r.mae_rep_median:.4f} ({r.mae_rep_p10:.4f}, {r.mae_rep_p90:.4f})  accepted MAE {r.accepted_mae_median:.4f} cov {r.coverage_median:.2f}  A_within {r.A_S_within_median:.2e} radius_within {r.radius_within_median:.3f}  A_audit {r.A_S_audit122_median:.2e} radius_audit {r.radius_audit122_median:.3f}  tau {r.tau_values}")
print(pd.DataFrame(ps).to_string(index=False))
