#!/usr/bin/env python3
"""N2 proximity, sample-separated version (work packet N2 asks for "Jiaming's evaluation half within each J2
fold for a sample-separated check"). For each domain, regime and fold of the canonical J2 split (key J2,
replicate 0), the RuleReveal B=8 suite is selected on the construction half exactly as in J2. Each
represented-family held-out agent's signature on that suite picks its tied reference set, and every distance
is measured on the evaluation half only: d_min (per-menu regret distance to the nearest library reference) and
kappa (to the tied reference set, as the mean over ties and as the minimum over ties). Prediction and target
follow J2 (reference means from the construction half, the agent's mean regret on the evaluation half), so the
fold-averaged errors reproduce J2's RuleReveal action cells, which this script checks.
Also writes the proximity summary the packet asks for (median, 10th and 90th percentiles, maximum, counts at
zero) for the submitted-bank table and for each fold.
Outputs: results/n2/nearest_deployment_distance_j2folds.csv, results/n2/proximity_summary.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk, jk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/n2"
B = 8
rows = []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    refs = list(D.refs); L = len(refs)
    rep_test = [a for a in D.test if D.rep_flag[a]]
    h = jk.template_halves(D, task="J2", replicate=0)
    for regime in ("matched", "shifted"):
        Adep, Rdep, evR = D.dep(regime)
        dep_menus = list(Rdep.columns); dj = {m: j for j, m in enumerate(dep_menus)}
        Mref = Adep.loc[refs, dep_menus]
        dcodes = np.zeros(Mref.shape, np.int32)
        for j, m in enumerate(dep_menus):
            dcodes[:, j] = pd.factorize(Mref[m])[0]
        Rref = Rdep.loc[refs, dep_menus].to_numpy(np.float64)
        P0 = jk.pair_struct_matrices(D, refs, Adep, Rdep); iu = P0["iu"]
        mA, mB = h[regime]
        for fold, (con, ev) in (("A_con_B_ev", (mA, mB)), ("B_con_A_ev", (mB, mA))):
            ci = np.array([dj[m] for m in con]); ei = np.array([dj[m] for m in ev])
            dc = dcodes[:, ci]; d = (dc[iu[0]] != dc[iu[1]]).mean(1)
            P = dict(P0); P["d"] = d; P["w"] = d / (L * L)
            S, _, _ = nk.greedy_padded(P, B)
            sigA = D.A.loc[refs, S]
            Rlib_ev = Rref[:, ei]
            refm_con = Rref[:, ci].mean(1)
            for a in rep_test:
                ham = (sigA != D.ev.loc[a, S]).sum(1).to_numpy()
                mn = int(ham.min()); near_idx = np.flatnonzero(ham == mn)
                er = evR.loc[a, dep_menus].to_numpy(np.float64)[ei]
                dreg = np.abs(Rlib_ev - er).mean(1)
                pred = float(refm_con[near_idx].mean()); tgt = float(er.mean())
                rows.append(dict(domain=dom, regime=regime, fold=fold, agent=a, family=D.family[a], nov=mn, n_tied=len(near_idx),
                                 nearest_signature_refs="|".join(refs[i] for i in near_idx[:6]),
                                 dmin_reg_eval=float(dreg.min()), dmin_ref_eval=refs[int(np.argmin(dreg))],
                                 kappa_reg_chosen_set_eval=float(dreg[near_idx].mean()), kappa_reg_min_over_tied_eval=float(dreg[near_idx].min()),
                                 pred=pred, tgt=tgt, err=abs(pred - tgt)))
        print(dom, regime, "done", flush=True)
jf = pd.DataFrame(rows)
jf.to_csv(OUT / "nearest_deployment_distance_j2folds.csv", index=False)

# check: fold-averaged per-agent error reproduces J2's RuleReveal action cell (represented family, split 0)
cells = pd.read_csv(ROOT / "results/j2_multi/split_cells.csv")
for (dom, regime), g in jf.groupby(["domain", "regime"]):
    mine = float(g.groupby("agent").err.mean().mean())
    ref = float(cells[(cells.split == 0) & (cells.domain == dom) & (cells.regime == regime) & (cells.readout == "action") & (cells.selector == "rulereveal_direct")].mae_rep.iloc[0])
    print(f"check {dom} {regime}: fold-averaged MAE {mine:.6f} vs J2 split 0 {ref:.6f} (diff {abs(mine - ref):.1e})")

# summary over agents, per domain x regime x source
sb = pd.read_csv(OUT / "nearest_deployment_distance.csv")
srcs = [("submitted bank, all deployment menus", sb.assign(fold="all"), "dmin_reg", "kappa_reg_chosen_set", "kappa_reg_min_over_tied")]
for fold in ("A_con_B_ev", "B_con_A_ev"):
    srcs.append((f"J2 canonical split, evaluation half of fold {fold}", jf[jf.fold == fold], "dmin_reg_eval", "kappa_reg_chosen_set_eval", "kappa_reg_min_over_tied_eval"))
summ = []
for label, df, cd, ck, cm in srcs:
    for (dom, regime), g in df.groupby(["domain", "regime"], sort=False):
        r = dict(source=label, domain=dom, regime=regime, agents=len(g), novelty_zero=int((g.nov == 0).sum()))
        for name, col in (("dmin", cd), ("kappa_tie_mean", ck), ("kappa_min_over_tied", cm)):
            x = g[col]
            r.update({f"{name}_median": float(x.median()), f"{name}_p10": float(x.quantile(.10)), f"{name}_p90": float(x.quantile(.90)),
                      f"{name}_max": float(x.max()), f"{name}_count_zero": int((x == 0).sum())})
        summ.append(r)
summ = pd.DataFrame(summ)
summ.to_csv(OUT / "proximity_summary.csv", index=False)
pd.set_option("display.width", 250)
print(summ[["source", "domain", "regime", "agents", "novelty_zero", "dmin_median", "dmin_p90", "dmin_max", "dmin_count_zero",
            "kappa_tie_mean_median", "kappa_tie_mean_p90", "kappa_tie_mean_max", "kappa_min_over_tied_count_zero"]].round(5).to_string(index=False))
