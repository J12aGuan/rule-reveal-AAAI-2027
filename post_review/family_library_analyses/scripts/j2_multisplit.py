#!/usr/bin/env python3
"""J2 robustness to the template split (answers Jiaming's 28 Oct issue 5: J2 magnitudes depend on the fold
assignment). Repeats the separated-sample evaluation over K random template splits, keyed
SHA256("20261027|J2|<domain>|deployment|<r>") for r = 0..K-1, so r = 0 is the canonical split shared by both
implementations. Per split and fold: construction half supplies pair distances, design weights and reference
mean regrets; evaluation half supplies held-out targets; per-agent errors are averaged over the two folds.
Selectors: RuleReveal, unweighted disagreement (both rebuilt on each construction half), the four
bank-only baselines (k-center, facility location, max average regret, score-profile coreset; fixed across
splits) and 100 random suites (key J2, candidate bank, draw d; fixed across splits).
Outputs: results/j2_multi/split_cells.csv (one row per split x domain x regime x readout x selector),
results/j2_multi/summary.csv (distribution over splits). scripts/j2_multisplit_validate.py then checks split 0 against
Jiaming's 168 fold-averaged cells (results/j2_multi/validation_r0.csv)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk, jk

ROOT = Path(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 50
OUT = ROOT / "results/j2_multi"; OUT.mkdir(parents=True, exist_ok=True)
B = 8; N_RANDOM = 100
rows = []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    refs, test = D.refs, D.test
    rep = np.array([D.rep_flag[a] for a in test]); out = ~rep
    # integer action codes per candidate menu column, shared by references and held-outs
    Aref = D.A.loc[refs]; Aev = D.ev.loc[test, D.menus]
    codes_ref = np.zeros(Aref.shape, np.int32); codes_ev = np.zeros(Aev.shape, np.int32)
    for j, m in enumerate(D.menus):
        cats = pd.Index(pd.unique(pd.concat([Aref[m], Aev[m]], ignore_index=True)))
        codes_ref[:, j] = cats.get_indexer(Aref[m]); codes_ev[:, j] = cats.get_indexer(Aev[m])
    Rc_ref = D.Rc.loc[refs, D.menus].to_numpy(np.float64); Rc_ev = D.evRc.loc[test, D.menus].to_numpy(np.float64)
    midx = {m: j for j, m in enumerate(D.menus)}
    tie_cache = {}
    def ties(S, readout):
        key = (tuple(S), readout)
        if key not in tie_cache:
            cols = [midx[m] for m in S]
            if readout == "action":
                dist = (codes_ev[:, None, cols] != codes_ref[None, :, cols]).sum(2).astype(np.float64)
            else:
                rr = Rc_ref[:, cols].tolist()
                dist = np.array([nk.score_l1(row, rr) for row in Rc_ev[:, cols].tolist()])   # production L1 (Python sum), see nk.score_l1
            mn = dist.min(1, keepdims=True)
            tie_cache[key] = (dist == mn)          # held-outs x references, exact-minimum tie sets
        return tie_cache[key]
    geo = {"kcenter_menu_diversity": jk.kcenter(D, B), "facility_location_coreset": jk.facility_location(D, B),
           "max_average_regret": jk.max_average_regret(D, B), "score_profile_coreset": jk.score_profile_coreset(D, B)}
    rand = [[D.menus[i] for i in sorted(nk.rng_for("J2", dom, "candidate", d).choice(len(D.menus), B, replace=False).tolist())] for d in range(N_RANDOM)]
    sep_full = None
    for regime in ("matched", "shifted"):
        Adep, Rdep, evR = D.dep(regime)
        dep_menus = list(Rdep.columns)
        Mref = Adep.loc[refs, dep_menus]
        dcodes = np.zeros(Mref.shape, np.int32)
        for j, m in enumerate(dep_menus):
            dcodes[:, j] = pd.factorize(Mref[m])[0]
        Rref = Rdep.loc[refs, dep_menus].to_numpy(np.float64); Rev = evR.loc[test, dep_menus].to_numpy(np.float64)
        dj = {m: j for j, m in enumerate(dep_menus)}
        P0 = jk.pair_struct_matrices(D, refs, Adep, Rdep)          # sep matrix and pair index (deployment part replaced below)
        iu = P0["iu"]; L = len(refs)
        for r in range(K):
            h = jk.template_halves(D, task="J2", replicate=r)
            mA, mB = h[regime]
            fold_err = {}
            for fold, (con, ev) in (("A_con_B_ev", (mA, mB)), ("B_con_A_ev", (mB, mA))):
                ci = np.array([dj[m] for m in con]); ei = np.array([dj[m] for m in ev])
                dc = dcodes[:, ci]; d = (dc[iu[0]] != dc[iu[1]]).mean(1)
                P = dict(P0); P["d"] = d; P["w"] = d / (L * L)
                S_rr, _, _ = nk.greedy_padded(P, B); S_uw, _, _ = nk.greedy_padded(P, B, weights="unweighted")
                refm = Rref[:, ci].mean(1); tgt = Rev[:, ei].mean(1)
                suites = {"rulereveal_direct": S_rr, "unweighted_disagreement": S_uw} | geo
                for name, S in list(suites.items()) + [(f"random_{k}", S) for k, S in enumerate(rand)]:
                    for ro in ("action", "score"):
                        T = ties(S, ro)
                        pred = (T * refm[None, :]).sum(1) / T.sum(1)
                        fold_err.setdefault((name, ro), []).append(np.abs(pred - tgt))
            for (name, ro), errs in fold_err.items():
                e = np.mean(errs, axis=0)
                rows.append(dict(split=r, domain=dom, regime=regime, readout=ro, selector=name,
                                 mae_rep=float(e[rep].mean()), mae_all=float(e.mean()), mae_out=float(e[out].mean())))
            print(f"{dom} {regime} split {r} done", flush=True)
df = pd.DataFrame(rows)
rnd = df[df.selector.str.startswith("random_")]
det = df[~df.selector.str.startswith("random_")]
rmean = rnd.groupby(["split", "domain", "regime", "readout"], as_index=False)[["mae_rep", "mae_all", "mae_out"]].mean()
rmean["selector"] = "random (mean of 100)"
cells = pd.concat([det, rmean], ignore_index=True)
cells.to_csv(OUT / "split_cells.csv", index=False)
# distribution over splits
summ = []
for (dom, regime, ro), g in cells.groupby(["domain", "regime", "readout"]):
    piv = g.pivot_table(index="split", columns="selector", values="mae_rep")
    detcols = [c for c in piv.columns if c != "random (mean of 100)"]
    rr = piv["rulereveal_direct"]
    for sel in piv.columns:
        s = piv[sel]
        summ.append(dict(domain=dom, regime=regime, readout=ro, selector=sel, splits=len(s), mae_rep_mean=s.mean(), mae_rep_sd=s.std(ddof=1),
                         mae_rep_p5=s.quantile(.05), mae_rep_p95=s.quantile(.95), mae_rep_split0=s.loc[0],
                         diff_minus_rulereveal_mean=(s - rr).mean(), diff_minus_rulereveal_p5=(s - rr).quantile(.05), diff_minus_rulereveal_p95=(s - rr).quantile(.95),
                         splits_rulereveal_lower=int((rr < s - 1e-15).sum()), splits_tied=int((np.abs(rr - s) <= 1e-15).sum()),
                         splits_rulereveal_lowest_of_6=int((piv[detcols].idxmin(axis=1) == "rulereveal_direct").sum()),
                         splits_rulereveal_lowest_of_7=int((piv.idxmin(axis=1) == "rulereveal_direct").sum())))
pd.DataFrame(summ).to_csv(OUT / "summary.csv", index=False)
pd.set_option("display.width", 250)
sm = pd.DataFrame(summ)
print(sm[sm.selector.isin(["rulereveal_direct", "unweighted_disagreement", "score_profile_coreset", "random (mean of 100)"])][
    ["domain", "regime", "readout", "selector", "mae_rep_mean", "mae_rep_p5", "mae_rep_p95", "mae_rep_split0", "splits_rulereveal_lower", "splits_rulereveal_lowest_of_6", "splits_rulereveal_lowest_of_7"]].round(5).to_string(index=False))
