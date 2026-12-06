#!/usr/bin/env python3
"""Additional analyses for RuleReveal (AAAI-27 #27714), all from frozen data.

Nothing here is new collection. Every number derives from the delivered
01 bundle (reference and held-out matrices), the official suites recorded in
the 02 and 03 bundles, and the frozen menu bank.

Analyses:
  A  cross-selector downstream prediction, same predictor and budget
  B  leave-one-family-out
  C  reference-library subsampling
  D  nearest-reference deployment distance and the Proposition 6 bound
  E  selection restricted to the matched half of the candidate bank
  F  calibration-tolerance sensitivity on held-out populations
  G  normalized coverable ambiguity and A(empty)
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(sys.argv[1])
CORE = ROOT / "data/01_core_matrices_seed2099/core_matrices"
MAIN = ROOT / "data/02_main_results_seed2099"
ROB = ROOT / "data/03_robustness_seed2099"
BANK = ROOT / "data/seed_2099_cfg_8f11d6007bac/seed_2099_cfg_8f11d6007bac"
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
B = 8
REPORTED_TAU = {"subset": 0.375, "scheduling": 0.25}

# ----------------------------------------------------------------- loading
def load(dom):
    reg = pd.read_csv(CORE / "agent_registry.csv")
    reg = reg[reg.domain == dom]
    D = dict(
        reg=reg,
        A=pd.read_csv(CORE / dom / "candidate/actions.csv", index_col=0),
        Am=pd.read_csv(CORE / dom / "matched_deployment/actions.csv", index_col=0),
        Rm=pd.read_csv(CORE / dom / "matched_deployment/regret.csv", index_col=0),
        As=pd.read_csv(CORE / dom / "shifted_deployment/actions.csv", index_col=0),
        Rs=pd.read_csv(CORE / dom / "shifted_deployment/regret.csv", index_col=0),
        ev=pd.read_csv(CORE / dom / "candidate/evaluation_actions.csv", index_col=0),
        evRm=pd.read_csv(CORE / dom / "matched_deployment/evaluation_deployment_regret.csv", index_col=0),
        evRs=pd.read_csv(CORE / dom / "shifted_deployment/evaluation_deployment_regret.csv", index_col=0),
        menus=pd.read_csv(BANK / "candidate" / dom / "menus.csv"),
    )
    D["cal"] = [a for a in reg[reg.split == "calibration"].agent_id if a in D["ev"].index]
    D["test"] = [a for a in reg[reg.split == "test"].agent_id if a in D["ev"].index]
    rep = set(reg[reg.represented_family == True].agent_id)
    D["test_rep"] = [a for a in D["test"] if a in rep]
    D["test_out"] = [a for a in D["test"] if a not in rep]
    D["family"] = dict(zip(reg.agent_id, reg.family))
    return D

# ----------------------------------------------------------------- geometry
def pair_struct(A, Adep, Rdep, distance="action", agents=None):
    """Separation matrix over candidate menus and deployment distance per pair."""
    if agents is not None:
        A, Adep, Rdep = A.loc[agents], Adep.loc[agents], Rdep.loc[agents]
    L = len(A); iu = np.triu_indices(L, 1)
    Ac = A.to_numpy()
    sep = (Ac[iu[0]] != Ac[iu[1]]).T.copy()            # menus x pairs
    if distance == "action":
        M = Adep.to_numpy(); d = (M[iu[0]] != M[iu[1]]).mean(1)
    else:
        R = Rdep.to_numpy(np.float64); d = np.abs(R[iu[0]] - R[iu[1]]).mean(1)
    w = d / (L * L)                                    # p_i p_j D_ij, p = 1/L
    return dict(sep=sep, w=w, d=d, iu=iu, L=L, menus=list(A.columns), agents=list(A.index))

def greedy(P, budget, allowed=None):
    sep, w, menus = P["sep"], P["w"], P["menus"]
    cand = list(range(len(menus))) if allowed is None else [menus.index(m) for m in allowed]
    cov = np.zeros(len(w), bool); S = []
    for _ in range(budget):
        g = (sep[cand] & ~cov) @ w
        k = int(np.argmax(g))
        if g[k] <= 1e-18: break
        S.append(menus[cand[k]]); cov |= sep[cand[k]]
    return S

def residual(P, S):
    cov = np.zeros(len(P["w"]), bool)
    for m in S: cov |= P["sep"][P["menus"].index(m)]
    return float(P["w"][~cov].sum())

def radius(P, S):
    """Diagnostic radius: max deployment distance among pairs sharing a signature."""
    cov = np.zeros(len(P["w"]), bool)
    for m in S: cov |= P["sep"][P["menus"].index(m)]
    return float(P["d"][~cov].max()) if (~cov).any() else 0.0

# ----------------------------------------------------------------- predictor
def predict(D, S, ids, refs=None, regime="m"):
    """Nearest-signature predictor used in the paper. Returns per-agent rows."""
    A = D["A"] if refs is None else D["A"].loc[refs]
    R = (D["Rm"] if regime == "m" else D["Rs"]); R = R if refs is None else R.loc[refs]
    evR = D["evRm"] if regime == "m" else D["evRs"]
    sig = A[S]; refm = R.mean(1); rows = []
    for a in ids:
        ham = (sig != D["ev"].loc[a, S]).sum(1)
        near = ham[ham == ham.min()].index
        pred = float(refm.loc[near].mean()); tgt = float(evR.loc[a].mean())
        rows.append(dict(agent=a, nov=int(ham.min()), nov_norm=ham.min() / len(S),
                         pred=pred, tgt=tgt, err=abs(pred - tgt), near=list(near)))
    return pd.DataFrame(rows)

def spearman(x, y):
    from scipy.stats import spearmanr
    if len(set(x)) < 2 or len(set(y)) < 2: return float("nan")
    return float(spearmanr(x, y).correlation)

def mae(df): return float(df.err.mean()) if len(df) else float("nan")

# ----------------------------------------------------------------- suites
def official_suites(dom):
    coord = f"{dom}__matched_deployment__action__graded"
    sel = pd.read_csv(MAIN / coord / "selected_menus.csv")
    out = {}
    for m in ("rulereveal_direct", "unweighted_disagreement"):
        out[m] = list(sel[(sel.method == m) & (sel.step <= B)].sort_values("step").menu_id)
    rb = json.load(open(ROB / "remaining_baselines.json"))
    for b in rb["by_domain_regime"][f"{dom}/matched_deployment/action"]["baselines"]:
        out[b["method"]] = list(b["selected_menu_ids"])[:B]
    rr = pd.read_csv(MAIN / coord / "random_repetitions.csv")
    rr = rr[rr.budget == B]
    out["random_reps"] = [s.split("|")[:B] for s in rr.selected_menu_ids]
    return out

# ================================================================= analyses
def analysis_A(dom, D, P):
    suites = official_suites(dom)
    print(f"\n=== A. {dom}: downstream prediction, same predictor, B=8, matched regime ===")
    rows = []
    def one(name, S):
        t = predict(D, S, D["test"]); rep = t[t.agent.isin(D["test_rep"])]; out = t[t.agent.isin(D["test_out"])]
        return dict(selector=name, A_S=residual(P, S), radius=radius(P, S),
                    mae_rep=mae(rep), mae_all=mae(t), mae_out=mae(out),
                    rho_nov_err=spearman(t.nov, t.err),
                    med_nov_rep=float(rep.nov.median()), med_nov_out=float(out.nov.median()) if len(out) else float("nan"))
    for name, S in suites.items():
        if name == "random_reps": continue
        rows.append(one(name, S))
    rnd = pd.DataFrame([one("random", S) for S in suites["random_reps"]])
    r = rnd.drop(columns="selector").agg(["mean", "std", "min", "max"])
    rows.append(dict(selector="random (mean of 100)", **{c: float(r.loc["mean", c]) for c in r.columns}))
    rows.append(dict(selector="random (std of 100)", **{c: float(r.loc["std", c]) for c in r.columns}))
    rows.append(dict(selector="random (best of 100 by mae_rep)", **rnd.loc[rnd.mae_rep.idxmin()].drop("selector").to_dict()))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    df.to_csv(OUT / f"A_downstream_{dom}.csv", index=False)
    # how often does RuleReveal beat a random suite on represented-family MAE?
    rr_mae = float(df[df.selector == "rulereveal_direct"].mae_rep.iloc[0])
    frac = float((rnd.mae_rep > rr_mae).mean())
    print(f"  random suites with WORSE represented-family MAE than RuleReveal: {100*frac:.0f}% of 100")
    uw = float(df[df.selector == "unweighted_disagreement"].mae_rep.iloc[0])
    print(f"  RuleReveal vs unweighted on represented-family MAE: {rr_mae:.5f} vs {uw:.5f}")
    return df

def analysis_B(dom, D):
    print(f"\n=== B. {dom}: leave-one-family-out (remove family from library, reselect, predict its held-outs) ===")
    fam = D["family"]; refs_all = list(D["A"].index)
    fams = sorted({fam[a] for a in refs_all})
    base = predict(D, official_suites(dom)["rulereveal_direct"], D["test"])
    rows = []
    for f in fams:
        refs = [a for a in refs_all if fam[a] != f]
        held = [a for a in D["test"] if fam[a] == f]
        if not held: continue
        P = pair_struct(D["A"], D["Am"], D["Rm"], "action", refs)
        S = greedy(P, B)
        t = predict(D, S, D["test"], refs=refs)
        tf = t[t.agent.isin(held)]; to = t[~t.agent.isin(held)]
        bf = base[base.agent.isin(held)]
        rows.append(dict(family_removed=f, n_refs_removed=len(refs_all) - len(refs), n_heldout_of_family=len(held),
                         mae_family_LOFO=mae(tf), mae_family_full_library=mae(bf),
                         med_nov_family_LOFO=float(tf.nov.median()), med_nov_family_full=float(bf.nov.median()),
                         mae_other_families=mae(to), suite_overlap_with_full=len(set(S) & set(official_suites(dom)["rulereveal_direct"]))))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    df.to_csv(OUT / f"B_lofo_{dom}.csv", index=False)
    return df

def analysis_C(dom, D, P_full):
    print(f"\n=== C. {dom}: library subsampling (20 seeds per fraction) ===")
    refs_all = list(D["A"].index); S_full = official_suites(dom)["rulereveal_direct"]
    A0_full = residual(P_full, [])
    rows = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        for seed in range(20 if frac < 1 else 1):
            rng = np.random.default_rng(1000 + seed)
            refs = refs_all if frac == 1 else sorted(rng.choice(refs_all, int(round(frac * len(refs_all))), replace=False))
            P = pair_struct(D["A"], D["Am"], D["Rm"], "action", refs)
            S = greedy(P, B)
            t = predict(D, S, D["test_rep"], refs=refs)
            # evaluate the subsample-selected suite on the FULL library's objective too
            rows.append(dict(frac=frac, seed=seed, L=len(refs),
                             resid_norm_sub=residual(P, S) / residual(P, []),          # within subsampled library
                             resid_norm_full=residual(P_full, S) / A0_full,            # same suite judged on full library
                             radius_sub=radius(P, S), radius_full=radius(P_full, S),
                             mae_rep=mae(t), med_nov=float(t.nov.median()),
                             overlap_with_full_suite=len(set(S) & set(S_full))))
    df = pd.DataFrame(rows)
    g = df.groupby("frac").agg(L=("L", "first"), resid_norm_sub=("resid_norm_sub", "mean"),
                               resid_norm_full=("resid_norm_full", "mean"), radius_full=("radius_full", "mean"),
                               mae_rep_mean=("mae_rep", "mean"), mae_rep_max=("mae_rep", "max"),
                               med_nov=("med_nov", "mean"), overlap=("overlap_with_full_suite", "mean"))
    print(g.to_string(float_format=lambda x: f"{x:.5f}"))
    df.to_csv(OUT / f"C_subsample_{dom}.csv", index=False)
    return g

def analysis_D(dom, D, P_act, P_reg):
    print(f"\n=== D. {dom}: nearest-reference deployment distance (kappa) and the Proposition 6 bound ===")
    S = official_suites(dom)["rulereveal_direct"]
    eps_act, eps_reg = radius(P_act, S), radius(P_reg, S)
    print(f"  diagnostic radius at B=8: action {eps_act:.4f}, regret {eps_reg:.4f} (Lemma 1: regret <= action)")
    t = predict(D, S, D["test_rep"])
    Rm = D["Rm"]; rows = []
    for _, r in t.iterrows():
        # kappa = regret distance from the agent to its nearest-signature reference(s), min over ties
        kap = min(float(np.abs(D["evRm"].loc[r.agent].to_numpy() - Rm.loc[j].to_numpy()).mean()) for j in r.near)
        rows.append(dict(agent=r.agent, nov=r.nov, kappa=kap, err=r.err, bound=eps_reg + kap, within=r.err <= eps_reg + kap + 1e-12))
    k = pd.DataFrame(rows)
    q = k.kappa.quantile([0, .25, .5, .75, .9, 1]).to_dict()
    print("  kappa quantiles:", {f"{int(100*a)}%": round(v, 4) for a, v in q.items()})
    print(f"  agents with kappa <= eps_reg ({eps_reg:.3f}): {int((k.kappa <= eps_reg).sum())}/{len(k)}")
    print(f"  Prop 6 bound eps+kappa holds for {int(k.within.sum())}/{len(k)} represented-family test agents")
    print(f"  median err/bound ratio: {float((k.err / k.bound).median()):.3f}")
    # the deployment distance of each held-out agent to its nearest reference BY DEPLOYMENT
    near_dep = [float(np.abs(D["evRm"].loc[a].to_numpy()[None, :] - Rm.to_numpy()).mean(1).min()) for a in D["test_rep"]]
    qd = pd.Series(near_dep).quantile([0, .5, .9, 1]).to_dict()
    print("  deployment distance to nearest reference by deployment behaviour:", {f"{int(100*a)}%": round(v, 4) for a, v in qd.items()})
    k.to_csv(OUT / f"D_kappa_{dom}.csv", index=False)
    return k

def analysis_E(dom, D, P_m, P_s):
    print(f"\n=== E. {dom}: selection restricted to the matched half of the candidate bank ===")
    std = list(D["menus"][D["menus"].candidate_condition == "standard"].menu_id)
    S_full = official_suites(dom)["rulereveal_direct"]
    S_half = greedy(P_m, B, allowed=std)
    for lab, S in (("full bank (RuleReveal)", S_full), ("matched half only", S_half)):
        t = predict(D, S, D["test_rep"]); ts = predict(D, S, D["test_rep"], regime="s")
        print(f"  {lab:24s} A_matched={residual(P_m,S):.6f}  A_shifted={residual(P_s,S):.6f}  "
              f"MAE_rep matched={mae(t):.5f} shifted-target={mae(ts):.5f}  stress menus in suite={sum(m not in std for m in S)}")
    print(f"  overlap of the two suites: {len(set(S_full)&set(S_half))}/8")

def analysis_F(dom, D):
    print(f"\n=== F. {dom}: calibration-tolerance sensitivity, held-out populations ===")
    S = official_suites(dom)["rulereveal_direct"]
    c = predict(D, S, D["cal"]); t = predict(D, S, D["test"])
    obs = sorted(c.nov.unique())
    for tol in (0.025, 0.05, 0.10):
        feas = [x for x in obs if (c.nov <= x).sum() >= 10 and c[c.nov <= x].err.mean() <= tol]
        tau = max(feas) / B if feas else None
        acc = t[t.nov_norm <= tau] if tau is not None else t.iloc[0:0]
        ab = t[t.nov_norm > tau] if tau is not None else t
        print(f"  tol={tol:<6} tau*={tau}  abstained {len(ab)}/{len(t)} ({100*len(ab)/len(t):.0f}%)  "
              f"accepted MAE={mae(acc):.5f}  abstained MAE={mae(ab):.5f}")
    print(f"  (reported tau* = {REPORTED_TAU[dom]}; calibration novelty values observed: {[x/B for x in obs]})")

def analysis_G(dom, P_m):
    S = official_suites(dom)["rulereveal_direct"]
    A0 = residual(P_m, []); AS = residual(P_m, S)
    print(f"\n=== G. {dom}: normalization ===  A(empty)={A0:.5f}  A(S8)={AS:.6f}  "
          f"normalized coverable ambiguity removed = {1-AS/A0:.5f}  (fraction of positive pair weight covered)")

# ================================================================= main
if __name__ == "__main__":
    for dom in ("subset", "scheduling"):
        D = load(dom)
        P_m = pair_struct(D["A"], D["Am"], D["Rm"], "action")
        P_s = pair_struct(D["A"], D["As"], D["Rs"], "action")
        P_r = pair_struct(D["A"], D["Am"], D["Rm"], "regret")
        # --- validation: my greedy must reproduce the official suite, my predictor the official predictions
        S_my = greedy(P_m, B); S_off = official_suites(dom)["rulereveal_direct"]
        assert S_my == S_off, (dom, S_my, S_off)
        off = pd.read_csv(MAIN / f"{dom}__matched_deployment__action__graded/test/test_predictions.csv").set_index("agent_id")
        mine = predict(D, S_off, D["test"]).set_index("agent")
        dmax = float((mine.pred - off.loc[mine.index, "predicted_regret"]).abs().max())
        assert dmax < 1e-9, dmax
        print(f"\n##### {dom.upper()}: validation passed (greedy suite identical; predictor matches official per-agent predictions, max dev {dmax:.1e})")
        analysis_G(dom, P_m)
        analysis_A(dom, D, P_m)
        analysis_B(dom, D)
        analysis_C(dom, D, P_m)
        analysis_D(dom, D, P_m, P_r)
        analysis_E(dom, D, P_m, P_s)
        analysis_F(dom, D)
