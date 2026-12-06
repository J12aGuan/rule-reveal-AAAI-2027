#!/usr/bin/env python3
"""J3: when does weighting help, and is the mixed candidate bank essential?
Bank restriction: at B=8, both targets, both domains, RuleReveal, unweighted and 100
random draws on the full 500-menu bank, the 250 matched-origin (candidate_condition=standard)
menus, and the 250 shifted-origin (stress) menus, using the bank metadata; every suite evaluated
under identical target weights and identical test agents; A, radius, both-readout MAE, composition.
Mixture sensitivity: for lambda in {0,.25,.5,.75,1}, D_mix = lambda D_matched +
(1-lambda) D_shifted with g(d)=d on the full bank; select at B in {4,8,16}; evaluate every suite
under every mixture (A absolute and normalized, wrong-regime ratios) and under its own mixture
target means (MAE); compare with unweighted. Action distance first, then regret distance.
Outputs: results/j3/bank_controls.csv, mixture_grid.csv, mixture_cross_evaluation.csv, suite_overlap.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk, jk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/j3"; OUT.mkdir(parents=True, exist_ok=True)
B = 8; N_RANDOM = 100; LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0); BUDGETS = (4, 8, 16)
bank_rows, mix_rows, cross_rows, overlap_rows = [], [], [], []

for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    std = [m for m in D.menus if D.condition[m] == "standard"]; stress = [m for m in D.menus if D.condition[m] == "stress"]
    banks = {"full_500": D.menus, "matched_origin_250": std, "shifted_origin_250": stress}
    P = {reg: nk.pair_struct(D, reg, D.refs) for reg in ("matched", "shifted")}
    # ---------------- bank restriction
    for sel_reg in ("matched", "shifted"):
        for bank_name, allowed in banks.items():
            suites = {}
            S, ns, npad = nk.greedy_padded(P[sel_reg], B, allowed=allowed); suites["rulereveal_direct"] = (S, ns, npad)
            S, ns, npad = nk.greedy_padded(P[sel_reg], B, weights="unweighted", allowed=allowed); suites["unweighted_disagreement"] = (S, ns, npad)
            rnd = []
            for r in range(N_RANDOM):
                g = nk.rng_for(f"j3_random_{bank_name}", dom, "candidate", r)
                rnd.append([allowed[i] for i in sorted(g.choice(len(allowed), B, replace=False).tolist())])
            def evaluate(name, S, ns, npad, rep=None):
                for eval_reg in ("matched", "shifted"):
                    dg = nk.diagnostics(P[eval_reg], S)
                    row = dict(domain=dom, selection_weights=sel_reg, bank=bank_name, selector=name, replicate=rep, evaluation_target=eval_reg,
                               A_S=dg["A_S"], A_empty=dg["A_empty"], radius=dg["radius"], coverable_residual_fraction=dg["coverable_residual_fraction"],
                               selected_count=ns, padding_count=npad, n_stress_in_suite=sum(D.condition[m] == "stress" for m in S))
                    for ro in ("action", "score"):
                        t = nk.predict(D, S, D.test, D.refs, eval_reg, ro); rp = t[t.agent.isin(D.test_rep)]
                        row[f"mae_rep_{ro}"] = nk.mae(rp); row[f"mae_all_{ro}"] = nk.mae(t)
                    bank_rows.append(row)
            for name, (S, ns, npad) in suites.items(): evaluate(name, S, ns, npad)
            for r_i, S in enumerate(rnd): evaluate("random", S, B, 0, r_i)
            print(f"{dom} bank {bank_name} weights {sel_reg} done", flush=True)
    # ---------------- mixture grid (action distance, then regret distance)
    for distance in ("action", "regret"):
        Pm = nk.pair_struct(D, "matched", D.refs, distance); Ps = nk.pair_struct(D, "shifted", D.refs, distance)
        Pmix = {}
        for lam in LAMBDAS:
            Pl = dict(Pm); Pl["d"] = lam * Pm["d"] + (1 - lam) * Ps["d"]; Pl["w"] = Pl["d"] / (Pl["L"] ** 2); Pmix[lam] = Pl
        for Bb in BUDGETS:
            suites = {}
            for lam in LAMBDAS:
                S, ns, npad = nk.greedy_padded(Pmix[lam], Bb); suites[f"lambda={lam}"] = (S, ns, npad)
            S, ns, npad = nk.greedy_padded(Pmix[1.0], Bb, weights="unweighted"); suites["unweighted"] = (S, ns, npad)
            # cross evaluation: every suite under every mixture
            for sname, (S, ns, npad) in suites.items():
                for lam_eval in LAMBDAS:
                    dg = nk.diagnostics(Pmix[lam_eval], S)
                    cross_rows.append(dict(domain=dom, distance=distance, B=Bb, suite_selected_under=sname, evaluated_under_lambda=lam_eval,
                                           A_S=dg["A_S"], A_empty=dg["A_empty"], A_normalized=dg["A_S"] / dg["A_empty"], radius=dg["radius"],
                                           selected_count=ns, padding_count=npad))
                # MAE under own mixture target (for lambda suites) and under both pure targets
                if sname.startswith("lambda"):
                    lam = float(sname.split("=")[1])
                    Rmix = lam * D.Rm.loc[D.refs] + (1 - lam) * D.Rs.loc[D.refs]; evmix = lam * D.evRm + (1 - lam) * D.evRs
                    for ro in ("action", "score"):
                        t = jk.predict_matrices(D, S, D.test, D.refs, Rmix, evmix, ro); rp = t[t.agent.isin(D.test_rep)]
                        mix_rows.append(dict(domain=dom, distance=distance, B=Bb, lambda_select=lam, readout=ro, target="own mixture",
                                             mae_rep=nk.mae(rp), mae_all=nk.mae(t), selected_count=ns, padding_count=npad, suite="|".join(S)))
                for ro in ("action",):
                    for tgt in ("matched", "shifted"):
                        t = nk.predict(D, S, D.test, D.refs, tgt, ro); rp = t[t.agent.isin(D.test_rep)]
                        mix_rows.append(dict(domain=dom, distance=distance, B=Bb, lambda_select=sname, readout=ro, target=tgt,
                                             mae_rep=nk.mae(rp), mae_all=nk.mae(t), selected_count=ns, padding_count=npad, suite="|".join(S)))
            names = list(suites)
            for i, a in enumerate(names):
                for b_ in names[i + 1:]:
                    Sa, Sb = set(suites[a][0]), set(suites[b_][0])
                    overlap_rows.append(dict(domain=dom, distance=distance, B=Bb, suite_a=a, suite_b=b_, overlap=len(Sa & Sb), jaccard=len(Sa & Sb) / len(Sa | Sb), identical=Sa == Sb))
            print(f"{dom} mixture {distance} B={Bb} done", flush=True)

bk = pd.DataFrame(bank_rows); bk.to_csv(OUT / "bank_controls.csv", index=False)
pd.DataFrame(mix_rows).to_csv(OUT / "mixture_grid.csv", index=False)
cr = pd.DataFrame(cross_rows); cr.to_csv(OUT / "mixture_cross_evaluation.csv", index=False)
ov = pd.DataFrame(overlap_rows); ov.to_csv(OUT / "suite_overlap.csv", index=False)
# wrong-regime ratios from the cross table: A(suite selected under lambda', eval lambda) / A(suite selected under lambda, eval lambda)
rat = []
for (dom, distance, Bb, lam_eval), g in cr.groupby(["domain", "distance", "B", "evaluated_under_lambda"]):
    own = g[g.suite_selected_under == f"lambda={lam_eval}"].A_S.iloc[0]
    for r in g.itertuples():
        rat.append(dict(domain=dom, distance=distance, B=Bb, evaluated_under_lambda=lam_eval, suite_selected_under=r.suite_selected_under, A_S=r.A_S, own_A_S=own,
                        ratio_vs_own=(r.A_S / own) if own > 0 else float("nan"), zero_denominator=own <= 0))
pd.DataFrame(rat).to_csv(OUT / "wrong_regime_ratios.csv", index=False)
print("\n=== bank restriction, B=8, RuleReveal and unweighted (random mean), both readouts ===")
for (dom, sel_reg, bank, tgt), g in bk.groupby(["domain", "selection_weights", "bank", "evaluation_target"]):
    rr = g[g.selector == "rulereveal_direct"].iloc[0]; uw = g[g.selector == "unweighted_disagreement"].iloc[0]; rd = g[g.selector == "random"]
    print(f"  {dom:10s} weights {sel_reg:7s} bank {bank:18s} target {tgt:7s} | RR A {rr.A_S:.2e} r {rr.radius:.3f} MAEa {rr.mae_rep_action:.4f} MAEs {rr.mae_rep_score:.4f} stress {int(rr.n_stress_in_suite)} | UW A {uw.A_S:.2e} MAEa {uw.mae_rep_action:.4f} | random A {rd.A_S.mean():.2e} MAEa {rd.mae_rep_action.mean():.4f}")
print("\n=== mixture: identical suites and wrong-regime ratios (action distance) ===")
print(ov[(ov.distance == "action") & (ov.suite_a.str.startswith("lambda")) & (ov.suite_b.str.startswith("lambda"))].to_string(index=False))
