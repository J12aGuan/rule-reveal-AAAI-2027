#!/usr/bin/env python3
"""N1: genuine leave-one-family-out on broad mechanism families (linear_utility,
latent_threshold, learned_mlp), per the work packet protocol:
  remove family f from the design library AND from the calibration roster; reselect at B=8
  (RuleReveal, regime weights; unweighted disagreement); recompute signatures, reference
  target means and the paper-rule threshold; evaluate the original test agents of family f
  (primary) and the unchanged full test pool (separate population); compare with the intact
  122-agent library under the same calibration roster, and with ten size-matched random
  reference subsets that each retain at least one member of f (frozen PCG64 masks).
Both domains, both regimes, both readouts. Secondary: the same protocol over the registry's
finer family labels (family-label ablation), reported separately.
Outputs: results/n1/family_exclusion.csv, family_predictions_long.csv, library_masks.csv"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/n1"; OUT.mkdir(parents=True, exist_ok=True)
N_SIZEMATCHED = 10
summary, longrows, masks = [], [], []

def run_condition(D, dom, regime, fold_label, fold_type, fam_name, members_test, cond, library, cal_roster, P_full):
    P = nk.pair_struct(D, regime, library)
    for method, wts in (("rulereveal_direct", None), ("unweighted_disagreement", "unweighted")):
        S, n_sel, n_pad = nk.greedy_padded(P, nk.B, weights=wts)
        diag_lib = nk.diagnostics(P, S); diag_audit = nk.diagnostics(P_full, S)
        key = D.broad if fold_type == "broad" else D.family   # 28 Oct fix: fine folds judge representation by fine family
        lib_fams = {key[r] for r in library}
        rep_now = {a: (key[a] in lib_fams) for a in D.test}
        for readout in ("action", "score"):
            t = nk.predict(D, S, D.test, library, regime, readout)
            c = nk.predict(D, S, cal_roster, library, regime, readout) if cal_roster else t.iloc[0:0]
            tau, feas = (nk.calibrate_paper(c) if len(cal_roster) >= nk.MIN_ACCEPTED else (None, []))
            cal_status = "ok" if tau is not None else ("insufficient_calibration_roster" if len(cal_roster) < nk.MIN_ACCEPTED else "abstain_all_no_feasible_cutoff")
            tf = t[t.agent.isin(members_test)]; tpool = t
            trep = t[[rep_now[a] for a in t.agent]]
            sel_f = nk.selective(tf, tau); sel_pool = nk.selective(tpool, tau)
            null = nk.library_mean_null(D, library, regime, members_test)
            summary.append(dict(domain=dom, regime=regime, fold_type=fold_type, fold=fold_label, family=fam_name,
                condition=cond, selector=method, readout=readout, library_size=len(library), calibration_n=len(cal_roster),
                n_test_family=len(tf), mae_family=nk.mae(tf), mae_family_null=nk.mae(null),
                median_novelty_family=float(tf.nov.median()) if len(tf) else float("nan"),
                exact_match_fraction_family=float((tf.nov == 0).mean()) if len(tf) else float("nan"),
                median_kappa_reg_family=float(tf.kappa_reg.median()) if len(tf) else float("nan"),
                median_dmin_reg_family=float(tf.dmin_reg.median()) if len(tf) else float("nan"),
                mae_full_test_pool=nk.mae(tpool), mae_represented_under_current_library=nk.mae(trep), n_represented_under_current_library=len(trep),
                calibration_status=cal_status, tau=tau,
                accepted_family=sel_f["accepted"], coverage_family=sel_f["coverage"], accepted_mae_family=sel_f["accepted_mae"],
                abstained_mae_family=sel_f["abstained_mae"], accepted_err_gt_005_family=sel_f["accepted_err_gt_005"],
                accepted_pool=sel_pool["accepted"], coverage_pool=sel_pool["coverage"], accepted_mae_pool=sel_pool["accepted_mae"],
                A_S_library=diag_lib["A_S"], A_empty_library=diag_lib["A_empty"], radius_library=diag_lib["radius"],
                A_S_audit122=diag_audit["A_S"], radius_audit122=diag_audit["radius"], coverable_residual_fraction_audit122=diag_audit["coverable_residual_fraction"],
                selected_count=n_sel, padding_count=n_pad, suite="|".join(S)))
            for r in t.itertuples():
                longrows.append(dict(domain=dom, regime=regime, fold_type=fold_type, fold=fold_label, family=fam_name, condition=cond,
                    selector=method, readout=readout, agent=r.agent, agent_broad_family=D.broad[r.agent], agent_family=D.family[r.agent],
                    in_excluded_family=r.agent in members_test, represented_original=D.rep_flag[r.agent],
                    represented_under_current_library=rep_now[r.agent], nov=r.nov, nov_norm=r.nov_norm, pred=r.pred, tgt=r.tgt, err=r.err,
                    n_tied=r.n_tied, near=r.near, kappa_reg=r.kappa_reg, dmin_reg=r.dmin_reg, tau=tau,
                    accepted=(tau is not None and r.nov_norm <= tau)))
    masks.append(dict(domain=dom, regime=regime, fold_type=fold_type, fold=fold_label, condition=cond, library_size=len(library),
                      library="|".join(library), calibration="|".join(cal_roster)))

for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    for regime in ("matched", "shifted"):
        P_full = nk.pair_struct(D, regime, D.refs)
        for fold_type, famkey in (("broad", D.broad), ("fine", D.family)):
            fams = sorted({famkey[a] for a in D.refs})
            for f in fams:
                members_ref = [a for a in D.refs if famkey[a] == f]
                members_test = [a for a in D.test if famkey[a] == f]
                members_cal = [a for a in D.cal if famkey[a] == f]
                label = f"{fold_type}:{f}"
                if not members_test:
                    summary.append(dict(domain=dom, regime=regime, fold_type=fold_type, fold=label, family=f, condition="unavailable",
                                        selector="", readout="", library_size=len(D.refs) - len(members_ref), calibration_n=len(D.cal) - len(members_cal),
                                        n_test_family=0, calibration_status="no_independent_test_agent"))
                    continue
                reduced = [a for a in D.refs if famkey[a] != f]
                cal_roster = [a for a in D.cal if famkey[a] != f]
                run_condition(D, dom, regime, label, fold_type, f, members_test, "excluded", reduced, cal_roster, P_full)
                run_condition(D, dom, regime, label, fold_type, f, members_test, "intact", list(D.refs), cal_roster, P_full)
                if fold_type == "broad":
                    for r in range(N_SIZEMATCHED):
                        g = nk.rng_for(f"n1_sizematched_{f}", dom, "library", r)
                        while True:
                            idx = sorted(g.choice(len(D.refs), len(reduced), replace=False).tolist())
                            lib = [D.refs[i] for i in idx]
                            if any(famkey[a] == f for a in lib): break
                        run_condition(D, dom, regime, label, fold_type, f, members_test, f"sizematched_{r}", lib, cal_roster, P_full)
        print(f"{dom} {regime}: done", flush=True)

summ = pd.DataFrame(summary); summ.to_csv(OUT / "family_exclusion.csv", index=False)
pd.DataFrame(longrows).to_csv(OUT / "family_predictions_long.csv", index=False)
pd.DataFrame(masks).to_csv(OUT / "library_masks.csv", index=False)

# paired differences vs intact (same fold, selector, readout, regime), family agents only
lg = pd.DataFrame(longrows); lg = lg[lg.in_excluded_family]
key = ["domain", "regime", "fold", "selector", "readout", "agent"]
intact = lg[lg.condition == "intact"].set_index(key).err
rows = []
for cond, g in lg[lg.condition != "intact"].groupby("condition"):
    gg = g.set_index(key); d = gg.err - intact.reindex(gg.index)
    for k, sub in d.groupby(level=["domain", "regime", "fold", "selector", "readout"]):
        rows.append(dict(zip(["domain", "regime", "fold", "selector", "readout"], k)) | dict(condition=cond, n=len(sub), mean_paired_diff=float(sub.mean()), median_paired_diff=float(sub.median())))
pd.DataFrame(rows).to_csv(OUT / "paired_differences.csv", index=False)

# headline print: broad folds, excluded vs intact vs size-matched mean, action readout
b = summ[(summ.fold_type == "broad") & (summ.condition != "unavailable")]
for (dom, regime, readout), g in b.groupby(["domain", "regime", "readout"]):
    print(f"\n=== {dom} / {regime} / {readout} readout: broad-family exclusion (RuleReveal | unweighted) ===")
    for fold, gf in g.groupby("fold"):
        line = f"  {fold:28s} n={int(gf.n_test_family.iloc[0]):3d} "
        for method in ("rulereveal_direct", "unweighted_disagreement"):
            gm = gf[gf.selector == method]
            ex = gm[gm.condition == "excluded"].iloc[0]; it = gm[gm.condition == "intact"].iloc[0]
            sm = gm[gm.condition.str.startswith("sizematched")]
            line += f"| {method[:10]}: intact {it.mae_family:.4f} excluded {ex.mae_family:.4f} sizematched {sm.mae_family.mean():.4f} (nov {ex.median_novelty_family:.1f}, exact {ex.exact_match_fraction_family:.2f}, cal {ex.calibration_status}, tau {ex.tau}, acc {ex.accepted_family}/{int(ex.n_test_family)} accMAE {ex.accepted_mae_family:.4f}) "
        print(line)
