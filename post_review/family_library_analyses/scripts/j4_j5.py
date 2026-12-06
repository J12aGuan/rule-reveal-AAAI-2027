#!/usr/bin/env python3
"""J4: threshold sensitivity and cutoff-definition audit, on the original matched/action B=8 suites.
  (a) paper rule (largest observed calibration cutoff with >= min count accepted and accepted MAE <= tol)
      vs code rule (observed cutoffs plus boundaries 0 and 1; greatest coverage, lowest MAE, smallest cutoff),
      for tol in {.025,.05,.10} and min count in {10, 20}, with calibration counts/errors and test accepted ids;
  (b) descriptive risk-coverage curve over q in {0, 1/8, ..., 1} plus the abstain-all state, per group
      (represented-family, original outside-family), never pooled; accepted count and count with error > .05.
  External populations are not in the submitted matrices; their rows are marked unavailable.
J5: diagnostic scale and uncertainty: priors, A(empty), A(full bank), F(S), radius, coverable residual
  fraction, the official 100 random repetitions at B=8 (02 bundle), and the bootstrap ratio definition.
Outputs: results/j4/cutoff_rule_audit.csv, threshold_sensitivity.csv, risk_coverage.csv; results/j5/diagnostic_scale.csv, results_note_j5.md"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk

ROOT = Path(sys.argv[1]); O4 = ROOT / "results/j4"; O5 = ROOT / "results/j5"; O4.mkdir(parents=True, exist_ok=True); O5.mkdir(parents=True, exist_ok=True)
B = 8
audit, sens, rc, scale = [], [], [], []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom); P = nk.pair_struct(D, "matched", D.refs)
    S = nk.official_suite(D, "matched", "rulereveal_direct")
    for ro in ("action", "score"):
        c = nk.predict(D, S, D.cal, D.refs, "matched", ro); t = nk.predict(D, S, D.test, D.refs, "matched", ro)
        for tol in (0.025, 0.05, 0.10):
            for mc in (10, 20):
                tau_p, feas = nk.calibrate_paper(c, tol, mc); tau_c, grid = nk.calibrate_code(c, tol, mc)
                sp = nk.selective(t, tau_p); sc = nk.selective(t, tau_c)
                acc_ids_p = "|".join(t[t.nov_norm <= tau_p].agent) if tau_p is not None else ""
                audit.append(dict(domain=dom, readout=ro, tolerance=tol, min_accepted=mc, tau_paper=tau_p, tau_code=tau_c, rules_agree=(tau_p == tau_c),
                                  feasible_observed_cutoffs="|".join(str(x) for x in feas), grid_code="|".join(str(g["threshold"]) for g in grid),
                                  calibration_accepted_paper=int((c.nov_norm <= tau_p).sum()) if tau_p is not None else 0,
                                  calibration_mae_paper=float(c[c.nov_norm <= tau_p].err.mean()) if tau_p is not None else float("nan"),
                                  test_accepted_paper=sp["accepted"], test_accepted_mae_paper=sp["accepted_mae"], test_accepted_ids_paper=acc_ids_p,
                                  test_accepted_code=sc["accepted"], test_accepted_mae_code=sc["accepted_mae"]))
                for grp, ids in (("represented_family", D.test_rep), ("outside_family_original", D.test_out)):
                    tg = t[t.agent.isin(ids)]; s = nk.selective(tg, tau_p)
                    sens.append(dict(domain=dom, readout=ro, tolerance=tol, min_accepted=mc, group=grp, n=len(tg), tau=tau_p, accepted=s["accepted"], coverage=s["coverage"],
                                     accepted_mae=s["accepted_mae"], abstained_mae=s["abstained_mae"], accepted_err_gt_005=s["accepted_err_gt_005"]))
        for grp, ids in (("represented_family", D.test_rep), ("outside_family_original", D.test_out)):
            tg = t[t.agent.isin(ids)]
            rc.append(dict(domain=dom, readout=ro, group=grp, q="abstain_all", n=len(tg), accepted=0, coverage=0.0, accepted_mae=float("nan"), accepted_err_gt_005=0))
            for q in np.arange(0, 1.0001, 1 / 8):
                s = nk.selective(tg, float(q))
                rc.append(dict(domain=dom, readout=ro, group=grp, q=float(q), n=len(tg), accepted=s["accepted"], coverage=s["coverage"], accepted_mae=s["accepted_mae"], accepted_err_gt_005=s["accepted_err_gt_005"]))
        for grp in ("deployed_algorithms", "language_models"):
            rc.append(dict(domain=dom, readout=ro, group=grp, q="unavailable", n=np.nan, accepted=np.nan, coverage=np.nan, accepted_mae=np.nan, accepted_err_gt_005=np.nan))
    # ---------------- J5
    dg = nk.diagnostics(P, S)
    coord = f"{dom}__matched_deployment__action__graded"
    rr = pd.read_csv(D.MAIN / coord / "random_repetitions.csv"); rr8 = rr[rr.budget == B]
    rand_A = [nk.diagnostics(P, s.split("|")[:B])["A_S"] for s in rr8.selected_menu_ids]
    bc = pd.read_csv(D.MAIN / coord / "budget_curve.csv")
    scale.append(dict(domain=dom, prior="uniform 1/122 over the reference library", n_pairs=int(len(P["w"])), A_empty=dg["A_empty"], A_fullbank_500=dg["A_fullbank"],
                      A_S8=dg["A_S"], F_S8=dg["F_S"], normalized_coverage_S8=1 - dg["A_S"] / dg["A_empty"], coverable_residual_fraction_S8=dg["coverable_residual_fraction"],
                      radius_action_S8=dg["radius"], radius_regret_S8=nk.diagnostics(nk.pair_struct(D, "matched", D.refs, "regret"), S)["radius"],
                      random_B8_A_mean=float(np.mean(rand_A)), random_B8_A_median=float(np.median(rand_A)), random_B8_A_p5=float(np.percentile(rand_A, 5)), random_B8_A_p95=float(np.percentile(rand_A, 95)),
                      random_B8_n=len(rand_A), budget_curve_columns="|".join(bc.columns)))
pd.DataFrame(audit).to_csv(O4 / "cutoff_rule_audit.csv", index=False); pd.DataFrame(sens).to_csv(O4 / "threshold_sensitivity.csv", index=False)
pd.DataFrame(rc).to_csv(O4 / "risk_coverage.csv", index=False); sc = pd.DataFrame(scale); sc.to_csv(O5 / "diagnostic_scale.csv", index=False)
note = """# J5 results note (from Nicholas's independent implementation)

Priors: uniform 1/122 over the reference library in every reported configuration; the unweighted-disagreement baseline uses pair weights all equal to one, which also removes prior weighting.

Bootstrap ratio definition (bootstrap_deployment.py): each repetition resamples the 1,000 deployment menus with replacement, recomputes pair distances and pair weights, reselects the suite at B=8, and evaluates the resampled suite under the FULL-SAMPLE pair weights; the recorded quantity is its normalized weighted coverage F(S_resampled)/A(empty) under the full-sample weights. The "full-bank diagnostic-value ratio" is that quantity divided by the full-sample suite's own normalized coverage, F(S_full)/A(empty), so numerator and denominator are both evaluated under the full-sample (full-bank) weights; the supplement's 0.999786 is the fifth percentile of this ratio over 500 resamples.

Figure 2 marks to define in the camera-ready: marker size = group size; numeric annotations = accepted-group MAE; horizontal bars = the calibrated novelty cutoff per population; shaded regions = abstained range. Replace "deployed algorithm" by "external algorithm".
"""
(O5 / "results_note_j5.md").write_text(note)
print(pd.DataFrame(audit)[["domain", "readout", "tolerance", "min_accepted", "tau_paper", "tau_code", "rules_agree", "test_accepted_paper", "test_accepted_mae_paper"]].to_string(index=False))
print(sc.T.to_string())
