#!/usr/bin/env python3
"""N1 optional variant, labeled separately as the work packet asks ("A fixed-suite removal variant is optional
and must be labeled separately"). For every broad-family fold it keeps the intact library's B=8 suite (no
reselection), removes family f from the reference library and from the calibration roster, recomputes
signatures, reference target means and the paper-rule threshold, and evaluates the same test agents. Comparing
it with the primary excluded condition (suite reselected on the reduced library) separates what the suite
loses from what the library loses. Both domains, both regimes, both selectors, both readouts.
Output: results/n1/family_exclusion_fixed_suite.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import nk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/n1"
prim = pd.read_csv(OUT / "family_exclusion.csv")
rows = []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    for regime in ("matched", "shifted"):
        P_full = nk.pair_struct(D, regime, D.refs)
        for f in sorted({D.broad[a] for a in D.refs}):
            members_test = [a for a in D.test if D.broad[a] == f]
            if not members_test:
                continue
            reduced = [a for a in D.refs if D.broad[a] != f]
            cal_roster = [a for a in D.cal if D.broad[a] != f]
            for method, wts in (("rulereveal_direct", None), ("unweighted_disagreement", "unweighted")):
                S, _, _ = nk.greedy_padded(P_full, nk.B, weights=wts)          # the intact library's suite, kept fixed
                for readout in ("action", "score"):
                    t = nk.predict(D, S, D.test, reduced, regime, readout)
                    c = nk.predict(D, S, cal_roster, reduced, regime, readout)
                    tau, _ = (nk.calibrate_paper(c) if len(cal_roster) >= nk.MIN_ACCEPTED else (None, []))
                    status = "ok" if tau is not None else ("insufficient_calibration_roster" if len(cal_roster) < nk.MIN_ACCEPTED else "abstain_all_no_feasible_cutoff")
                    tf = t[t.agent.isin(members_test)]
                    sel = nk.selective(tf, tau)
                    p = prim[(prim.domain == dom) & (prim.regime == regime) & (prim.fold == f"broad:{f}") & (prim.selector == method) & (prim.readout == readout)]
                    ex = p[p.condition == "excluded"].iloc[0]; it = p[p.condition == "intact"].iloc[0]
                    rows.append(dict(domain=dom, regime=regime, fold=f"broad:{f}", selector=method, readout=readout, variant="fixed_suite_removal",
                                     library_size=len(reduced), calibration_n=len(cal_roster), n_test_family=len(tf),
                                     mae_family_fixed_suite=nk.mae(tf), mae_family_reselected=float(ex.mae_family), mae_family_intact=float(it.mae_family),
                                     median_novelty_family_fixed_suite=float(tf.nov.median()), median_novelty_family_reselected=float(ex.median_novelty_family),
                                     exact_match_fraction_family_fixed_suite=float((tf.nov == 0).mean()),
                                     calibration_status=status, tau=tau, accepted_family=sel["accepted"], coverage_family=sel["coverage"],
                                     accepted_mae_family=sel["accepted_mae"], accepted_err_gt_005_family=sel["accepted_err_gt_005"],
                                     mae_full_test_pool_fixed_suite=nk.mae(t), suite="|".join(S)))
        print(dom, regime, "done", flush=True)
out = pd.DataFrame(rows)
out.to_csv(OUT / "family_exclusion_fixed_suite.csv", index=False)
pd.set_option("display.width", 250)
print(out[(out.readout == "action")][["domain", "regime", "fold", "selector", "n_test_family", "mae_family_intact", "mae_family_reselected", "mae_family_fixed_suite",
                                      "median_novelty_family_reselected", "median_novelty_family_fixed_suite", "calibration_status", "accepted_family", "accepted_mae_family"]].round(4).to_string(index=False))
