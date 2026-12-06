#!/usr/bin/env python3
"""J0-style freeze for Nicholas's evaluator: reproduce official suites, official per-agent
predictions, the paper's represented-family MAEs for both readouts, the thresholds, and the
population counts, before any packet analysis runs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd, numpy as np
import nk

ROOT = Path(sys.argv[1]); out = []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    counts = D.reg.groupby(["split", "broad_family"]).size().unstack(0).fillna(0).astype(int)
    print(f"\n=== {dom}: counts by broad family ===\n{counts}")
    print(f"  reference {len(D.refs)}  calibration {len(D.cal)}  test {len(D.test)} (represented {len(D.test_rep)}, outside {len(D.test_out)})")
    for regime in ("matched", "shifted"):
        P = nk.pair_struct(D, regime, D.refs)
        for method, wts in (("rulereveal_direct", None), ("unweighted_disagreement", "unweighted")):
            S = nk.greedy(P, nk.B, weights=wts); off = nk.official_suite(D, regime, method)
            print(f"  {regime:8s} {method:24s} greedy reproduces official suite: {S == off}")
            out.append(dict(domain=dom, regime=regime, method=method, reproduced=S == off, suite="|".join(S)))
    # official predictions, matched/action, RuleReveal
    S = nk.official_suite(D, "matched", "rulereveal_direct")
    offp = pd.read_csv(D.MAIN / f"{dom}__matched_deployment__action__graded/test/test_predictions.csv")
    t = nk.predict(D, S, D.test, D.refs, "matched", "action")
    col = [c for c in offp.columns if "pred" in c.lower()][0]
    m = offp.set_index(offp.columns[0])[col].reindex(t.agent)
    print(f"  official per-agent predictions reproduced, max dev = {np.abs(m.to_numpy() - t.pred.to_numpy()).max():.1e}")
    rep = t[t.agent.isin(D.test_rep)]
    ts = nk.predict(D, S, D.test, D.refs, "matched", "score"); reps = ts[ts.agent.isin(D.test_rep)]
    print(f"  represented-family MAE: action {nk.mae(rep):.5f}  score {nk.mae(reps):.5f}  (paper: .0025/.0012 action, .0027/.0011 score)")
    print(f"  all-test MAE: action {nk.mae(t):.5f}  score {nk.mae(ts):.5f}")
    c = nk.predict(D, S, D.cal, D.refs, "matched", "action")
    tau_p, feas = nk.calibrate_paper(c); tau_c, rows = nk.calibrate_code(c)
    print(f"  tau* paper rule {tau_p}  code rule {tau_c}  (paper: {'0.375' if dom=='subset' else '0.25'}); feasible observed cutoffs {feas}")
    sel = nk.selective(t, tau_p)
    print(f"  test accepted {sel['accepted']}/{sel['n']}  accepted MAE {sel['accepted_mae']:.4f} (paper: 58/60 .0039; 56/61 .0011)")
    print(f"  diagnostics: {nk.diagnostics(nk.pair_struct(D, 'matched', D.refs), S)}")
pd.DataFrame(out).to_csv(ROOT / "results/n_validate_suites.csv", index=False)
