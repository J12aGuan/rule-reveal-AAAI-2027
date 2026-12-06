#!/usr/bin/env python3
"""Two more frozen-data computations.

(a) Leave-one-family-out with the calibration rule RE-RUN on the reduced library
    (the paper's procedure: tau* = largest observed calibration novelty with >=10 accepted
    and accepted MAE <= 0.05). Does the rule itself lower tau* when a family is missing,
    and how many removed-family test agents does it then abstain?

(b) In-library frequency of the motivating phenomenon: among reference-agent pairs
    with near-equal mean regret under matched deployment, how many differ materially in
    mean regret under shifted deployment, and how many have different action signatures
    on the official B=8 suite?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import rebuttal_analyses as R

ROOT = Path(sys.argv[1]); B = R.B; TOL = 0.05

def calibrate(c):
    obs = sorted(c.nov.unique())
    feas = [x for x in obs if (c.nov <= x).sum() >= 10 and c[c.nov <= x].err.mean() <= TOL]
    return max(feas) / B if feas else None

for dom in ("subset", "scheduling"):
    D = R.load(dom); fam = D["family"]; refs_all = list(D["A"].index)
    print(f"\n=== (a) {dom}: leave-one-family-out with tau* recalibrated on the reduced library ===")
    rows = []
    for f in sorted({fam[a] for a in refs_all}):
        refs = [a for a in refs_all if fam[a] != f]
        held = [a for a in D["test"] if fam[a] == f]
        if not held: continue
        P = R.pair_struct(D["A"], D["Am"], D["Rm"], "action", refs)
        S = R.greedy(P, B)
        c = R.predict(D, S, D["cal"], refs=refs)           # calibration split, reduced library
        tau = calibrate(c)
        t = R.predict(D, S, D["test"], refs=refs); tf = t[t.agent.isin(held)]
        cal_fam = c[c.agent.isin([a for a in D["cal"] if fam[a] == f])]
        if tau is None:
            ab = tf; acc = tf.iloc[0:0]
        else:
            ab = tf[tf.nov_norm > tau]; acc = tf[tf.nov_norm <= tau]
        rows.append(dict(family=f, n_test=len(held), n_cal_of_family=len(cal_fam),
                         tau_full=R.REPORTED_TAU[dom], tau_recal=tau,
                         mae_family=R.mae(tf), abstained=f"{len(ab)}/{len(held)}",
                         mae_accepted=R.mae(acc), max_err_accepted=float(acc.err.max()) if len(acc) else float("nan")))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    tot = df.n_test.sum(); ab = sum(int(s.split("/")[0]) for s in df.abstained)
    print(f"  removed-family test agents abstained with recalibrated tau*: {ab}/{tot}")

    print(f"\n=== (b) {dom}: how often near-equal matched scores hide different shifted deployment regret (reference library) ===")
    rm = D["Rm"].mean(1); rs = D["Rs"].mean(1)
    S = R.official_suites(dom)["rulereveal_direct"]
    sig = D["A"][S]
    L = len(rm); iu = np.triu_indices(L, 1)
    dm = np.abs(rm.to_numpy()[iu[0]] - rm.to_numpy()[iu[1]])
    ds = np.abs(rs.to_numpy()[iu[0]] - rs.to_numpy()[iu[1]])
    same_sig = (sig.to_numpy()[iu[0]] == sig.to_numpy()[iu[1]]).all(1)
    print(f"  pairs: {len(dm)}; matched mean-regret range {rm.min():.3f} to {rm.max():.3f}; shifted {rs.min():.3f} to {rs.max():.3f}")
    for eq in (0.005, 0.01, 0.02):
        near = dm <= eq
        for gap in (0.02, 0.05, 0.10):
            print(f"  |matched score diff|<={eq}: {near.sum():5d} pairs; of these, shifted regret differs by >{gap}: {(near & (ds > gap)).sum():5d} ({100*(near & (ds > gap)).mean()/max(near.mean(),1e-9):.0f}%)"
                  f"; separated by the 8-menu suite: {(near & (ds > gap) & ~same_sig).sum()}")
    # and the reverse: action-equivalent pairs on the suite that differ in deployment
    print(f"  pairs sharing a signature on the B=8 suite: {same_sig.sum()}; max shifted-regret gap among them {ds[same_sig].max() if same_sig.any() else 0:.4f}; max matched gap {dm[same_sig].max() if same_sig.any() else 0:.4f}")
