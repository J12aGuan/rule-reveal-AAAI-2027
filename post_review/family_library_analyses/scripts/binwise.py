#!/usr/bin/env python3
"""Sensitivity to the calibration rule: pooled-MAE tolerance (the paper's rule)
versus a bin-wise rule that requires accepted MAE <= tol at EVERY accepted novelty level.

Checks (1) on the full library: does the bin-wise rule change tau*, test abstention and accepted MAE?
       (2) under leave-one-family-out with recalibration: does the bin-wise rule flag the removed family?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import rebuttal_analyses as R

ROOT = Path(sys.argv[1]); B = R.B; TOL = 0.05

def cal_pooled(c):
    obs = sorted(c.nov.unique())
    feas = [x for x in obs if (c.nov <= x).sum() >= 10 and c[c.nov <= x].err.mean() <= TOL]
    return max(feas) / B if feas else None

def cal_binwise(c):
    obs = sorted(c.nov.unique())
    feas = []
    for x in obs:
        acc = c[c.nov <= x]
        if len(acc) < 10: continue
        if all(acc[acc.nov == u].err.mean() <= TOL for u in sorted(acc.nov.unique())):
            feas.append(x)
    return max(feas) / B if feas else None

def apply(t, tau):
    if tau is None: return t.iloc[0:0], t
    return t[t.nov_norm <= tau], t[t.nov_norm > tau]

for dom in ("subset", "scheduling"):
    D = R.load(dom); fam = D["family"]; refs_all = list(D["A"].index)
    S = R.official_suites(dom)["rulereveal_direct"]
    c = R.predict(D, S, D["cal"]); t = R.predict(D, S, D["test"])
    print(f"\n=== {dom}: full library, calibration rule comparison (tol {TOL}) ===")
    for name, rule in (("pooled (paper)", cal_pooled), ("bin-wise", cal_binwise)):
        tau = rule(c); acc, ab = apply(t, tau)
        print(f"  {name:16s} tau*={tau}  test abstained {len(ab)}/{len(t)}  accepted MAE={R.mae(acc):.5f}  abstained MAE={R.mae(ab):.5f}")
    print(f"  calibration bins (novelty: n, MAE): " + ", ".join(f"{int(u)}: {int((c.nov==u).sum())}, {c[c.nov==u].err.mean():.4f}" for u in sorted(c.nov.unique())))

    print(f"\n=== {dom}: leave-one-family-out, recalibrated with each rule ===")
    rows = []
    for f in sorted({fam[a] for a in refs_all}):
        refs = [a for a in refs_all if fam[a] != f]
        held = [a for a in D["test"] if fam[a] == f]
        if not held: continue
        P = R.pair_struct(D["A"], D["Am"], D["Rm"], "action", refs); S2 = R.greedy(P, B)
        c2 = R.predict(D, S2, D["cal"], refs=refs); t2 = R.predict(D, S2, D["test"], refs=refs)
        tf = t2[t2.agent.isin(held)]; to = t2[~t2.agent.isin(held)]
        r = dict(family=f, n=len(held), mae_family=R.mae(tf))
        for name, rule in (("pooled", cal_pooled), ("binwise", cal_binwise)):
            tau = rule(c2); acc, ab = apply(tf, tau); acco, abo = apply(to, tau)
            r[f"tau_{name}"] = tau; r[f"abst_{name}"] = f"{len(ab)}/{len(held)}"
            r[f"accMAE_{name}"] = R.mae(acc); r[f"other_abst_{name}"] = f"{len(abo)}/{len(to)}"
        rows.append(r)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    for name in ("pooled", "binwise"):
        tot = df.n.sum(); ab = sum(int(s.split("/")[0]) for s in df[f"abst_{name}"])
        print(f"  {name}: removed-family test agents abstained {ab}/{tot}")
