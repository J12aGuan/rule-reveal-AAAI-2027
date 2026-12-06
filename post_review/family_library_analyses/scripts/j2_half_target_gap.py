#!/usr/bin/env python3
"""How far apart a reference agent's two half-bank targets are under the J2 template split (canonical split 0
and the mean over 100 splits): mean over references of |mean regret on half A - mean regret on half B|."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk, jk
ROOT = Path(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 100
rows = []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    for r in range(K):
        h = jk.template_halves(D, task="J2", replicate=r)
        for regime in ("matched", "shifted"):
            _, Rdep, _ = D.dep(regime)
            mA, mB = h[regime]
            R = Rdep.loc[D.refs]
            gap = (R[list(mA)].mean(1) - R[list(mB)].mean(1)).abs()
            rows.append(dict(domain=dom, regime=regime, split=r, half_size=len(mA), mean_abs_gap=float(gap.mean())))
df = pd.DataFrame(rows)
out = df.groupby(["domain", "regime"]).agg(half_size=("half_size", "first"), split0=("mean_abs_gap", lambda s: float(s.iloc[0])), mean_over_splits=("mean_abs_gap", "mean")).reset_index()
out.to_csv(ROOT / "results/j2_multi/half_target_gap.csv", index=False)
print(out.to_string(index=False))
