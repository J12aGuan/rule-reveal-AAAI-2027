#!/usr/bin/env python3
"""Post-process N2 proximity: add the min-over-tied kappa (the Proposition 6 quantity) beside the
tie-averaged distance to the chosen reference set, and extend audit_population_metrics.csv."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, nk
ROOT = Path(sys.argv[1])
prox = pd.read_csv(ROOT / "results/n2/nearest_deployment_distance.csv")
mins = {}
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    for regime in ("matched", "shifted"):
        _, Rdep, evR = D.dep(regime)
        for r in prox[(prox.domain == dom) & (prox.regime == regime)].itertuples():
            er = evR.loc[r.agent].to_numpy(np.float64)
            mins[r.Index] = min(float(np.abs(er - Rdep.loc[j].to_numpy(np.float64)).mean()) for j in r.nearest_signature_refs.split("|"))
prox["kappa_reg_min_over_tied"] = pd.Series(mins)
prox.to_csv(ROOT / "results/n2/nearest_deployment_distance.csv", index=False)
ap = pd.read_csv(ROOT / "results/n2/audit_population_metrics.csv"); ap = ap[ap.quantity != "kappa_reg_min_over_tied"]
rows = []
for (dom, regime), g in prox.groupby(["domain", "regime"]):
    s = g.kappa_reg_min_over_tied
    rows.append(dict(domain=dom, regime=regime, quantity="kappa_reg_min_over_tied", n=len(g), median=float(s.median()), p10=float(np.percentile(s, 10)), p90=float(np.percentile(s, 90)), max=float(s.max()), count_zero=int((s == 0).sum())))
pd.concat([ap, pd.DataFrame(rows)], ignore_index=True).to_csv(ROOT / "results/n2/audit_population_metrics.csv", index=False)
print(pd.read_csv(ROOT / "results/n2/audit_population_metrics.csv").to_string(index=False))
