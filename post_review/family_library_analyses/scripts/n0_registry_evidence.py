#!/usr/bin/env python3
"""N0: family registry (original labels preserved, broad mechanism family added, fold eligibility).
Outputs: results/n0/family_registry.csv, fold_eligibility.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import nk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/n0"; OUT.mkdir(parents=True, exist_ok=True)
core = ROOT / "data/01_core_matrices_seed2099/core_matrices"
reg = nk.fix_registry(pd.read_csv(core / "agent_registry.csv"))   # four subset held-out labels corrected, see nk.fix_registry
reg["broad_family"] = reg.architecture.map(nk.BROAD)
reg["outside_family_original"] = ~reg.represented_family.astype(bool)
reg = reg.rename(columns={"family": "original_family", "objective_or_training_regime": "training_mechanism", "seed": "seed_or_variant"})
reg.to_csv(OUT / "family_registry.csv", index=False)
elig = []
for dom in ("subset", "scheduling"):
    x = reg[reg.domain == dom]
    for f in ("linear_utility", "latent_threshold", "learned_mlp"):
        nref = int(((x.split == "reference") & (x.broad_family == f)).sum())
        ncal = int(((x.split == "calibration") & (x.broad_family == f)).sum())
        ntest = int(((x.split == "test") & (x.broad_family == f)).sum())
        cal_left = int((x.split == "calibration").sum()) - ncal
        status = "evaluable" if ntest > 0 else "unavailable (no independent test agent)"
        if ntest > 0 and cal_left < nk.MIN_ACCEPTED: status += "; calibration roster below minimum 10 after removal, selective result infeasible"
        if ntest == 1: status += "; exploratory (one test agent)"
        elig.append(dict(domain=dom, broad_family=f, reference=nref, calibration=ncal, test=ntest, calibration_remaining=cal_left, status=status))
pd.DataFrame(elig).to_csv(OUT / "fold_eligibility.csv", index=False)
print(pd.DataFrame(elig).to_string(index=False))
