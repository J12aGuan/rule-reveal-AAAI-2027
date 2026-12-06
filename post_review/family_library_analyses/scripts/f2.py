import sys, pathlib; sys.path.insert(0, sys.argv[1]+'/scripts')
import rebuttal_analyses as R, pandas as pd
R.ROOT=pathlib.Path(sys.argv[1]); R.CORE=R.ROOT/'data/01_core_matrices_seed2099/core_matrices'; R.MAIN=R.ROOT/'data/02_main_results_seed2099'; R.ROB=R.ROOT/'data/03_robustness_seed2099'; R.BANK=R.ROOT/'data/seed_2099_cfg_8f11d6007bac/seed_2099_cfg_8f11d6007bac'
print("=== F2: abstention vs threshold VALUE on held-out test agents ===")
for dom in ('subset','scheduling'):
    D=R.load(dom); S=R.official_suites(dom)['rulereveal_direct']; t=R.predict(D,S,D['test'])
    out=[]
    for tau in (0.0,0.125,0.25,0.375,0.5):
        acc=t[t.nov_norm<=tau]; ab=t[t.nov_norm>tau]; oacc=acc[acc.agent.isin(D['test_out'])]
        out.append(dict(tau=tau, abstained=f"{len(ab)}/{len(t)}", acc_mae=round(R.mae(acc),5),
                        abst_mae=(round(R.mae(ab),4) if len(ab) else None), outside_accepted=f"{len(oacc)}/{len(D['test_out'])}"))
    print(dom, "(reported tau* =", R.REPORTED_TAU[dom], ")"); print(pd.DataFrame(out).to_string(index=False))
