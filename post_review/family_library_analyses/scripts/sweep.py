import sys, pathlib; sys.path.insert(0, sys.argv[1]+'/scripts')
import rebuttal_analyses as R, pandas as pd
R.ROOT=pathlib.Path(sys.argv[1]); R.CORE=R.ROOT/'data/01_core_matrices_seed2099/core_matrices'; R.MAIN=R.ROOT/'data/02_main_results_seed2099'; R.ROB=R.ROOT/'data/03_robustness_seed2099'; R.BANK=R.ROOT/'data/seed_2099_cfg_8f11d6007bac/seed_2099_cfg_8f11d6007bac'
print("=== Regime sweep: when does deployment weighting change the suite? (verifying supplement) ===")
rows=[]
for dom in ('subset','scheduling'):
    D=R.load(dom)
    for dist in ('action','regret'):
        Pm=R.pair_struct(D['A'],D['Am'],D['Rm'],dist); Ps=R.pair_struct(D['A'],D['As'],D['Rs'],dist)
        Sm16=R.greedy(Pm,16); Ss16=R.greedy(Ps,16)
        for B in (4,8,16):
            Sm,Ss=Sm16[:B],Ss16[:B]
            pen_shift = R.residual(Ps,Sm)/R.residual(Ps,Ss)   # select matched, judge shifted
            pen_match = R.residual(Pm,Ss)/R.residual(Pm,Sm)   # select shifted, judge matched
            jac=len(set(Sm)&set(Ss))/len(set(Sm)|set(Ss))
            std=set(D['menus'][D['menus'].candidate_condition=='standard'].menu_id)
            rows.append(dict(domain=dom,dist=dist,B=B,identical=(set(Sm)==set(Ss)),jaccard=round(jac,2),
                             pen_shift_target=round(pen_shift,2),pen_match_target=round(pen_match,2),
                             stress_in_matched_suite=sum(m not in std for m in Sm), stress_in_shifted_suite=sum(m not in std for m in Ss)))
df=pd.DataFrame(rows); print(df.to_string(index=False))
df.to_csv(R.ROOT/'results/regime_sweep.csv',index=False)
