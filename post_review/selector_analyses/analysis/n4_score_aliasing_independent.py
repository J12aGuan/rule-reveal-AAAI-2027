"""Independent N4 score-alias frequencies (internal class A).

Fixed original test roster, official B8 RuleReveal/unweighted suites from the
J1 run, canonical-scorer candidate regrets, observed deployment regrets.
Counts unordered pairs whose aggregate suite regret (or mean per-menu regret
distance) differs by at most c, and among them those with deployment mean
regret gap > d and candidate-bank action disagreement > .10 (held-out
deployment actions are not shipped).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "supplementary" / "benchmark_pipeline" / "src"))
from input_export import load_inputs
from run_work_packet import write_csv

inputs = load_inputs(ROOT / "supplementary", ROOT / "cache" / "export")
suites = pd.read_csv(ROOT / "results/rebuttal_20261027/suites.csv")
rows = []
for domain, data in inputs.items():
    ids = data.test_ids
    actions = data.candidate_actions.loc[ids].to_numpy()
    iu = np.triu_indices(len(ids), 1)
    disagreement = (actions[iu[0]] != actions[iu[1]]).mean(1)
    for regime in ("matched", "shifted"):
        target = data.targets[f"{regime}_deployment"]
        deploy = target.regrets.loc[ids].mean(1).to_numpy()
        gap = np.abs(deploy[iu[0]] - deploy[iu[1]])
        for method, label in (("rulereveal", "rulereveal_direct"), ("unweighted_disagreement", "unweighted_disagreement")):
            menus = json.loads(suites[(suites.domain == domain) & (suites.target == f"{regime}_deployment") & (suites.budget == 8) & (suites.method == method)].iloc[0].selected_menu_ids)
            bench = data.candidate_regrets.loc[ids, menus].to_numpy(float)
            score_gap = np.abs(bench.mean(1)[iu[0]] - bench.mean(1)[iu[1]])
            vector_gap = np.abs(bench[iu[0]] - bench[iu[1]]).mean(1)
            for c in (0.005, 0.01, 0.02):
                for kind, near in (("aggregate_score", score_gap <= c), ("regret_vector_distance", vector_gap <= c)):
                    rows.append({"domain": domain, "regime": regime, "selector": label, "nearness": kind, "c": c,
                                 "all_pairs": len(gap), "eligible_pairs": int(near.sum()),
                                 "deploy_gap_gt_0.05": int((near & (gap > .05)).sum()), "deploy_gap_gt_0.1": int((near & (gap > .10)).sum()),
                                 "candidate_action_disagreement_gt_0.10": int((near & (disagreement > .10)).sum())})
out = ROOT / "results/nicholas_verification"; out.mkdir(parents=True, exist_ok=True)
write_csv(pd.DataFrame(rows), out / "n4_score_aliasing_independent.csv")
