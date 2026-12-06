"""Checks of the supplement's LLM sentences (S pp.4-5) that depend on the invalid-response convention or that
changed between supplement versions, each in the historical lane and under the stated rule (fallback and
over-capacity repairs INVALID with regret one). July collection only, case-study suite (subset/matched/action B=8).
usage: python3 -I n3_supplement_llm_checks.py <root>     writes <root>/results/n3_invalid/supplement_llm_checks.csv"""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nk  # noqa: E402
import llm_repeat_runner as R  # noqa: E402
from oracle_bank import SubsetOracle  # noqa: E402

reg = R.registry(); final = set(reg[reg.status == "final"].agent_id)
prov = dict(zip(reg.agent_id, reg.provider)); persona = dict(zip(reg.agent_id, reg.persona))
rows = []
for f in glob.glob(str(ROOT / "llmzip/04_llm_raw_cache/llm_runs_2099_staged/*.jsonl")):
    for line in open(f):
        r = json.loads(line); fl = r.get("flags") or []
        rows.append(dict(agent_id=f"LLM-{r['model_pinned']}-{r['persona']}", bank=r["bank"], menu_id=r["menu_id"], action=r["action"],
                         invalid=any(x.startswith(("fallback", "cap_drop")) for x in fl)))
j = pd.DataFrame(rows).drop_duplicates(["agent_id", "bank", "menu_id"], keep="last")
D = nk.Data(ROOT, "subset")
S = R.SUITES["case_study_matched_action"]
refm = D.Rm.loc[D.refs].mean(axis=1)
libmean = float(refm.mean())
om = SubsetOracle(ROOT / "data" / R.RUN_ID / R.RUN_ID / "matched_deployment" / "subset")
out = []
for a, g in j.groupby("agent_id"):
    c = g[g.bank == "candidate"].set_index("menu_id")
    if not set(S) <= set(c.index):
        continue
    for lane in ("historical", "invalid"):
        sig = c.action.reindex(S)
        if lane == "invalid":
            sig = sig.where(~c.invalid.reindex(S), "INVALID")
        ham = (D.A.loc[D.refs, S] != sig.values).sum(axis=1)
        mn = int(ham.min()); near = list(ham.index[ham == mn])
        m = g[g.bank == "matched"]
        tr = np.nan
        if len(m) >= 250:
            rr = np.array([om.regret(x, y) for x, y in zip(m.menu_id, m.action)])
            tr = float(np.where(m.invalid.to_numpy(), 1.0, rr).mean()) if lane == "invalid" else float(rr.mean())
        pred = float(refm.loc[near].mean())
        out.append(dict(agent_id=a, provider=prov.get(a), persona=persona.get(a), analyzed=a in final, lane=lane, n_candidate=len(c),
                        n_matched=len(m), novelty=mn, pred=pred, matched_regret=tr,
                        nn_err=abs(pred - tr) if not np.isnan(tr) else np.nan, libmean_err=abs(libmean - tr) if not np.isnan(tr) else np.nan))
o = pd.DataFrame(out)
o.to_csv(ROOT / "results/n3_invalid/supplement_llm_checks.csv", index=False)
for lane in ("historical", "invalid"):
    q = o[o.lane == lane]
    fin, add = q[q.analyzed], q[(q.provider == "Anthropic") & ~q.analyzed]
    three = add[add.n_matched >= 250]
    print(f"[{lane}] analyzed Anthropic novelty {sorted(fin[fin.provider == 'Anthropic'].novelty)}; seven additional Anthropic novelty {sorted(add.novelty)}")
    print(f"[{lane}] three additional with matched targets: mean regret {three.matched_regret.mean():.4f}, nearest-signature error {three.nn_err.mean():.4f}, library-mean error {three.libmean_err.mean():.4f}, novelty {sorted(three.novelty)}")
    print(f"[{lane}] 19 analyzed: mean matched regret {fin.matched_regret.mean():.4f}; acceptance at q=.375/.5/.625/.75: "
          + ", ".join(f"{int((fin.novelty <= k).sum())} (MAE {fin[fin.novelty <= k].nn_err.mean():.4f})" for k in (3, 4, 5, 6)))
