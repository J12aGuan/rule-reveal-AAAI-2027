#!/usr/bin/env python3
"""Thorough verification of the converted 2099 LLM matrices, plus the
per-agent summary with both as-converted and primary-rule regret means."""
import json, glob, collections
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path("/mnt/user-data/outputs/matrices_2099/seed_2099_cfg_8f11d6007bac/llm")
MS = Path("/mnt/user-data/outputs/menu_bank_2099_frozen/seed_2099_cfg_8f11d6007bac")
STG = Path("/mnt/user-data/outputs/llm_runs_2099_staged")
ok = True
def chk(name, cond, detail=""):
    global ok; ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")

banks = {"candidate": (500, "candidate"), "matched_deployment": (250, "matched_deployment"),
         "shifted_deployment": (250, "shifted_deployment")}
A = {}
for bank, (n_expect, msdir) in banks.items():
    d = OUT / "subset" / bank
    a = pd.read_csv(d / "actions.csv").set_index("agent_id")
    rn = pd.read_csv(d / "regret.csv").set_index("agent_id")
    rw = pd.read_csv(d / "raw_regret.csv").set_index("agent_id")
    A[bank] = (a, rn, rw)
    chk(f"{bank} shape", a.shape[1] == n_expect and a.shape == rn.shape == rw.shape,
        f"{a.shape[0]} agents x {a.shape[1]} menus")
    chk(f"{bank} no missing cells", int(a.isna().sum().sum()) == 0)
    ms = pd.read_csv(MS / msdir / "subset" / "menu_summary.csv").set_index("menu_id")
    cols = [c for c in rn.columns if c in ms.index]
    chk(f"{bank} menu ids in frozen bank", len(cols) == rn.shape[1])
    rng = (ms.loc[cols, "best_feasible_utility"] - ms.loc[cols, "worst_feasible_utility"]).to_numpy()[None, :]
    err = float(np.nanmax(np.abs(rn[cols].to_numpy(float) - rw[cols].to_numpy(float) / rng)))
    chk(f"{bank} normalization reconciles", err < 1e-4, f"max err {err:.1e}")
    bad = int((rw[cols].to_numpy(float) > rng + 1e-4).sum() + (rw[cols].to_numpy(float) < -1e-4).sum())
    chk(f"{bank} raw regret within bounds", bad == 0, f"violations {bad}")
reg = pd.read_csv(OUT.parent / "registry_llm_subset.csv")
agents = list(A["candidate"][0].index)
chk("registry rows match agents", set(reg.agent_id) == set(agents), f"{len(reg)} rows")
PINNED = {"gpt-4o-2024-08-06", "gpt-4o-mini-2024-07-18", "gpt-4.1-2025-04-14",
          "claude-sonnet-4-5-20250929", "claude-haiku-4-5-20251001", "claude-opus-4-5-20251101",
          "grok-4.20-0309-non-reasoning", "grok-4.20-0309-reasoning"}
fams = sorted(reg.agent_family.unique())
chk("every family is a pinned identifier", set(fams) <= PINNED, f"{len(fams)} families")
chk("at least six model families", len(fams) >= 6, fams)
chk("cal/test both present", set(reg.track_a_split) == {"calibration", "test"},
    dict(reg.track_a_split.value_counts()))
r0 = json.loads(open(next(iter(glob.glob(str(STG / "*.jsonl"))))).readline())
chk("records stamped with 2099 run id", r0.get("run_id") == "seed_2099_cfg_8f11d6007bac", r0.get("run_id"))
flags = collections.defaultdict(lambda: collections.Counter())
nrec = collections.Counter()
for f in glob.glob(str(STG / "*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        ag = "LLM-" + __import__("re").sub(r"[^A-Za-z0-9.]+", "-", r["model_pinned"]) + "-" + r["persona"]
        nrec[ag] += 1
        for x in (r.get("flags") or []):
            flags[ag][x.split(":")[0]] += 1
rows = []
for ag in agents:
    fb = flags[ag].get("fallback", 0) + flags[ag].get("unparseable", 0)
    rep = flags[ag].get("cap_drop", 0) + flags[ag].get("dropped", 0)
    summ = {}
    for bank in ("matched_deployment", "shifted_deployment"):
        rn = A[bank][1]
        summ[bank[:4] + "_regret_asconv"] = round(float(rn.loc[ag].mean()), 4)
        stg_flagged = set()
        short = "matched" if bank.startswith("matched") else "shifted"
        for f in glob.glob(str(STG / "*.jsonl")):
            for line in open(f):
                r = json.loads(line)
                a2 = "LLM-" + __import__("re").sub(r"[^A-Za-z0-9.]+", "-", r["model_pinned"]) + "-" + r["persona"]
                if a2 == ag and r["bank"] == short and any(
                        x.split(":")[0] in ("fallback", "unparseable") for x in (r.get("flags") or [])):
                    stg_flagged.add(r["menu_id"])
        v = rn.loc[ag].copy()
        v[list(stg_flagged & set(v.index))] = 1.0
        summ[bank[:4] + "_regret_primary"] = round(float(v.mean()), 4)
    rows.append(dict(agent_id=ag, n_records=nrec[ag],
                     fallback_or_unparseable=fb, repaired=rep, **summ))
pd.DataFrame(rows).to_csv(OUT.parent / "llm_agent_summary.csv", index=False)
print(f"\nper-agent summary written ({len(rows)} agents): llm_agent_summary.csv")
print("OVERALL:", "ALL CHECKS PASS" if ok else "FAILURES ABOVE")
