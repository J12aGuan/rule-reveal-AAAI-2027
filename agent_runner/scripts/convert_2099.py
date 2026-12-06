#!/usr/bin/env python3
"""Stage 2099 LLM caches for conversion: merge part files per cell, dedupe by
(bank, menu_id) last-wins with conflict reporting, and write the per-cell flags
accounting (the separate parse/infeasible/fallback counts the paper reports).
With --convert, runs the forked converter on the staged cache."""
import sys, json, glob, collections, subprocess
from pathlib import Path
C = Path("/mnt/user-data/outputs/llm_runs_2099")
S = Path("/mnt/user-data/outputs/llm_runs_2099_staged")
S.mkdir(exist_ok=True)
cells = collections.defaultdict(dict)  # cell -> (bank, menu) -> record
conflicts = collections.Counter()
for f in sorted(glob.glob(str(C / "*_full*.jsonl"))):
    cell = Path(f).name.split("_full")[0]
    for line in open(f):
        r = json.loads(line)
        k = (r["bank"], r["menu_id"])
        if k in cells[cell] and cells[cell][k]["action"] != r["action"]:
            conflicts[cell] += 1
        cells[cell][k] = r
acct = []
for cell, recs in sorted(cells.items()):
    with open(S / f"{cell}.jsonl", "w") as out:
        for r in recs.values():
            out.write(json.dumps(r) + "\n")
    fl = collections.Counter()
    for r in recs.values():
        for x in (r.get("flags") or []):
            fl[x.split(":")[0]] += 1
        if r["action"].endswith("EMPTY"): fl["empty_action"] += 1
    acct.append(dict(cell=cell, n=len(recs), complete=len(recs) >= 1000,
                     dup_conflicts=conflicts[cell], **dict(fl)))
import csv
keys = sorted({k for a in acct for k in a})
with open(S / "flags_accounting.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(acct)
comp = sum(a["complete"] for a in acct)
print(f"staged {len(acct)} cells | complete {comp} | dup conflicts total {sum(conflicts.values())}")
for a in acct:
    extras = {k: v for k, v in a.items() if k not in ("cell", "n", "complete", "dup_conflicts")}
    print(f"  {'OK ' if a['complete'] else '...'} {a['n']:4d} {a['cell']}"
          f"  conflicts={a['dup_conflicts']} {extras}")
if "--convert" in sys.argv:
    subprocess.run([sys.executable, str(Path(__file__).parent / "convert_2099_core.py")], check=True)
