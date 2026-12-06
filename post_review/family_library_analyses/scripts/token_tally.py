#!/usr/bin/env python3
"""Token totals per provider and model across all fresh lanes, with an approximate list-price cost."""
import json, sys, glob
from pathlib import Path
import pandas as pd
ROOT = Path(sys.argv[1])
rows = []
for f in glob.glob(str(ROOT / "results/n3_fresh/cache_tier*.jsonl")):
    if "mock" in f: continue
    for l in open(f):
        r = json.loads(l)
        if r.get("mock"): continue
        tr = json.loads(r["transcript"])
        for a in tr:
            rows.append(dict(backend=r["backend"], model=r["model_pinned"], lane=r["lane"], prompt=int(a.get("prompt_tokens") or 0), completion=int(a.get("completion_tokens") or 0)))
d = pd.DataFrame(rows)
# approximate USD per million tokens (list prices as known in 2026; verify against the provider's usage page)
price = {"gpt-4.1-2025-04-14": (2.0, 8.0), "gpt-4o-2024-08-06": (2.5, 10.0), "gpt-4o-mini-2024-07-18": (0.15, 0.6),
         "claude-haiku-4-5-20251001": (1.0, 5.0), "claude-sonnet-4-5-20250929": (3.0, 15.0), "claude-opus-4-5-20251101": (5.0, 25.0),
         "grok-4.20-0309-non-reasoning": (3.0, 15.0), "grok-4.20-0309-reasoning": (3.0, 15.0)}
g = d.groupby(["backend", "model"]).agg(calls=("prompt", "size"), prompt_tokens=("prompt", "sum"), completion_tokens=("completion", "sum")).reset_index()
g["approx_usd"] = [round(p * price[m][0] / 1e6 + c * price[m][1] / 1e6, 2) for m, p, c in zip(g.model, g.prompt_tokens, g.completion_tokens)]
pd.set_option("display.width", 200)
print(g.to_string(index=False))
print(g.groupby("backend")[["calls", "prompt_tokens", "completion_tokens", "approx_usd"]].sum().to_string())
g.to_csv(ROOT / "results/n3_fresh/analysis/token_tally.csv", index=False)
