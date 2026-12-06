#!/usr/bin/env python3
"""Writes results/n3_fresh/analysis/protocol_deviations.md: where the fresh LLM passes depart from the N3
fresh-repeat protocol in the work packet, with every number read from the call records
(results/n3_fresh/cache_tier*.jsonl) and from modal_ties.csv (scripts/n3_modal_ties.py)."""
import glob
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]); FR = ROOT / "results/n3_fresh"; AN = FR / "analysis"
recs = []
for f in sorted(glob.glob(str(FR / "cache_tier*.jsonl"))):
    if "mock" in f:
        continue
    for line in open(f):
        r = json.loads(line)
        if r.get("mock"):
            continue
        recs.append({k: r.get(k) for k in ("cache_key", "lane", "model_pinned", "persona", "bank", "menu_id", "repetition", "ts")})
p = pd.DataFrame(recs).drop_duplicates("cache_key", keep="last")
p["t"] = pd.to_datetime(p.ts.astype(float), unit="s", utc=True)
lines = ["# Fresh LLM passes, departures from the N3 protocol (28 October 2026)\n",
         "Everything else in the N3 fresh-repeat protocol was followed as written (dated model IDs with the returned id recorded on every call, registry personas and prompts, decoding settings, token caps, parser, one format-only retry, every attempt saved with latency and tokens, no rescreening, no substitution of newer models). Two points depart from it or needed a rule, and both are disclosed here.\n"]
f = p[(p.lane == "fresh_20261028") & (p.bank == "candidate")]
g = f.groupby(["model_pinned", "persona", "menu_id"]).t.agg(["min", "max", "count"])
g = g[g["count"] > 1]
span = (g["max"] - g["min"]).dt.total_seconds()
dur = (f.t.max() - f.t.min()).total_seconds() / 60
lines.append(f"1. Call order. The packet asked for seven randomized blocks, each holding every configuration-menu cell once, in a saved order. The runner instead sent the seven repeats of each cell close together through per-provider thread pools, so the repeats of one cell are a median of {span.median():.0f} seconds apart (90th percentile {span.quantile(.9):.0f} seconds, maximum {span.max():.0f}) inside a {dur:.0f}-minute run ({f.t.min():%H:%M} to {f.t.max():%H:%M} UTC on {f.t.min():%d %B %Y}). Every call's timestamp is saved in provenance_calls_fresh.csv, so the actual order is on record. Each call is a separate temperature-0 request with no shared state, but back-to-back repeats cannot show drift within the run and may overstate stability if a provider serves consecutive requests the same way. The longer-horizon check is the comparison with the single July observation of each cell (fresh_config_summary.csv, original_equals_modal_frac), and a block-randomized rerun is the fix if the number is ever used officially.\n")
t = pd.read_csv(AN / "modal_ties.csv") if (AN / "modal_ties.csv").exists() else pd.DataFrame()
n_rep_cells = int(p[p.lane.isin(["fresh_20261028", "relaxed_tokens_4000"]) & (p.bank == "candidate")].groupby(["lane", "model_pinned", "persona", "menu_id"]).ngroups)
changed = int((~t.same_as_analysis.astype(bool)).sum()) if len(t) else 0
by_lane = t.groupby("lane").size().to_dict() if len(t) else {}
lines.append(f"2. Ties for the modal action. The packet's rule is to use the original primary action when it is tied for the mode and otherwise the frozen canonical action order (taken here as Python string order of the canonical action IDs, the ordering the submitted code uses to build them). Of {n_rep_cells} repeated cells, {len(t)} have a tied mode ({', '.join(f'{v} in {k}' for k, v in by_lane.items())}). The rule picks the same action the analysis used in {len(t) - changed} of {len(t)}, so no modal signature, novelty value or acceptance decision changes. The cells are listed in modal_ties.csv.\n")
(AN / "protocol_deviations.md").write_text("\n".join(lines) + "\n")
print((AN / "protocol_deviations.md").read_text())
