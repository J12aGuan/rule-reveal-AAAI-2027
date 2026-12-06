#!/usr/bin/env python3
"""Build the core agent library and export its matrices on the FROZEN 2099 bank.

Repoints the production exporter at seed_2099_cfg_8f11d6007bac and corrects the
empty-action sentinel from the retired 'none' spelling to the generator's own
'EMPTY', so the core agents agree with the deployed-algorithm and language-model
populations. Everything else in the export path is unchanged.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, "/tmp/integ")
sys.path.insert(0, "/tmp/integ/scripts")

BANK = "/mnt/user-data/outputs/menu_bank_2099_frozen/seed_2099_cfg_8f11d6007bac"
RUN_ID = "seed_2099_cfg_8f11d6007bac"

import run_n3
run_n3.ROOT = BANK

import pandas as pd
import core_export as EJ
EJ.RUN_ID = RUN_ID


def element_lookup(bank: str, domain: str):
    base = Path(BANK) / bank / domain
    if domain == "subset":
        t = pd.read_csv(base / "items.csv"); k, v = "item_index", "item_id"
    else:
        t = pd.read_csv(base / "jobs.csv"); k, v = "job_index", "job_id"
    return {m: dict(zip(g[k].astype(int), g[v])) for m, g in t.groupby("menu_id")}


def encode(action, lookup, domain):
    prefix = "subset" if domain == "subset" else "schedule"
    if not action:
        return f"{prefix}:EMPTY"          # generator sentinel, not 'none'
    ids = [lookup[i] for i in action]
    if domain == "subset":
        ids = sorted(ids)
    return f"{prefix}:" + "|".join(ids)


EJ.element_lookup = element_lookup
EJ.encode = encode

# The exporter passes a single n_menus to every bank, which truncates the
# deployment banks to the candidate size. The deployment banks are 1,000 menus
# each and the concentration bound is stated at n=1000, so size per bank here.
_BANK_N = {"candidate": 500, "matched_deployment": 1000, "shifted_deployment": 1000}
_load_full_orig = run_n3.load_full


def _load_full_sized(bank, domain, n=None):
    return _load_full_orig(bank, domain, _BANK_N.get(bank, n))


run_n3.load_full = _load_full_sized
EJ.load_full = _load_full_sized

if __name__ == "__main__":
    t0 = time.time()
    out = "/mnt/user-data/outputs/core_2099"
    EJ.run(out_root=out, n_menus=500)
    print(f"export finished in {time.time()-t0:.0f}s -> {out}/{RUN_ID}", flush=True)
    try:
        probs = EJ.validate(out)
        print("validator problems:", probs if probs else "none")
    except Exception as e:
        print("validator not run:", type(e).__name__, e)
