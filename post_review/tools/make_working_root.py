#!/usr/bin/env python3
"""Assemble the working root that the scripts in family_library_analyses/scripts and
llm_invalid_rule/scripts read.

usage: python3 -I post_review/tools/make_working_root.py <package root> <working root>

Run it after the parent package's store has been regenerated (REPRODUCIBILITY.md, sections 1
to 7). It only unpacks and copies; nothing inside the package is changed. The scripts are then
run as `python3 -I <script> <working root>` and write below <working root>/results/.

<working root>/
  data/<run id>/<run id>/...        the menu banks        (Seed/<run id>/seed_package.zip)
  data/01_core_matrices_seed2099/   Output bundle 01      (one folder per Output bundle found)
  data/02_main_results_seed2099/    Output bundle 02
  data/03_robustness_seed2099/      Output bundle 03
  data/04_llm_derived/              Generated_Input/<run id>/04_llm_derived.zip
  llmzip/04_llm_collection/         Collected_Input/<run id>/04_llm_collection.zip
  llmzip/04_llm_raw_cache/          Collected_Input/<run id>/04_llm_raw_cache.zip
  results/n3_fresh/cache_tier_from_provenance.jsonl
                                    the 28 October 2026 call records: one JSON object per row
                                    of post_review/llm_october_repeats/provenance_calls_fresh.csv
                                    (the runner's own cache files held the same 27 fields)
  scripts/                          a copy of family_library_analyses/scripts
"""
import json
import os
import shutil
import sys
import zipfile

import pandas as pd

RUN = "seed_2099_cfg_8f11d6007bac"


def unzip(src, dst):
    if not os.path.isfile(src):
        print("  missing, skipped:", src)
        return False
    os.makedirs(dst, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        z.extractall(dst)
        print("  %-62s -> %s (%d members)" % (os.path.relpath(src, PKG), os.path.relpath(dst, ROOT), len(z.namelist())))
    return True


PKG, ROOT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
store = os.path.join(PKG, "reference_artifacts")
os.makedirs(ROOT, exist_ok=True)

ok = unzip(os.path.join(store, "Seed", RUN, "seed_package.zip"), os.path.join(ROOT, "data", RUN))
out_dir = os.path.join(store, "Output", RUN)
bundles = sorted(f for f in os.listdir(out_dir) if f.endswith(".zip")) if os.path.isdir(out_dir) else []
for f in bundles:
    unzip(os.path.join(out_dir, f), os.path.join(ROOT, "data", f[:-4]))
ok = unzip(os.path.join(store, "Generated_Input", RUN, "04_llm_derived.zip"), os.path.join(ROOT, "data", "04_llm_derived")) and ok
for name in ("04_llm_collection", "04_llm_raw_cache"):
    ok = unzip(os.path.join(store, "Collected_Input", RUN, name + ".zip"), os.path.join(ROOT, "llmzip", name)) and ok
if not ok or not any(f.startswith("01_core_matrices") for f in bundles):
    print("The store is incomplete: regenerate it first (REPRODUCIBILITY.md, sections 1 to 7).")

# the October call records, in the line-per-call form the analysis scripts read
src = os.path.join(PKG, "post_review", "llm_october_repeats", "provenance_calls_fresh.csv")
dst = os.path.join(ROOT, "results", "n3_fresh", "cache_tier_from_provenance.jsonl")
os.makedirs(os.path.dirname(dst), exist_ok=True)
calls = pd.read_csv(src, low_memory=False)
with open(dst, "w", encoding="utf-8", newline="\n") as fh:
    for rec in calls.to_dict("records"):
        row = {}
        for key, value in rec.items():
            if isinstance(value, float) and value != value:
                row[key] = None
            elif hasattr(value, "item"):
                row[key] = value.item()
            else:
                row[key] = value
        fh.write(json.dumps(row) + "\n")
print("  %d call records -> %s" % (len(calls), os.path.relpath(dst, ROOT)))

scripts = os.path.join(ROOT, "scripts")
if os.path.isdir(scripts):
    shutil.rmtree(scripts)
shutil.copytree(os.path.join(PKG, "post_review", "family_library_analyses", "scripts"), scripts,
                ignore=shutil.ignore_patterns("__pycache__"))
print("  scripts/ copied; working root ready:", ROOT)
