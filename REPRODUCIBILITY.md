# RuleReveal — Reproduction Instructions

This file is the authoritative, copy-pasteable reproduction contract for
this package. Every command below was verified end-to-end from a clean
extraction of the package as submitted for review; the camera-ready release
leaves these commands, and every file they run, unchanged. Nothing here calls a language-model
API, needs a GPU, or reads anything outside the extracted package; the only
network access is the one-time dependency installation in §1.

**What this package ships and what you generate.** The ZIP contains source
code, configurations, tests, environment files, documentation, and the
non-regenerable preserved evidence (`reference_artifacts/Collected_Input/`
and the historical tie witness with its scientific-input binding). It ships
**no** pre-generated `Seed/`, `Generated_Input/`, or `Output/` — you
regenerate all three below. These directories are absent on first
extraction and appear as you run §3–§7:

```text
reference_artifacts/Seed/<run_id>/            created in §3
reference_artifacts/Generated_Input/<run_id>/ created in §5
reference_artifacts/Output/<run_id>/          created in §7
benchmark_pipeline/data/generated/            created in §3 (menu workspace)
benchmark_pipeline/results/, studies/         created in §7 (analysis caches)
agent_runner/_staging/                        created in §5 (producer scratch)
```

The paper's run id is `seed_2099_cfg_8f11d6007bac` (root seed 2099; the id
derives deterministically from the seed and the shipped generation
configs). Every store publish is no-overwrite: rerunning a step against an
identical stored artifact reports `reused`; different bytes into an
occupied slot are a conflict, never a silent replacement.

**Determinism, stated precisely.** Seed and Generated_Input *scientific
content* regenerates exactly from the documented inputs, and Output
*scientific values* (tables, matrices, result manifests, figure source
data) are deterministic under the pinned environment. Every member of the
core/deployed/llm-derived zips except their manifests is byte-identical
across independent rebuilds (`payload-identical` in
`EXPECTED_RESULTS.json`); Seed and tie-structure zips are `content-stable`
(embedded generation timestamps / upstream zip-level checksums may differ —
the scientific-input fingerprint is the comparison key); Output bundles
embed fresh study ids, wall-clock runtimes, and re-rendered figure rasters
on every build. The
three tie-sensitive paper ratios are NOT produced by the current default —
see §8 (bundle 07).

**Hardware/runtime.** Tested on an 8-core Apple-silicon laptop, 16 GB RAM,
macOS; any 64-bit macOS/Linux with CPython 3.12–3.14 (tested: 3.14.0)
should behave identically for scientific values. Disk: ~1 GB for the
environment plus ~150 MB of regenerated artifacts. Approximate times below
per step; the complete path is ~1.5–2 h of mostly unattended compute.

**Platform note (added for the camera-ready release).** "Identically" holds
for regret and everything computed from it. Exact ties between equally good
scheduling actions are not resolved identically on every CPU architecture:
on x86-64 the core-matrix payload checksum and the tie-structure checksum
differ from the values in `EXPECTED_RESULTS.json` (recorded on Apple
silicon), §6 ends with exit code 3, and bundle 07 declines the historical
witness. See "Platforms" under "Reproducing the paper" in `README.md` and
"Platform differences in exact ties" in `post_review/README.md`. Windows is
not supported natively; use WSL.

Two terminals are used: **Terminal A** (commands) and **Terminal B** (the
dashboard server, §6 onward). Both start at the extracted `RuleReveal/`
directory.

## 1. Environment (~3–5 min; network required once)

Terminal A, from the extracted `RuleReveal/` directory:

```bash
bash setup_env.sh
source .venv/bin/activate
```

`setup_env.sh` checks the Python version first (3.12–3.14; override the
interpreter with `PYTHON=python3.14 bash setup_env.sh`) and ends with the
exact expected line:

```text
environment ready: 3.14.0 2.3.5 2.3.3 1.16.3 1.9.0
```

(Python, numpy, pandas, scipy, scikit-learn versions — from
`requirements-lock.txt`. The pins reproduce the *tested package set*; they
do not claim to recreate any other machine's binary/BLAS build
byte-for-byte — see `DOCUMENTATION.md` §8.)

## 2. Verify the shipped package and preserved evidence (<1 min)

Terminal A, from `RuleReveal/`:

```bash
shasum -a 256 -c SHA256SUMS
```

(A Git clone has no `SHA256SUMS`: the file is written when the archive is
built. Skip this step there.)

Every line must end `OK`. This covers the preserved Collected_Input
archives, the historical tie witness and its binding, and every shipped
source/config/test file (`SHA256SUMS` lists every member except itself).

## 3. Generate, freeze, and persist the Seed (~6 min)

Terminal A:

```bash
cd benchmark_pipeline
python scripts/generate_menu_banks.py \
    --subset-config configs/subset_generation.yaml \
    --scheduling-config configs/scheduling_generation.yaml \
    --output-dir data/generated \
    --seed 2099 \
    --skip-previews
python scripts/freeze_run.py --run-id seed_2099_cfg_8f11d6007bac
python scripts/persist_seed_package.py --run-id seed_2099_cfg_8f11d6007bac
cd ..
```

Menu-bank generation prints per-stage progress but has minute-scale quiet
stretches; ~5 min total is normal. The generator prints the run id; it must
be `seed_2099_cfg_8f11d6007bac`.
Freeze BEFORE persisting (the Seed package embeds the manifest, and the
store never overwrites). Persistence creates
`reference_artifacts/Seed/seed_2099_cfg_8f11d6007bac/seed_package.zip`. If
a run directory already exists from an earlier attempt, the generator
reuses it only when it is byte-consistent with this seed and these configs;
delete `benchmark_pipeline/data/generated/` for a provably fresh
generation.

## 4. First fingerprint check (<1 min)

Terminal A, from `RuleReveal/`:

```bash
python benchmark_pipeline/scripts/scientific_fingerprint.py \
    --run-id seed_2099_cfg_8f11d6007bac
```

The printed `seed_scientific_fingerprint` must equal the value in
`EXPECTED_RESULTS.json`
(`3c80f455a623c51a91fb23919ed673efb754732df0910b535cad22c87c2afe62`). At
this point the script notes that the tie structure does not exist yet; the
full witness-binding verification happens in §6.

## 5. Generate every Generated_Input component (~25 min total)

Terminal A, from `RuleReveal/`:

```bash
cd agent_runner
../.venv/bin/python produce_inputs.py --run-id seed_2099_cfg_8f11d6007bac --components core
../.venv/bin/python produce_inputs.py --run-id seed_2099_cfg_8f11d6007bac --components deployed
../.venv/bin/python produce_inputs.py --run-id seed_2099_cfg_8f11d6007bac --components llm
cd ..
```

* `core` (~15–25 min) trains the learned agents deterministically from the
  Seed (seeded scikit-learn MLPs). **Expect long quiet stretches**: the
  only mid-run output is occasional scikit-learn ConvergenceWarning lines
  (normal and expected — the training iteration cap is part of the
  deterministic recipe), and the tie-structure derivation that follows
  prints nothing until it publishes. The step has not hung unless it
  exceeds ~40 min. It publishes
  `Generated_Input/<run_id>/01_core_matrices.zip`, then automatically
  derives and publishes `01_core_tie_structure.zip` — the compact
  tie-possibility record computed from the Seed and the agents' own
  objectives in exact rational arithmetic
  (see `benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md`).
* `deployed` (~1 min) publishes `03_deployed_algorithm.zip`
  (38 deterministic algorithms; no randomness).
* `llm` (~1 min) reads the PRESERVED `Collected_Input` archives from the
  store, replays the collection's own staging rule offline over the
  original response cache, and publishes `04_llm_derived.zip`. No API call
  is made or needed; the collected evidence is observation data and is
  never re-collected.

## 6. Full scientific-input fingerprint + witness binding (<1 min)

Terminal A, from `RuleReveal/`:

```bash
python benchmark_pipeline/scripts/scientific_fingerprint.py \
    --run-id seed_2099_cfg_8f11d6007bac
```

Expected final line:

```text
witness binding verified: scientific inputs match the validated witness
```

and the printed `combined` fingerprint must equal
`EXPECTED_RESULTS.json` → `scientific_input_fingerprint.combined`. Exit
code 3 with `SCIENTIFIC-INPUT MISMATCH` means the Seed, configuration,
objectives, split, or tie structure differ scientifically from what the
historical witness was validated against: the current default can still be
regenerated and studied, but the witness is NOT authorized for that
altered input set and bundle 07 will refuse it (this is an input-
compatibility rejection, not a software error).

## 7. Generate the Output analyses and bundles 01–07 (~30–50 min)

**Terminal B** (leave running):

```bash
cd benchmark_pipeline
source ../.venv/bin/activate
python scripts/serve_dashboard.py --port 8000 --no-previews
```

Then EITHER use the dashboard UI — open http://127.0.0.1:8000, click the
**Reproduce** tab, and click, in order (each button unlocks when its
prerequisites exist; progress and logs are shown under each step):

1. **1a. Generate Seed (2099)** → **1b. Freeze Run** → **1c. Persist Seed
   Package** (skip any already done in §3 — completed steps show green
   status chips and disable themselves);
2. **2a. Produce Core + Tie Structure** (~20 min, live producer log), then
   **2b. Produce Deployed Algorithms** and **2c. Derive LLM Input
   (offline)** (skip any already done in §5);
3. **3. Generate All Official Analyses** (~20–40 min, staged progress);
4. in **Step 4**, click **Build & store** then **Download** for each of
   bundles 01–07 (06 takes several minutes; 07's card additionally shows
   the witness-binding state and, once built, the separated
   current-default versus historical-witness support tables);

OR continue in **Terminal A**:

```bash
curl -X POST \
  "http://127.0.0.1:8000/api/runs/seed_2099_cfg_8f11d6007bac/generate-all" \
  -H "Content-Type: application/json" \
  -d '{"confirm": true, "track": "official"}'
```

Poll the returned job id until `status` is `completed` (stage `done`,
~20–40 min); the payload carries this execution's `study_id`:

```bash
curl "http://127.0.0.1:8000/api/jobs/<job_id>"
```

Then build + persist every bundle (the FIRST download builds and stores the
bundle under `reference_artifacts/Output/<run_id>/`; later downloads serve
the stored bytes):

```bash
SID=<study_id from the job payload>
BASE="http://127.0.0.1:8000/api/runs/seed_2099_cfg_8f11d6007bac/paper-bundles"
curl -o 01.zip "$BASE/core-matrices/download?study_id=$SID"
curl -o 02.zip "$BASE/main-results/download?study_id=$SID"
curl -o 03.zip "$BASE/robustness/download?study_id=$SID"
curl -o 04.zip "$BASE/llm-case-study/download?study_id=$SID&main_results_study_id=$SID"
curl -o 05.zip "$BASE/content-freeze-verification/download?study_id=$SID&main_results_study_id=$SID"
curl -o 06.zip "$BASE/reproducibility-package/download?study_id=$SID&main_results_study_id=$SID"
curl -o 07.zip "$BASE/tie-validation/download"
```

Expected per-download build times at first request (later re-downloads are
instant, served from the store): 01/03 seconds; 02/04 under a minute; 05
~1–2 min; **06 up to ~5 min with no progress output — the connection
staying open is the progress indicator, not a hang**; 07 ~1–2 min. The
`generate-all` poll itself advances through named stages
(`running_main_results` is the longest at ~15–30 min). Bundle 07 needs no
study id; before computing anything it re-verifies the witness binding of
§6 and fails closed (HTTP 409, error class `scientific_input_mismatch`)
if any scientific input changed.

## 8. Read bundle 07: current default versus historical witness (~1 min)

`07.zip` (also stored as
`Output/<run_id>/07_tie_validation_seed2099.zip`) contains
`tie_validation_report.json`/`.md` with, clearly separated:

* the **current-default** result — expected
  2.0851063840200177 / 113.48500000674234 / 53.67–237.46 — which supports
  NONE of the three tie-sensitive paper values;
* the **historical-witness** result — expected
  2.020408164102546 / 112.25058278752137 / 53.18–233.82 — which supports
  ALL three paper values (2.02 / 112.3 / 53.2–233.8) within the ledger
  tolerances, with every one of the witness's 26 differing actions proven
  exactly co-optimal from the Seed-derived tie structure;
* the alternative tie scenarios (predeclared canonical rules and labeled
  realization-consistent sampled resolutions — sampled evidence, never
  certified bounds).

The witness is preserved historical evidence, never regenerated; the
current default remains a separate honest regeneration. The dashboard's
Reproduce tab and Paper Deliverables tab show the same separation in the
"Core Tie-Realization Validation" card.

## 9. Verification (~30–45 min)

Terminal A:

```bash
cd benchmark_pipeline

# complete offline test suite (~25-40 min; pytest -q prints a dot per
# test, so slow stretches of a few minutes between dots are normal — a
# handful of tests each generate a small menu run. A small number of
# tests skip: demo-track fixtures are not shipped in this lean package,
# and live-store tests skip unless the variables below are set)
python -m pytest -q

# live-store battery against YOUR regenerated store (zero skips expected)
RULEREVEAL_TEST_USE_CONFIGURED_STORE=1 \
RULEREVEAL_ARTIFACT_ROOT="$(pwd)/../reference_artifacts" \
python -m pytest tests/test_content_freeze.py tests/test_tie_validation.py \
    tests/test_historical_tie_witness.py tests/test_scientific_fingerprint.py \
    tests/test_tie_structure.py -q
cd ..
```

## 10. Compare against expected results (<5 min)

`EXPECTED_RESULTS.json` records the machine-readable expectations:

* store artifacts marked `payload-identical` (core, deployed, llm-derived)
  must match their recorded `payload_sha256` — every member except
  `manifest.json` byte-identical; the whole-zip sha legitimately varies
  because the manifest embeds the Seed package's zip-level checksum, which
  changes with harmless generation timestamps (`EXPECTED_RESULTS.json`
  carries the exact one-liner to compute the payload checksum);
  `content-stable` artifacts (Seed, tie structure) must match their
  scientific fingerprints via §6's command;
* the tie structure must record 90,313 scheduling + 1,400 subset exact
  ties (250 + 99 float-preferred near-ties), and bundle 07 must prove all
  26 differing witness actions co-optimal;
* bundle 05's `result_manifest.csv` must report
  `143 verified_yes / 3 verified_no / 6 not_recomputable / 5 withdrawn`,
  including `table1_subset_llm_agents_abstained_mae = 0.3376107214699842`
  (0.338 in the paper as submitted; the camera-ready paper applies the
  stated invalid-action rule and prints 0.400, which
  `post_review/llm_invalid_rule/` produces). The three `verified_no` rows are exactly the
  tie-sensitive ratios of §8 — expected and honest, each carrying the
  supplementary status `historically_supported_tie_validated`, with bundle
  07 as the witness-support evidence.

## 11. Troubleshooting and recovery

* `No module named 'rulereveal'` — re-run `bash setup_env.sh` and
  `source .venv/bin/activate`.
* Wrong/unsupported Python — `setup_env.sh` names the detected version;
  point it at a supported one: `PYTHON=python3.14 bash setup_env.sh`.
* Artifact conflict on publish — you are writing different bytes into an
  occupied store slot (usually a stale partial rerun). Never delete a
  stored artifact to silence a conflict; investigate which input changed.
  For a from-scratch rehearsal, delete the three regenerated store
  categories (`Seed/`, `Generated_Input/`, `Output/` — NEVER
  `Collected_Input/`) plus `benchmark_pipeline/data/generated/`,
  `benchmark_pipeline/results/`, and `agent_runner/_staging/`, and rerun
  from §3.
* Interrupted generation job — safe to rerun: completed store artifacts
  report `reused`; the dashboard's Reproduce tab re-enables exactly the
  steps whose artifacts are missing.
* Bundle download returns 409 — the response body names the missing
  prerequisite (e.g. `main_results_study_id` for 04/05/06, inputs not yet
  produced, or — for bundle 07 — a scientific-input mismatch, which means
  the witness is not authorized for your altered inputs).
* `generate-all` fails at `validating_inputs` — check
  `GET /api/runs/<run_id>/official-inputs/readiness`; every Seed /
  Generated_Input / Collected_Input component must be `present`.
