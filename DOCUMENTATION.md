# RuleReveal — Architecture and Data Contract

This document is the central reference for how the package is organized, how
data flows through it, and what is preserved versus regenerated. The
reproduction commands themselves are in `REPRODUCIBILITY.md`.

## 1. Architecture and data flow

```
benchmark_pipeline  ── generates ──▶  Seed
Seed + Collected_Input ── agent_runner ──▶ Generated_Input
Generated_Input + required Collected_Input ── benchmark_pipeline ──▶ Output
```

* **`benchmark_pipeline/`** owns menu generation (the Seed), the experiment
  grid (menu-selection studies), the dashboard, and the production of the six
  paper deliverables (the Outputs). It never trains or re-evaluates agents.
* **`agent_runner/`** owns agent evaluation: it constructs the reference /
  calibration / test agent libraries deterministically from the Seed, runs
  the deterministic deployed-optimization algorithms, and derives the
  language-model matrices offline from the collected evidence. It never
  generates menus and never calls a language-model API.
* The two sides communicate **only** through the artifact store
  (`reference_artifacts/`) using validated, checksummed ZIP artifacts.

## 2. The artifact store contract

`reference_artifacts/` is the single authoritative artifact root. It is
resolved in this order: an explicit `--artifact-root`/constructor argument,
the `RULEREVEAL_ARTIFACT_ROOT` environment variable, then the repository
default `<repo>/reference_artifacts`. A directory is only accepted as a
store if it carries the `.rulereveal-live-store` marker; a mispointed path
can never silently become the store.

Layout (run-scoped; the paper's run is `seed_2099_cfg_8f11d6007bac`):

```
reference_artifacts/
├── Seed/<run_id>/seed_package.zip
├── Collected_Input/<run_id>/04_llm_collection.zip
│                            04_llm_raw_cache.zip
├── Generated_Input/<run_id>/01_core_matrices.zip
│                            01_core_tie_structure.zip
│                            03_deployed_algorithm.zip
│                            04_llm_derived.zip
└── Output/<run_id>/01..07_*.zip
```

**Conflict behavior (fail closed, never overwrite):** publishing identical
bytes to an occupied slot is an idempotent no-op (`reused=true`); publishing
different bytes raises an artifact conflict and leaves the stored artifact
untouched. A conflicting scientific run must use a new run id. Publication
is atomic (temp file + rename under a lock).

## 3. The four categories

* **`Seed`** — the frozen menu banks: for each domain (subset selection,
  scheduling), a 500-menu candidate bank and paired 1,000-menu matched and
  shifted deployment banks, plus the run manifest (`run_id`,
  `full_config_hash`, generator version). Deterministic from the seed and
  the fixed generation configs in `benchmark_pipeline/configs/`.
* **`Collected_Input`** — externally observed research evidence, preserved
  rather than regenerated:
  * `04_llm_collection.zip` — the language-model collection package:
    per-call metadata (25,297 calls), the parsed-action export, the
    model/prompt registry (full prompt templates and dated model
    identifiers), the complete repeat-pass transcripts, and the
    collection's own gap documentation.
  * `04_llm_raw_cache.zip` — the original harness cache exactly as written
    at collection time: the `*_full*.jsonl` part files (staging input, with
    original filenames and line order), the two-pass screen caches, the
    screening/deployment gate records, the collection driver logs, and the
    final staged cache.
* **`Generated_Input`** — deterministic derivations:
  * `01_core_matrices.zip` — the reference/calibration/test agent library
    (122 reference agents per domain, including trained learned agents) and
    their action/regret matrices on all banks.
  * `01_core_tie_structure.zip` — the compact tie-possibility record,
    produced automatically alongside every Core generation: for each exact
    action-score tie, the complete co-optimal action set, exact scores,
    consistency-group constraints, and the predeclared canonical-rule
    resolutions; float-preferred near-ties are recorded separately. Derived
    only from the Seed and the recorded agent objectives (see
    `benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md`).
  * `03_deployed_algorithm.zip` — the 38 deterministic deployed
    optimization algorithms and their actions.
  * `04_llm_derived.zip` — the language-model matrices, repetition views,
    registry, and per-agent summary, derived offline from
    `Collected_Input` (see §5).
* **`Output`** — the paper deliverables: 01 core matrices, 02 main results,
  03 robustness, 04 LLM case study, 05 content-freeze verification, 06
  reproducibility package (which nests 01–05), and 07 tie validation (the
  audit deliverable that recomputes the tie-sensitive claims for the
  current default, the preserved historical witness, the predeclared
  canonical rules, and labeled sampled resolutions).

## 4. Preserved observations versus regenerated data

The governing rule:

```
Collected_Input is preserved evidence.
Generated_Input must be generated from Seed and Collected_Input.
Output must be generated from the documented pipeline.
```

What that means concretely for the language-model study:

* **The main collection retained original per-call parsed-action cache
  records, not full model response text.** The harness parsed each reply at
  call time and stored a ten-field record (`action, backend, bank,
  cache_key, flags, menu_id, model_pinned, persona, run_id, ts`); reply
  text, token usage, and provider call identifiers were never written for
  the 25,297 main-collection calls. This is a documented, structural
  property of the collection, not a loss in transit.
* **Repeat-pass raw response text survives in full.** The separate
  seven-repeat pass (840 decisions, 957 calls) recorded every attempt's raw
  reply, tokens, latency, and provider call id; the committed parser
  reproduces all 840 recorded actions and flags from that stored text.
* The matrices in `04_llm_derived.zip` are derived from the preserved cache
  through the collection's own staging rule (last-write-wins per
  `(bank, menu)` over the part files in sorted filename + line order),
  re-executed by `agent_runner/llm_derive_2099.py`. Two independent builds
  are byte-identical, and the derivation runs only from the live store.
* One further preserved item lives outside `Collected_Input`:
  `benchmark_pipeline/docs/provenance/historical_tie_witness.json.gz` is
  **preserved historical Generated_Input evidence** — the tie realization
  of the study's original Core build, extracted from the checksum-verified
  historical Core that predates the tie audit. It is not collected
  external evidence (so it does not belong in `Collected_Input`), and it
  is not regenerable (so it cannot be `Generated_Input` proper); it ships
  with the provenance documents, is consulted only by the explicit
  audit-mode tie-validation Output, and is never read by the production
  selector or any producer. See
  `benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md`.

## 5. Which Collected_Input is consumed directly by Output generation

Output generation (the dashboard) consumes both Generated_Input **and** parts
of Collected_Input directly:

* The LLM case-study bundle and the content-freeze verification read the
  merged LLM view (`04_llm_derived.zip` ∪ `04_llm_collection.zip`): parsed
  actions, repeat-pass transcripts, call metadata, and the model/prompt
  registry are evidence consumed as-is.
* The provenance/stability figures in the content-freeze bundle are
  recomputed from the collection at generation time; they are never copied
  from historical snapshots.
* Cost/token totals for the full study are a **preserved transcription** of
  provider billing (the per-call usage for the main collection was never
  recorded); repeat-pass token totals are recomputed from the stored
  per-attempt evidence.

## 6. Dashboard and command-line roles

* `benchmark_pipeline/scripts/serve_dashboard.py` starts the local dashboard
  (default `http://127.0.0.1:8000`). The dashboard is a complete
  reproduction surface: its **Reproduce** tab drives Seed generation /
  freeze / persistence, every Generated_Input component (running
  `agent_runner/produce_inputs.py` as a dependency-gated background job),
  the official generate-all, and the build/persist/download of Output
  bundles 01–07 — including the Bundle 07 card with witness-binding state
  and the separated current-default versus historical-witness results. The
  stored artifact under `Output/<run_id>/` is canonical; a browser
  download is a verification copy of the stored bytes.
* CLI twins of every dashboard step exist and drive the same producers:
  `scripts/generate_menu_banks.py`, `scripts/freeze_run.py`,
  `scripts/persist_seed_package.py` (Seed);
  `agent_runner/produce_inputs.py --components core|deployed|llm`
  (Generated_Input; `core` automatically also publishes the tie
  structure); `scripts/scientific_fingerprint.py` (fingerprint + witness
  binding); the documented `curl` sequence in REPRODUCIBILITY §7
  (Outputs).
* `benchmark_pipeline/portable_validator/` is a standalone, stdlib-only
  validator for matrix deliveries (kept byte-identical to the in-package
  canonicalization module by a regression test).
* Demo operations (demo matrices, demo bundles) run in a separate demo
  track; nothing on the demo track can enter the official store, and every
  demo export is prefixed `DEMO_ONLY_`. The demo fixtures themselves are
  not shipped in this lean package (PROJECT_STRUCTURE.md), so demo-track
  controls report their inputs as absent; the official track is complete.

## 7. Provenance and checksum model

* Every artifact ZIP carries a `manifest.json` with the run id, the
  `full_config_hash` of the generating configuration, per-member SHA-256
  checksums, and an anonymous `source_snapshot` checksum of the producing
  source tree (never a repository commit id).
* `Generated_Input/04_llm_derived.zip` declares
  `collected_input_dependencies`: the exact SHA-256 of the collection and
  raw-cache archives it was derived from.
* `SHA256SUMS` at the package root lists every shipped member except
  itself (a self-checksum is impossible); `shasum -a 256 -c SHA256SUMS`
  from the package root must report `OK` for every line.
* The historical tie witness additionally carries a scientific-input
  binding (`docs/provenance/historical_tie_witness.binding.json`): the
  versioned fingerprint of the Seed scientific content, configuration
  identity, frozen split, and tie-structure scientific content it was
  validated against, plus the witness bytes' own sha256. Every use of the
  witness re-verifies this binding and fails closed on any scientific
  mismatch (`rulereveal/scientific_fingerprint.py`).
* Bundle manifests and generated reports are passed through a path
  sanitizer; enforcement tests assert that no private filesystem path,
  username, or commit id appears in any produced artifact.

## 8. Known limitations

* **Main-collection response text does not exist** (see §4). Parser-level
  auditing is therefore possible only for the repeat pass, where it
  succeeds for all 840 decisions.
* **Main-collection per-call token usage does not exist**; study-level
  cost/token totals rest on the preserved provider-billing transcription.
* **Exact action-score ties exist in the Core optimization, and the paper
  reports the historical tie realization.** Many Core cells contain several
  actions with mathematically equal scores; the float summation order of
  the numerical backend decides among them. The current numerical
  environment and the historical numerical environment selected different
  co-optimal actions at 26 scheduling cells; the paper used the
  realization produced by the historical environment.

  ```text
  The submitted results correspond to the realization produced by the
  original numerical environment. A later audit established that all
  differing actions were exactly co-optimal.
  ```

  The historical realization is **preserved and validated, not
  independently selected by the current default**: it is recorded as
  preserved historical Generated_Input evidence
  (`benchmark_pipeline/docs/provenance/historical_tie_witness.json.gz`),
  the compact `Generated_Input/<run_id>/01_core_tie_structure.zip`
  records all per-cell admissible choices and consistency constraints,
  and the tie-validation Output (bundle 07) recomputes both the
  current-default values (2.09 / 113.5 / 53.7–237.5) and the
  historical-witness values (2.02 / 112.3 / 53.2–233.8) for the three
  tie-sensitive scheduling ambiguity ratios. Exact ratio values are
  tie-sensitive; regret-derived claims are tie-invariant, and the
  order-of-magnitude conclusions are robust across every sampled
  legitimate resolution (sampled evidence, not certified bounds). The
  content-freeze bundle keeps the three claims as `verified_no` (primary
  status) with supplementary status
  `historically_supported_tie_validated`. Full treatment:
  `benchmark_pipeline/docs/CORE_TIE_BEHAVIOR.md`.
* **The historical training environment is known by version but not
  byte-reproducible from versions alone.** The study's learned agents were
  originally fitted under scikit-learn 1.5.1, Python 3.12, numpy 1.26.4,
  scipy 1.13.1 and joblib 1.4.2 (Anaconda base environment; install dated
  by the conda revision log to more than a year before the training run).
  The learned agents retrain deterministically from the Seed: the
  `01_core_matrices.zip` you regenerate under the environment pinned in
  this package is an honest regeneration and reproduces byte-for-byte on
  every rerun (this lean package ships no pre-generated core).
  Relative to the historical library build, the
  differences are confined to the 26 exact-utility scheduling tie cells
  above, one learned calibration agent (8 of 500 candidate menus), four
  registry family-label spellings, and ≤2.4e-05 raw-regret precision; the
  normalized regret matrices and all subset actions are byte-identical.
  Rebuilding instead under the recorded historical versions from PyPI
  wheels does **not** recover the historical bytes either (it perturbs a
  different, larger set of near-tie cells): the operative variable is the
  binary distribution/BLAS backend of the original Anaconda install, not
  the version numbers. Dependency version pins alone are therefore NOT a
  byte-identical recreation of the original Anaconda/BLAS environment and
  are not claimed to be. Every other reported value reproduces from the
  artifacts you regenerate. See REPRODUCIBILITY.md §8 and §10 and
  EXPECTED_RESULTS.json for the exact expectations.
* **Language-model responses are stochastic.** The paper treats the
  analysis as an external stress test of a deterministic-agent theory; the
  repeat pass characterizes response stability and is preserved in full.
* The five consensus-dependent content-freeze claims are recorded as
  `withdrawn` in the result manifest by an explicit senior-author decision
  (preserved in `benchmark_pipeline/docs/provenance/`); they are not
  failures and are never silently recomputed.
