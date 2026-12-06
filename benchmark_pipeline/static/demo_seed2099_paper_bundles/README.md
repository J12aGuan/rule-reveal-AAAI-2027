# Seed-2099 demo paper bundles — what this folder is, and how to replace it

Everything under `artifacts/` in this folder is **DEMO_SYNTHETIC test data**,
not an official scientific result. It exists so the matrix producer has a concrete,
validator-backed example of *every* input they must provide and *every*
workflow the finished RuleReveal dashboard supports for seed 2099
(`run_id: seed_2099_cfg_8f11d6007bac`, `full_config_hash:
8f11d6007bac9374d14de170bfe78e29bce7b9c9907562691d1278b47af1d67e`,
`menu_generator_version: 3.0.0`) — before any real data has arrived.

**Every file in `artifacts/` carries `data_source: demo_synthetic` and
`final_paper_eligible: false`.** None of it is (or should ever be
mistaken for) an official seed-2099 result. Every exported ZIP is
prefixed `DEMO_ONLY_` for exactly this reason — do not strip that prefix,
and do not pre-create a same-named "official" bundle by copying one of
these and deleting the prefix.

## What you actually need to send back (the real deliverable)

The **only thing this folder asks of you** is the same J2 matrix delivery
contract already described in `../README.md`, `../J2_DATA_CONTRACT.md`,
and `../expected_structure.txt` — those files are the authoritative,
already-existing contract and are unchanged by this folder. Everything
in `artifacts/matrices_staging/seed_2099_cfg_8f11d6007bac/` is a
worked, valid example of that exact contract, generated for seed 2099 at
the expanded population sizes now required (see below), so you can diff
your own delivery against a known-good one.

**Fixed / must-not-change when you build your own delivery:**
- `run_id` = `seed_2099_cfg_8f11d6007bac` (exact string, used as the
  directory name).
- `full_config_hash` = `8f11d6007bac9374d14de170bfe78e29bce7b9c9907562691d1278b47af1d67e`
  (copy verbatim from `data/generated/runs/seed_2099_cfg_8f11d6007bac/manifest.json` —
  never re-derive it yourself).
- The six domain/bank menu ID sets (`subset`/`scheduling` ×
  `candidate`/`matched_deployment`/`shifted_deployment`) — these come
  from the supplied `menus.csv` for this run, not from this
  example. **Do not reuse this example's demo menu selections or demo
  agent IDs** — they are illustrative filler, not a template to copy
  rows from.
- The action-canonicalization rules (`action_canonicalization.py`,
  sorted for subset, order-preserved for scheduling) — unchanged.

**Must recompute for your own delivery:**
- `agent_registry_checksum` in your own `manifest.json` (SHA-256 of your
  own `agent_registry.csv` bytes), if you include one.
- `generated_at` — your own delivery's timestamp.
- Every `actions.csv` / `regret.csv` cell — computed from your own
  agents against the real menus, never copied from this demo example.

## How `reference` / `calibration` / `test` differ (unchanged contract, now exercised end to end)

- **`reference`** agents are the only ones that feed RuleReveal menu
  selection (J3). This demo example ships **18** reference agents
  (`agent_registry.csv`, `split=reference`) — more than the historical
  minimum of 2, because empirically, against the real seed-2099 500-menu
  candidate bank, RuleReveal's greedy selection needs enough genuinely
  disagreeing reference agents to keep selecting new menus past the
  first one or two (see "Known limitation" below — this demo roster
  still does not reach 8-of-8).
- **`calibration`** agents are used *only* to pick the abstention
  threshold (never menu selection). This demo ships **13** calibration
  agents per domain — enough to clear the confirmed rule's `≥10 accepted`
  floor with room to spare in every one of this run's 8 primary
  coordinates (2 domains × {matched, shifted} × {action, regret}
  distance type). See "The confirmed abstention rule" below.
- **`test`** agents are used only for final evaluation *after* a
  threshold is frozen (never calibration, never selection). This demo
  ships **8** test agents per domain, deliberately including both
  represented-family and outside-family agents so both accept and
  abstain outcomes appear.

None of this expanded roster is required for your own delivery — the
contract's stated minimum ("at least two agents per split") still holds
structurally. The larger counts here exist purely so this demo package
can *exercise* (not just pass an existence check on) calibration success,
calibration abstain-all, and test accept/abstain, which two-agent
populations cannot do.

## The confirmed abstention rule (already resolved — not still open)

The senior author has confirmed the primary calibrated-abstention rule:

    tau* = max{ tau : MAE_cal(accepted, novelty <= tau) <= 0.05 }
           subject to >= 10 accepted calibration agents at that tau

reported as `rule_status: confirmed_primary` when tau=0.05,
`confirmed_sensitivity` at the 0.025/0.10 sensitivity tolerances
(reported as sensitivity analyses, not "unresolved" or "provisional"),
and `threshold: null` / `status: abstain_all` (never `0.0`) if no
tolerance clears the ≥10-accepted floor. `B=8` (primary selection
budget). All newly-written `abstention_threshold.json` artifacts record
`minimum_accepted_count: 10` directly; older artifacts written before
this field existed are read without it (backward compatible).

This demo bundle's Main Results run (`artifacts/results/...`,
`artifacts/demo_study_readiness_summary.json`) reaches
`threshold_status: newly_frozen` and `rule_status: confirmed_primary`
independently in **all 8** primary coordinates — i.e. the success path,
not just abstain_all, is genuinely exercised here.

## Where deployed-algorithm / LLM metadata belongs

These are **separate uploads from the core matrix bundle above** — do
not add `deployed_algorithm` or `llm` as a `split` value in
`agent_registry.csv`. Each has its own registry/manifest and its own
required `population_type` field (`deployed_algorithm` or `llm`
respectively), never inferred from an agent ID, filename, or family.

- `artifacts/DEMO_ONLY_deployed_algorithm_seed2099.zip` — example
  deployed-algorithm upload (`deployed_algorithm_registry.csv` +
  per-domain `candidate_actions.csv` / `matched_deployment_actions.csv` /
  `shifted_deployment_actions.csv`).
- `artifacts/DEMO_ONLY_llm_case_study_seed2099.zip` — example LLM
  case-study upload (`model_prompt_registry.csv`, `api_call_metadata.csv`,
  `llm_responses.csv`).

**Both must already be cleaned/canonicalized before upload.** The
dashboard's upload workflow (stage → validate → publish) checks and
analyzes what you give it; it does not clean, repair, or reformat raw
data for you. If a row fails validation, fix it at the source and
re-upload — the dashboard will tell you exactly which row and field
failed.

## Robustness demo data

`artifacts/robustness_demo/` holds smoke-test-scale (never paper-scale)
outputs for the bootstrap, cross-regime, exact-solver, theorem-check, and
claim-audit analyses, generated from this same demo matrix bundle by
`rulereveal.demo_bundle_export.build_demo_robustness_files`. Nothing here
requires any additional input from the matrix producer — it is exercised purely from
the core matrix bundle above, to prove the robustness pipeline runs end
to end on realistic (if synthetic) data.

## Validating before you return anything

Exactly as before — nothing about this changes:

```bash
python portable_validator/validate_handoff.py \
    --matrix-run-dir /path/to/matrices/seed_2099_cfg_8f11d6007bac \
    --menu-run-dir /path/to/generated/run/seed_2099_cfg_8f11d6007bac
```

For deployed-algorithm and LLM uploads, use the dashboard's own
stage/validate flow (Paper Deliverables tab → the relevant upload card) —
it runs the exact same validators this demo bundle was checked against
(`rulereveal.deployed_algorithm_ingestion.validate_staged_deployed_algorithm_bundle`,
`rulereveal.llm_ingestion.validate_staged_llm_bundle`), so a bundle that
validates locally will also validate there, and vice versa.

## The four eventual bundle names

Once real, valid, `final_paper_eligible=true` data exists for seed 2099,
the dashboard produces exactly these four bundles:

- `01_core_matrices_seed2099.zip`
- `02_main_results_seed2099.zip`
- `03_robustness_seed2099.zip`
- `04_llm_case_study_seed2099.zip`

Every demo/example export in this folder is named with a `DEMO_ONLY_`
prefix specifically so it can never be confused with one of these four —
this folder never pre-creates a bundle using one of the four names above
without that prefix, and none of this folder's contents should ever be
copied into an official delivery by renaming.

## Known, honestly-reported limitation

Even at 18 reference agents, RuleReveal's greedy selection against the
real seed-2099 500-menu candidate bank selects only **2** distinct menus
before reaching zero marginal gain (one menu already separates most
pairwise disagreements among this synthetic roster's simple,
near-duplicate/lightly-stochastic linear-heuristic policies). This is a
property of this specific demo fixture roster, not a bug in RuleReveal's
selection algorithm and not something this session silently forced or
patched around — a real ~179-agent trained/controlled population (as used
in the paper) does not exhibit this same clean separability. A knock-on
effect: the cross-regime ("wrong deployment regime") analysis in this
demo's robustness data shows a trivial penalty ratio of `1.0` (no
measurable wrong-regime effect), because the matched- and shifted-selected
suites here happen to coincide on the same 2 menus. Both are reported here
rather than concealed; see the final Phase 7 report for detail.
