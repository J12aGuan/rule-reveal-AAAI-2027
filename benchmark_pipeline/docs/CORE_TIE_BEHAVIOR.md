# Core action-selection tie behavior

Every reference agent selects its action by scoring the menu's enumerated
feasible actions and taking `np.argmax`. Because many cells contain several
actions with *mathematically equal* scores, the float dot product decides
among them through summation rounding, so byte-level action matrices can
differ across numerical backends while every regret-derived quantity is
unchanged. This file is the central reference for that behavior; the
machine-readable structure ships with the package.

## 1. The facts

Measured on the shipped Seed (scheduling domain, 122 reference agents,
2,500 menus = 305,000 cells):

* **90,313 cells are exact ties** (two or more actions with equal exact
  rational score under the agent's own float64 weights): 17,768 candidate,
  44,431 matched-deployment, 28,114 shifted-deployment. Most ties have two
  admissible actions; the maximum observed is 72. Learned agents tie only
  through identical feature rows (identical rows receive identical scores
  from any deterministic scorer).
* **250 cells are float-preferred near-ties**: the float argmax selects an
  action whose exact score is below the true optimum by between 2.8e-17 and
  8.9e-16. The historical library build and the current regeneration select
  the *same* action at every one of these cells, so this class has never
  produced a cross-environment difference. (62 of them also carry an exact
  tie among the true optima.)
* Normalized regret is tie-invariant by construction (tied actions have
  equal exact utility, hence equal exact regret); between the historical and
  regenerated cores the regret matrices are byte-identical.
* The subset domain also contains exact ties, but the historical and
  current-default subset action matrices are cell-for-cell identical.

## 2. The historical realization and the current default

Exact ties exist in the Core optimization, and the current numerical
environment and the historical numerical environment selected different
co-optimal actions at **26 scheduling cells**. The paper used the
realization produced by the historical environment.

```text
The submitted results correspond to the realization produced by the original
numerical environment. A later audit established that all differing actions
were exactly co-optimal.
```

The historical realization is therefore **preserved and validated, not
independently selected by the current default**: three residual-ambiguity
ratios in the manuscript (wrong-regime penalty scheduling action B16 = 2.02;
random residual ratio = 112.3; baseline range = 53.2–233.8) are reproduced
by the preserved realization and not by the current default (which yields
2.09 / 113.5 / 53.7–237.5). Exact ratio values are tie-sensitive; every
regret-derived claim, the RuleReveal-vs-random superiority, and the
remaining-baselines inferiority are tie-invariant or robust across every
sampled legitimate resolution. Claims are therefore either tie-invariant, or
supported specifically for the historical realization (with sampled
alternative-resolution evidence, never certified global bounds — the joint
resolution space is computationally infeasible to enumerate).

## 3. The shipped machine-readable structure

* `reference_artifacts/Generated_Input/<run_id>/01_core_tie_structure.zip` —
  the compact tie-possibility record, produced automatically by every Core
  generation (`produce_inputs.py`; module `agent_runner/tie_structure.py`).
  Derived only from the Seed and the recorded agent objectives in exact
  rational arithmetic. For every exact tie it records the complete sorted
  co-optimal action set, the exact score, the tie-set size, the predeclared
  neutral canonical-rule resolutions, and a consistency-group identifier —
  cells with identical exact score profiles must resolve identically in any
  deterministic implementation, so per-cell resolutions are **not**
  independent. Float-preferred near-ties are recorded separately.
* `benchmark_pipeline/docs/provenance/historical_tie_witness.json.gz` — the
  preserved historical tie realization (preserved historical Generated_Input
  evidence, extracted from the checksum-verified historical Core that
  predates this audit). It records the historical action at every exact-tie
  scheduling cell; combined with the fact that both cores agree at every
  non-tie cell, it reconstructs the historical realization completely and
  unambiguously. It is never regenerated, never consulted by the production
  selector, and never merged into the current Core.
* `benchmark_pipeline/docs/provenance/historical_tie_witness.binding.json` —
  the witness's **scientific-input binding**. It records the scientific-input
  fingerprint the witness was validated against: the Seed's per-CSV content
  hashes plus configuration identity (run id, root seed, full config hash,
  generation-config checksums), the tie structure's scientific content hash
  (its cell-level record with zip-level provenance checksums removed), and
  the witness file's own sha256. Every use of the witness verifies this
  binding first (`rulereveal/scientific_fingerprint.py`); if the Seed, the
  configuration, the objectives, or the tie structure change scientifically,
  the witness is **rejected as incompatible**
  (`ScientificInputMismatchError`, reported distinctly from any software
  error) and a new validation is required — the witness is never silently
  reused. Harmless timestamp and packaging differences do not enter the
  fingerprint by construction. Check from the command line with
  `python scripts/scientific_fingerprint.py --run-id <run_id>`.
* `reference_artifacts/Output/<run_id>/07_tie_validation_seed2099.zip` — the
  tie-validation deliverable: verifies the scientific-input binding, then
  recomputes the three claims for the current default, for the historical
  witness (explicit audit-mode overlay, built dynamically in memory from the
  witness plus the current Core — no overlaid Core is ever stored), for
  each predeclared canonical rule, and for labeled realization-consistent
  sampled resolutions, together with the per-cell co-optimality proof of the
  witness.

```text
The compact tie artifact records the available co-optimal choices.
The historical witness records the realization produced by the original run.
The Output recomputes the paper values from that witness.
The current default remains a separate honest regeneration.
```

**Production selection behavior is unchanged**: the shipped artifacts use
the float argmax the study has always used, and the content-freeze ledger
keeps the three tie-sensitive claims as `verified_no` (primary status) with
the supplementary status `historically_supported_tie_validated`.

Audit tooling: `agent_runner/tie_audit.py` (exact rational scoring,
admissible-set enumeration, predeclared canonical rules behind an
experimental interface).
