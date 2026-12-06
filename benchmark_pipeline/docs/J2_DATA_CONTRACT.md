# J2 data contract (for the matrix producer)

This is the exact file/folder contract J2 (`src/rulereveal/j2_data.py`,
`scripts/run_j2.py`) expects for one `run_id`'s exported matrices. J2 loads
and validates this; it never enumerates actions or computes regret itself.
For the research design behind the menu banks themselves, see
`docs/MENU_BANK_DESIGN.md`.

**You provide 14 required files per run**: 1 `reference_agents.csv` + 1
`manifest.json` + 6 `actions.csv` + 6 `regret.csv` (one action/regret pair
per domain x bank). This is the *only* required input format J2 accepts --
there is no `.npy` or `menu_ids.csv` variant to fall back to. (J2's own
*result* matrices, written by `scripts/run_j2.py` into
`results/j2/<run_id>/...`, remain internal `.npy` files -- e.g.
`action_distance.npy`, `pair_weights.npy` -- that is a separate,
unaffected format you never touch.)

`manifest.json` is required (matrix provenance): without it, J2 will
refuse to load your matrices at all -- see "Required: `manifest.json`"
below.

Two more files are **optional** but recommended once available: one
shared `agent_registry.csv` and, per bank, `raw_regret.csv` -- see
"Optional: `agent_registry.csv`" and "Optional: `raw_regret.csv`" below.
Neither is required for J2 to run.

## Required directory structure

    matrices/
    `-- <run_id>/
        |-- reference_agents.csv
        |-- manifest.json
        |-- subset/
        |   |-- candidate/{actions.csv,regret.csv}
        |   |-- matched_deployment/{actions.csv,regret.csv}
        |   `-- shifted_deployment/{actions.csv,regret.csv}
        `-- scheduling/
            |-- candidate/{actions.csv,regret.csv}
            |-- matched_deployment/{actions.csv,regret.csv}
            `-- shifted_deployment/{actions.csv,regret.csv}

`<run_id>` must be the exact run ID of a published menu-bank run under
`data/generated/runs/<run_id>/` (e.g. `seed_2027_cfg_19f89a80c421`) --
`scripts/run_j2.py` rejects a mismatch between the directory name here and
that run's `manifest.json`. `reference_agents.csv` is shared across both
domains (one agent population for subset and scheduling matrices in this
run). There is no `menu_ids.csv` -- menu IDs are the `actions.csv` /
`regret.csv` column headers themselves.

## Matrix orientation and labeling

Every matrix is **rows = agents, columns = menus**, but unlike a bare
`.npy` array, rows and columns are *labeled*, not positional:

- The first column of both `actions.csv` and `regret.csv` is always
  `agent_id`. Its values must exactly equal `reference_agents.csv`'s
  `agent_id` column, **in the same row order** -- not just the same set.
- Every remaining column header is a menu ID. Those headers must exactly
  equal that bank's own `menus.csv` `menu_id` values (from the menu-bank
  run), **in the same order** (`menus.csv`'s own `bank_menu_index` order).

J2 never reorders rows or columns to make them line up -- a mismatched
order is always rejected, never silently resolved.

## `reference_agents.csv`

    agent_index,agent_id,agent_family,current_prior
    0,AGENT-001,linear,0.25
    1,AGENT-002,greedy,0.25
    2,AGENT-003,learned_policy,0.25
    3,AGENT-004,misweighted_objective,0.25

A blank template is at `templates/reference_agents_template.csv`.

- `agent_index`: consecutive integers starting at 0, in row order.
- `agent_id`: unique, nonempty.
- `agent_family`: nonempty (free text, e.g. `linear`, `greedy`).
- `current_prior`: numeric, nonnegative, sums to 1 across all rows within
  `1e-6` (`rulereveal.j2.PRIOR_SUM_TOLERANCE`).
- Row order **is** agent order every `actions.csv`/`regret.csv` must
  match -- do not reorder rows relative to the matrices.
- Held-out agents must **not** appear here (separate future contract).

## Required: `manifest.json`

A small, required JSON file recording which menu run this delivery was
produced against -- matrix provenance is mandatory, so a stale export can
never be silently confused with a fresh one if the menu run is later
regenerated under the same `run_id`.

    {
      "run_id": "seed_2027_cfg_c5a55ba90d86",
      "full_config_hash": "c5a55ba90d862f817dd8688fe8b9f7a8e442eeded7e02338b2ab7f651c1b21bc",
      "matrix_schema_version": 1,
      "generated_at": "2026-03-01T14:32:00+00:00"
    }

Required keys:

- `run_id`: must equal both the `matrices/<run_id>/` directory name and the
  `run_id` in the menu run's own `manifest.json` (the one the pipeline side sent you).
- `full_config_hash`: copy verbatim from that menu run's own
  `manifest.json`. A mismatch here means these matrices were produced
  against a different, since-regenerated configuration -- J2 rejects this
  outright rather than guessing which version is current.
- `matrix_schema_version`: an integer identifying the shape of your export
  format. Use `1` unless told otherwise.
- `generated_at`: an ISO-8601 timestamp of when you produced this export.

Optional key:

- `agent_registry_checksum`: if you also include `agent_registry.csv`, the
  SHA-256 hex digest of that file's exact bytes (e.g.
  `hashlib.sha256(path.read_bytes()).hexdigest()` -- note this hashes the
  file's raw bytes, not a re-serialized CSV, so it must be computed after
  the file is in its final form). When present, J2 cross-checks it against
  the actual file so a stale registry delivered alongside newer
  actions.csv/regret.csv is also caught.

`validate_handoff.py` checks all of this before you send anything back.

## `actions.csv`

    agent_id,MENU-001,MENU-002
    AGENT-001,subset:item_1|item_3|item_5,subset:item_2|item_4
    AGENT-002,subset:item_1|item_3|item_5,subset:item_2|item_5

- First column `agent_id`; every other column header is a menu ID (see
  "Matrix orientation and labeling" above for the alignment rules).
- Every cell must be nonempty: a canonical action-ID string (see
  "Canonical action IDs" below). J2 treats this value as opaque and only
  ever compares it with binary equality -- it never parses or interprets
  it.
- Rejected: missing file, missing/duplicate/empty `agent_id` values,
  duplicate/empty menu-id column headers, any empty action cell, agent
  rows or menu columns that don't exactly match `reference_agents.csv` /
  that bank's `menus.csv` (missing, extra, duplicated, or reordered).
- Standard CSV quoting (RFC4180) is supported -- if a value must contain a
  comma, quote it; the loader (`pandas.read_csv`) parses quoted fields
  correctly.

## `regret.csv`

    agent_id,MENU-001,MENU-002
    AGENT-001,0.05,0.12
    AGENT-002,0.05,0.30

- Same first-column (`agent_id`) and header (menu-id) rules as
  `actions.csv`, and its labels **must be identical** to that bank's own
  `actions.csv` -- same agent order, same menu-column order. A mismatch
  between the two files' labels is rejected (they'd otherwise silently
  disagree about what row/column `k` means).
- Every cell: numeric, finite, and within `[0, 1]` inclusive.
- Rejected: missing/non-numeric/empty cells, NaN, +/-infinity, values
  outside `[0, 1]`, label disagreement with `actions.csv`.
- This is the matrix producer's regret from the approved utility/evaluator design --
  J2 never recalculates it.

## Canonical action IDs

You are responsible for converting each agent's raw choice into a
canonical action-ID string before writing it into `actions.csv`. J2 only
ever compares these strings with binary equality (same ID = same action,
different ID = different action) -- it never computes a graded similarity,
Jaccard distance, or ordering distance between two action IDs.

**Subset selection is order-invariant.** The chosen *set* of items is what
matters, not the order they were selected in -- so the same set must
always produce the same ID:

    [item_3, item_1, item_5]  ->  subset:item_1|item_3|item_5
    [item_5, item_3, item_1]  ->  subset:item_1|item_3|item_5   (same ID)

Format: `subset:` + item IDs sorted lexicographically + joined with `|`.
Reject a selection with a duplicated item ID -- don't silently deduplicate
it.

**Scheduling is order-sensitive.** The chosen *sequence* of jobs matters
-- two different orderings of the same job set are two different actions:

    [job_1, job_2, job_3]  ->  schedule:job_1|job_2|job_3
    [job_1, job_3, job_2]  ->  schedule:job_1|job_3|job_2       (different ID)

Format: `schedule:` + job IDs in the chosen order (never sorted) + joined
with `|`. Reject a selection with a duplicated job ID.

**Sorting rule (exact):** subset item IDs are sorted using plain Python
string comparison (Unicode code point order), *not* a natural/numeric-aware
sort. Concretely, `sorted(["item_1", "item_2", "item_10"])` gives
`["item_1", "item_10", "item_2"]` -- "item_10" sorts before "item_2"
because `'1' < '2'` at the first differing character. This only affects
what the sorted string looks like, never correctness: since `|` cannot
appear inside an ID (see "Reserved characters" below), the join is always
unambiguous, and the sort is a deterministic pure function of the
selected set, so two agents selecting the same set always get the exact
same string.

**Reserved characters:** an item/job ID must not contain `|` (the field
delimiter) or `:` (the domain-prefix delimiter), must not be empty or
whitespace-only, and must not have leading/trailing whitespace. These are
rejected outright -- never stripped, escaped, or otherwise normalized.

A small, self-contained Python helper matching these exact rules --
`canonicalize_subset_action` / `canonicalize_scheduling_action` (to build
IDs) and `validate_canonical_action` (to check an already-written ID) --
is at `src/rulereveal/action_canonicalization.py`
(`portable_validator/action_canonicalization.py` is an identical, portable
copy with no repository imports). It is purely a string-formatting/
checking utility: it does not evaluate agents, enumerate the action space,
or compute regret. Use it if convenient, or implement the same two rules
however fits your pipeline -- what matters to J2 is only that the final
string in `actions.csv` follows this format, since **J2's loader now
actively validates every action cell's format** (correct prefix, no empty/
duplicate/whitespace components, subset components sorted, and --
when the corresponding menu's items.csv/jobs.csv is available -- every
referenced item/job ID actually exists on that specific menu), not just
that the cell is nonempty.

**Reserved empty action:** `subset:EMPTY` and `schedule:EMPTY` are reserved
canonical encodings for "selected/scheduled nothing." Both banks' oracle
enumeration always includes the empty action as feasible (see
`docs/MENU_BANK_DESIGN.md` section 4a), and a real agent may legitimately
choose it -- write the reserved string exactly, with no other component
alongside it, whenever that is the agent's actual choice on that menu:

    subset:EMPTY        <- valid, subset domain only
    schedule:EMPTY       <- valid, scheduling domain only
    subset:empty          <- invalid (wrong case)
    subset:EMPTY|item_1   <- invalid (EMPTY must appear alone)
    subset:EMPTY|EMPTY    <- invalid (duplicated component)
    schedule:EMPTY in a subset bank, or vice versa  <- invalid (wrong domain)

These two strings are **not** missing-data markers and never a substitute
for a blank cell -- a blank, whitespace-only, `NA`, or `null` cell remains
invalid and is rejected the same way it always was (see "every action cell
must be canonical" above). Only write `subset:EMPTY`/`schedule:EMPTY` when
the agent's choice is genuinely the empty selection; never as a fallback
for an action you don't have.

## Optional: `agent_registry.csv`

A single file at `matrices/<run_id>/agent_registry.csv`, shared across both
domains, with one row per `(agent_id, domain)`:

    agent_id,domain,split,family,architecture,objective_or_training_regime,seed,represented_family,artifact_version
    AGENT-001,subset,reference,linear,mlp,supervised,0,true,v1
    AGENT-001,scheduling,reference,linear,mlp,supervised,0,true,v1
    CAL-001,subset,calibration,new_family,transformer,rl,1000,false,v1
    TEST-001,subset,test,new_family,transformer,rl,1001,false,v1

- `split`: `reference`, `calibration`, or `test`.
  - `reference`: **only reference-split agents may ever feed J2's pair
    weights or menu selection.**
  - `calibration`: must never influence menu selection; used only to
    compute novelty, prediction error, risk-coverage, and to select the
    abstention threshold.
  - `test`: must influence neither menu selection nor threshold
    selection; used only for final evaluation after a threshold has been
    explicitly frozen.
  Calibration/test agents must never appear in `reference_agents.csv`,
  `actions.csv`, or `regret.csv` -- their behavior lives only in
  `evaluation_actions.csv`/`evaluation_deployment_regret.csv` (below).
- Every agent that appears in `reference_agents.csv` **must** appear here
  with `split == "reference"` -- a reference agent missing from, or
  mislabeled in, the registry is rejected.
- `family`, `architecture`, `objective_or_training_regime`,
  `artifact_version`: nonempty free text.
- `represented_family`: `true` or `false` (whether this calibration/test
  agent's family is otherwise represented in the reference library --
  irrelevant, but still required, for `reference`-split rows).
- `seed`: the training/generation seed for that artifact.

This file is **optional**. J2 runs correctly with only
`reference_agents.csv`, exactly as before; `agent_registry.csv` only adds
metadata and calibration/test-agent bookkeeping. When present, it is
validated; when absent, nothing about it is required or assumed.

**Legacy `held_out` split**: an older registry may use `split == "held_out"`
instead of `calibration`/`test`. This is never silently reassigned to
either (that would risk leakage) -- rulereveal reports that such rows
require explicit reassignment before calibration/test analysis can run,
while a reference-only (or otherwise legacy-agnostic) delivery keeps
validating normally.

## Optional: `evaluation_actions.csv`

One file per domain, at `matrices/<run_id>/<domain>/candidate/evaluation_actions.csv`
(candidate bank only -- never a deployment bank): calibration/test agents'
chosen actions on the candidate bank's menus, same labeled-matrix shape as
`actions.csv` (first column `agent_id`, remaining columns menu IDs), but
restricted to agents registered `calibration` or `test` in
`agent_registry.csv` for that domain. A partial menu-id column set (a
subset of the candidate bank's menus) is valid -- novelty only needs
signatures for menus actually selected by RuleReveal.

This file is **optional** and independent of `reference_agents.csv`/
`actions.csv` -- you may deliver reference agents first and calibration/test
agents later.

## Optional: `evaluation_deployment_regret.csv`

One file per domain per deployment bank, at
`matrices/<run_id>/<domain>/{matched_deployment,shifted_deployment}/evaluation_deployment_regret.csv`:
calibration/test agents' own normalized regret on that one deployment
bank's full menu set (never a partial subset -- computing an agent's mean
deployment regret requires every menu in the bank). Same shape and `[0, 1]`
bound as `regret.csv`.

rulereveal computes predicted regret (from the tied-nearest reference
agents' own mean deployment regret) and prediction error itself from this
file plus `evaluation_actions.csv` -- **you do not need to precompute or
send predictions for calibration/test agents.** A legacy `heldout_predictions.csv`
(older deliveries only, one row per held-out agent with precomputed
`predicted_regret`/`actual_regret`/`prediction_error`) is still accepted for
backward compatibility, but is never required and never consulted when
`evaluation_actions.csv`/`evaluation_deployment_regret.csv` are present.

## Optional: `raw_regret.csv`

A second regret file per bank, alongside `regret.csv`, with the identical
label contract (first column `agent_id`, remaining columns that bank's
menu IDs, same order as `actions.csv`):

    agent_id,MENU-001,MENU-002
    AGENT-001,0.0,4.5
    AGENT-002,12.0,4.5

Defined as `raw_regret = best_feasible_utility - selected_action_utility`
(see `rulereveal.oracle` and `menu_summary.csv`'s `best_feasible_utility`/
`worst_feasible_utility` columns, produced by the menu-bank generator).
Values must be numeric, finite, and **nonnegative** -- unlike `regret.csv`,
there is no `[0, 1]` bound (raw regret is an unnormalized utility gap).

`regret.csv`'s values remain `normalized_regret = raw_regret /
(best_feasible_utility - worst_feasible_utility)`, 0 when that denominator
is 0. **When both `raw_regret.csv` and `regret.csv` are present for a
bank, J2 cross-checks this relationship** against that bank's own
`menu_summary.csv` and rejects any inconsistency.

This file is **optional** ("preferably six raw-regret matrices") --
`regret.csv` alone remains a complete, valid delivery.

## One tiny example (2 agents, 3 menus, one bank)

    reference_agents.csv:
        agent_index,agent_id,agent_family,current_prior
        0,AGENT-001,linear,0.5
        1,AGENT-002,greedy,0.5

    subset/candidate/actions.csv:
        agent_id,SUB-CAND-000001,SUB-CAND-000002,SUB-CAND-000003
        AGENT-001,subset:I1,subset:I2|I3,subset:I1
        AGENT-002,subset:I2,subset:I2|I3,subset:I1

    subset/candidate/regret.csv:
        agent_id,SUB-CAND-000001,SUB-CAND-000002,SUB-CAND-000003
        AGENT-001,0.0,0.2,0.0
        AGENT-002,0.3,0.2,0.0

Agent 1 and agent 2 disagree on menu `SUB-CAND-000001` only (`subset:I1`
vs. `subset:I2`); their regret differs on `SUB-CAND-000001` and
`SUB-CAND-000002`.

## Validation requirements (enforced by `rulereveal.j2_data`)

`load_rule_reveal_data(menu_run_dir, matrix_run_dir)` performs hard
structural loading (missing files, malformed CSVs, empty action cells,
out-of-range regret, NaN/Inf) -- these fail immediately, file by file.

`validate_rule_reveal_data(data)` then checks, across all six banks and
both domains at once (accumulating every problem found, not just the
first):

- Agent ordering and priors (`reference_agents.csv` schema above).
- `actions.csv` agent/menu labels exactly match `reference_agents.csv` and
  that bank's `menus.csv` (order included); `regret.csv` labels exactly
  match that same bank's `actions.csv`.
- Every action cell's canonical-ID format: correct `subset:`/`schedule:`
  prefix for the domain, nonempty non-whitespace `|`-separated components
  with no duplicates, subset components in sorted order, and every
  component actually present in that specific menu's real
  `item_id`/`job_id` set (read from that bank's `items.csv`/`jobs.csv`).
- `actions.csv` / `regret.csv` shapes against `(num_agents, num_menus)`
  for each of the six banks, and against each other.
- Candidate `menu_embeddings.csv` (produced by the menu-bank generator, not
  by you) is present and its menu order matches candidate `menus.csv`.
- The matrix run's directory name matches the menu run's `run_id`; if
  `matrix_run_dir/manifest.json` exists, its `run_id` /
  `full_config_hash` are cross-checked too (this file is optional --
  nothing here requires you to produce one).

Any failure raises `rulereveal.validation.ValidationError` with every
problem listed; nothing is silently repaired, reordered, or normalized.

## Coverage bitset reconstruction (for J3)

`rulereveal.j2.build_pair_index(num_agents)` defines the canonical
unordered-agent-pair ordering: `for i in range(L): for j in range(i+1, L):`
-- pair `k` in that iteration is `pair_bit_index k`. J2's
`menu_coverage.csv` stores, per candidate menu, a decimal string
(`coverage_bitset_decimal`) whose bit `k` is 1 iff that menu separates pair
`k`. To reconstruct in Python:

    from rulereveal.j2 import build_pair_index
    pairs = build_pair_index(num_agents)  # pairs[k] == (i, j) for pair_bit_index k
    bitset = int(coverage_bitset_decimal_string)
    is_separated = bool(bitset & (1 << k))

Bitsets are plain Python `int` (arbitrary precision) both in memory and as
decimal text in the CSV -- never a fixed-width integer type, so no bit is
ever lost regardless of `num_agents`.
