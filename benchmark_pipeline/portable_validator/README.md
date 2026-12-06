# Portable validator: matrix delivery contract

This folder is everything you need to produce the matrices J2 (RuleReveal's
menu-selection distance/pair-weight step) consumes -- without access to
the RuleReveal repository itself. You do not need to install RuleReveal,
clone its repo, or run any of its code.

## What the menu-generation side supplies

For one run (identified by a `run_id` like `seed_2027_cfg_c5a55ba90d86`),
The menu-generation side supplies a generated-run folder containing, for each of six
domain/bank combinations, `menus.csv` plus `items.csv` (subset) or
`jobs.csv` (scheduling) -- the menus your agents choose from. This is
**not** shipped inside `portable_validator/` (it can be hundreds of menus
per bank); it is supplied separately, alongside the exact
`run_id` string you must use.

## What you return

A `matrices/<run_id>/` folder with **exactly 14 required files**:

    matrices/<run_id>/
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

(1 `reference_agents.csv` + 1 `manifest.json` + 6 `actions.csv` + 6
`regret.csv` = 14 required files.) See `expected_structure.txt` for the
plain-text version and `J2_DATA_CONTRACT.md` for the full formal contract
-- this README is the practical walkthrough; that file is the precise
reference.

**`manifest.json` is required (matrix provenance).** It's a small JSON
file recording the exact menu run this delivery was produced against
(`run_id`, `full_config_hash`, a `matrix_schema_version`, and when you
generated it), so a stale export can never be silently mistaken for a
fresh one if the menu run is ever regenerated under the same `run_id`. See
"Required: `manifest.json`" in `J2_DATA_CONTRACT.md` for the exact schema
and a copy-pasteable example. `validate_handoff.py` checks this file for
you.

**Several more files are optional but recommended once available**: one
shared `agent_registry.csv` (richer per-agent metadata; `split` is
`reference`, `calibration`, or `test` -- see below), per bank
`raw_regret.csv` (unnormalized `best_feasible_utility -
selected_action_utility`, alongside `regret.csv`'s normalized `[0, 1]`
version), and `evaluation_actions.csv` / `evaluation_deployment_regret.csv`
(calibration/test agents' own behavior for the novelty/abstention-threshold
workflow). None of these are required for J2 to run -- see "Optional:
`agent_registry.csv`" / "Optional: `evaluation_actions.csv`" / "Optional:
`evaluation_deployment_regret.csv`" / "Optional: `raw_regret.csv`" in
`J2_DATA_CONTRACT.md` for the exact schemas. `validate_handoff.py` checks
all of them when present and is silent about them when absent.

**Reference agents may arrive first, calibration/test agents later.**
`reference` agents feed menu selection; `calibration` agents are used only
to select an abstention threshold (never menu selection); `test` agents are
used only for final evaluation after that threshold is frozen. rulereveal
computes calibration/test agents' predicted regret, prediction error, and
novelty itself from `evaluation_actions.csv`/`evaluation_deployment_regret.csv`
-- you never need to precompute or send predictions for them.

**Use `<run_id>` exactly as given** -- it is both the directory name here
and how J2 confirms your delivery matches the supplied menus. A typo
or a different run's ID will be rejected outright.

## Core rules

- **Rows are agents, columns are menus** in both `actions.csv` and
  `regret.csv`. There is no separate `menu_ids.csv` -- the menu IDs *are*
  the column headers.
- **First column is `agent_id`**, and its values (in row order) must
  exactly match `reference_agents.csv`'s `agent_id` column, in that exact
  order. Do not reorder rows relative to `reference_agents.csv`.
- **Remaining headers are the exact menu IDs** from the supplied `menus.csv` that
  supplied for that specific domain/bank -- not a template, not
  renumbered, not reordered. Copy them exactly (same set, same order as
  that `menus.csv`'s own row order).
- **Regret must be numeric, finite, and in `[0, 1]`** in every cell -- no
  blanks, no `NaN`, no negative or >1 values.
- **Subset selection is order-invariant.** The choice `[item_3, item_1,
  item_5]` and the choice `[item_5, item_3, item_1]` are the *same*
  selection and must produce the *same* canonical string:
  `subset:item_1|item_3|item_5` (item IDs sorted, joined with `|`).
- **Scheduling is order-sensitive.** The choice `[job_1, job_2, job_3]`
  and the choice `[job_1, job_3, job_2]` are *different* schedules and
  must produce *different* canonical strings:
  `schedule:job_1|job_2|job_3` vs. `schedule:job_1|job_3|job_2` (job IDs
  kept in the order chosen, joined with `|`, never sorted).
- **Canonical IDs live inside the `actions.csv` cells themselves** -- that
  string *is* the exported action, nothing else needs to accompany it.
- **J2 only ever compares these strings with exact (binary) equality.**
  Same string = same action; different string = different action. There
  is no partial credit or similarity scoring at this layer.
- **J2 does not calculate actions or regret.** You choose the action and
  compute the regret (using the approved utility/evaluator design); J2
  only loads, validates, and compares what you already computed.

## The sorting rule, precisely

Subset item IDs are sorted with plain Python/lexicographic string order
(by character, not by numeric value). This means:

    sorted(["item_1", "item_2", "item_10"]) == ["item_1", "item_10", "item_2"]

`item_10` sorts *before* `item_2`, because `'1' < '2'` at the first
differing character -- this is not a bug, and it does not affect
correctness (the same set always produces the same sorted string), but if
you sort with a "natural" numeric-aware comparator instead, you will get a
*different* string than `canonicalize_subset_action` would, and two
otherwise-identical selections could then look like different actions.
**Use `canonicalize_subset_action` (below) rather than writing your own
sort**, to guarantee you match exactly.

## Reserved characters

An item/job ID must not contain `|` or `:`, must not be empty or
whitespace-only, and must not have leading/trailing whitespace. These are
rejected outright by the validator -- fix the source ID, don't try to
escape or strip it yourself.

## `action_canonicalization.py`

A small, self-contained Python module (standard library only, no
repository imports) with the exact functions used to build and check
canonical IDs:

```python
from action_canonicalization import canonicalize_subset_action, canonicalize_scheduling_action

canonicalize_subset_action(["item_3", "item_1", "item_5"])
# -> "subset:item_1|item_3|item_5"

canonicalize_scheduling_action(["job_1", "job_3", "job_2"])
# -> "schedule:job_1|job_3|job_2"
```

Both raise `ValueError` with a clear message if given an empty list, a
duplicated ID, or an ID containing a reserved character. Use these
directly when you write `actions.csv` -- don't hand-format the strings,
so you can't accidentally drift from the sorting/format rule above. There
is also `validate_canonical_action(action_id, domain, valid_choice_ids=None)`
if you want to double-check an ID you already built.

This file is byte-for-byte identical to the one J2 itself uses
internally (this is enforced by an automated test in the RuleReveal
repository), so there is no risk of the rules here silently drifting from
what J2 actually validates.

## `reference_agents_template.csv`

A blank starting point for `reference_agents.csv`:

    agent_index,agent_id,agent_family,current_prior

- `agent_index`: consecutive integers starting at 0, in row order.
- `agent_id`: unique, nonempty -- this is what your `actions.csv`/
  `regret.csv` first column must match.
- `agent_family`: nonempty free text (e.g. `linear`, `greedy`).
- `current_prior`: numeric, nonnegative, and must sum to 1 across all
  rows (within `1e-6`).

## Validating before you send it back

Run the standalone validator (no RuleReveal installation needed -- Python
standard library only):

```bash
python validate_handoff.py \
    --matrix-run-dir /path/to/matrices/<run_id> \
    --menu-run-dir /path/to/generated/run/<run_id>
```

`--menu-run-dir` is the supplied generated-run folder (the one
with `menus.csv`/`items.csv`/`jobs.csv` per bank) -- the validator needs
it to confirm your menu headers and item/job references are exactly
right, not just well-formed. It never modifies, reorders, or normalizes
anything; it only reports problems, all of them at once, not just the
first. Exit code `0` means valid; nonzero means invalid (fix everything
listed and re-run).

## Usage walkthrough

1. The menu-generation side supplies a `run_id` and a generated-run folder.
2. For each of the six domain/bank combinations, read that bank's
   `menus.csv` (and `items.csv`/`jobs.csv`) to know what menus and
   items/jobs exist.
3. Run your agents; for each (agent, menu), build the canonical action ID
   with `canonicalize_subset_action` / `canonicalize_scheduling_action`
   and compute regret with the approved evaluator.
4. Write `reference_agents.csv` and the six `actions.csv`/`regret.csv`
   pairs under `matrices/<run_id>/...` (see "What you return" above).
5. Run `validate_handoff.py`. Fix anything it reports; re-run until it
   prints `VALID`.
6. Fill in `DELIVERY_CHECKLIST.md` and send the `matrices/<run_id>/`
   folder back.

## Common errors

- **"actions.csv menu-id columns do not exactly match ... expected menu
  order"**: your column headers are a template's IDs, or reordered, or
  from the wrong bank. Copy `menus.csv`'s `menu_id` column exactly, in
  its own `bank_menu_index` order.
- **"agent_id column does not exactly match reference_agents.csv
  order"**: a row is missing, extra, duplicated, or your agent rows are
  in a different order than `reference_agents.csv`.
- **"subset components must be sorted"**: you wrote a subset action ID by
  hand (or with your own sort) instead of calling
  `canonicalize_subset_action`.
- **"unknown component(s)"**: the action references an item/job ID that
  isn't actually on that menu (check you're reading the right menu's
  `items.csv`/`jobs.csv`).
- **"regret.csv value ... is outside [0, 1]"**: regret must be a
  probability-like value in `[0, 1]`, not raw utility or loss.
- **"duplicate menu-id column headers"**: two columns in one file have
  the identical header -- almost always a copy-paste mistake when
  assembling the CSV.
