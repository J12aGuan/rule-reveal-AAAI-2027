# Custom deployment-menu weights

Empty by default. J2 uses a **uniform** deployment distribution
(`1 / number_of_deployment_menus`) unless you pass `--deployment-weights` to
`scripts/run_j2.py` pointing at a CSV in this directory (or anywhere else --
this directory is just the conventional place to keep them).

One file per (domain, deployment condition) pair, e.g.:

    subset_matched.csv
    subset_shifted.csv
    scheduling_matched.csv
    scheduling_shifted.csv

Schema (see `src/rulereveal/deployment_weights.py`):

    menu_index,menu_id,weight

Requirements (validated, never silently repaired):

- `menu_index` is consecutive integers starting at 0, matching that
  deployment bank's own `menus.csv` row order (from the menu-bank run,
  `data/generated/runs/<run_id>/<bank>/<domain>/menus.csv`).
- `menu_id` values are unique and match that same `menus.csv` exactly (no
  missing, no extra, no duplicates). This is unrelated to the matrix producer's
  `actions.csv`/`regret.csv` matrix contract (docs/J2_DATA_CONTRACT.md) --
  deployment weights are a RuleReveal-internal config, not something
  the matrix producer provides.
- `weight` is numeric and nonnegative.
- Weights sum to 1 within `DEPLOYMENT_WEIGHT_SUM_TOLERANCE` (see
  `src/rulereveal/deployment_weights.py`). A non-summing file is rejected,
  never auto-normalized -- use `normalize_deployment_weights()` explicitly
  if you want a normalized copy.

Matched-deployment and shifted-deployment weights are always separate
files and are never combined into one distance calculation. Subset and
scheduling weights are likewise always separate files.
