"""Auto-selection of a menu-generation seed that passes every confirmed
default menu-bank requirement (see rulereveal.run_requirements).

Tries seeds sequentially starting from a user-supplied seed, reusing
rulereveal.generation_validation.validate_generation_config (the same
config parsing, hashing, and existing-run detection the Generate tab's
manual flow uses) so a searched-for seed is identified exactly the same
way a manually-typed one would be.

This only ever inspects menu banks (via evaluate_run_requirements) -- it
never reads matrices, agent data, or RuleReveal/baseline results, and never
overwrites or deletes a pre-existing run. A freshly generated candidate
that fails is deleted immediately (it was never a completed, user-visible
run -- just disposable scratch output of this search), which is a
different, narrower guarantee than the "existing runs are never deleted,
only archived" rule that governs runs a user has actually kept.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

from rulereveal import run_catalog
from rulereveal.generation_runner import generate_run
from rulereveal.generation_validation import validate_generation_config
from rulereveal.run_requirements import evaluate_run_requirements

MAX_AUTO_SEED_ATTEMPTS = 25


class SeedSearchCancelled(Exception):
    """Raised when a cancel_check callback requests early termination."""


def _rebuild_catalogs(runs_root: Path, data_root: Path, previews_root: Path | None) -> None:
    records = run_catalog.discover_runs(runs_root)
    run_catalog.write_catalog(run_catalog.build_data_catalog(records), data_root / "catalog.json")
    if previews_root is not None:
        preview_catalog = run_catalog.build_preview_catalog(records, previews_root / "runs")
        run_catalog.write_catalog(preview_catalog, previews_root / "catalog.json")


def _failing_requirement_labels(requirements: dict[str, Any]) -> list[str]:
    labels = []
    for check in requirements["checks"]:
        if check["status"] != "fail":
            continue
        if check.get("bank"):
            labels.append(f"{check['domain']}/{check['bank']}: {check['requirement']}")
        elif check.get("domain"):
            labels.append(f"{check['domain']}: {check['requirement']}")
        else:
            labels.append(check["requirement"])
    return sorted(set(labels))


def auto_select_passing_seed(
    subset_config_path: str | Path,
    scheduling_config_path: str | Path,
    start_seed: int,
    data_root: str | Path,
    previews_root: str | Path | None = None,
    *,
    max_attempts: int = MAX_AUTO_SEED_ATTEMPTS,
    menus_per_preview: int = 5,
    on_attempt: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Try seeds start_seed, start_seed + 1, ... until one passes every
    confirmed default menu-bank requirement.

    Returns one of:
      - {"status": "config_invalid", "checks": [...]} -- the generation
        configuration itself is broken; every seed would fail identically,
        so this is reported immediately instead of looping.
      - {"status": "found", "seed": int, "run_id": str, "reused": bool,
         "attempts": int} -- reused=True means a pre-existing valid run at
        this seed already passed and nothing new was generated.
      - {"status": "exhausted", "start_seed": int, "attempts": int,
         "skipped": [{"seed": int, "reason": str}, ...]} -- no seed in the
        attempted range passed.

    Never raises for an ordinary exhausted search. Raises
    SeedSearchCancelled (before any generation begins) or lets
    rulereveal.generation_runner.GenerationCancelled propagate (mid
    generation) if cancel_check() becomes true -- callers should treat both
    the same way as a cancelled job.
    """
    data_root = Path(data_root)
    previews_root = Path(previews_root) if previews_root is not None else None
    runs_root = data_root / "runs"

    # The configuration itself (everything except the seed) is fixed across
    # every attempt -- if it is broken, every seed fails identically, so
    # check once instead of burning the whole attempt budget.
    probe = validate_generation_config(subset_config_path, scheduling_config_path, start_seed, runs_root=None)
    non_seed_failures = [c for c in probe["checks"] if c["status"] == "fail" and c["requirement"] != "Seed is a valid integer"]
    if non_seed_failures:
        return {"status": "config_invalid", "checks": probe["checks"]}

    skipped: list[dict] = []
    for i in range(max_attempts):
        if cancel_check is not None and cancel_check():
            raise SeedSearchCancelled("cancelled -- no seed was selected")
        seed = start_seed + i
        if on_attempt is not None:
            on_attempt(seed, i + 1)

        validation = validate_generation_config(subset_config_path, scheduling_config_path, seed, runs_root=runs_root)
        if not validation["valid"]:
            skipped.append({"seed": seed, "reason": "seed value itself is not supported (out of range)"})
            continue

        run_id = validation["predicted_run_id"]
        run_dir = runs_root / run_id
        existing = validation["existing_run"] or {"status": "none"}

        if existing["status"] in ("valid_identical", "frozen_identical"):
            requirements = evaluate_run_requirements(run_dir)
            if requirements["valid"]:
                return {"status": "found", "seed": seed, "run_id": run_id, "reused": True, "attempts": i + 1}
            skipped.append({"seed": seed, "reason": f"existing run fails: {', '.join(_failing_requirement_labels(requirements)) or 'requirements not met'}"})
            continue

        if existing["status"] in ("hash_mismatch", "corrupted"):
            # Never touched -- resolving this is a human decision, not part
            # of an automatic search.
            skipped.append({"seed": seed, "reason": existing["explanation"]})
            continue

        # existing["status"] == "none": nothing here yet. Generate a fast,
        # preview-free candidate to evaluate; delete it immediately if it
        # fails so the search never leaves clutter behind.
        generate_run(
            subset_config_path, scheduling_config_path, seed, output_dir=data_root,
            preview_output_dir=None, skip_previews=True, force=False, cancel_check=cancel_check,
        )
        requirements = evaluate_run_requirements(run_dir)
        if requirements["valid"]:
            if previews_root is not None:
                # generate_run detects run_dir already exists and only
                # renders previews for the already-published banks -- it
                # does not regenerate or duplicate any menu content.
                generate_run(
                    subset_config_path, scheduling_config_path, seed, output_dir=data_root,
                    preview_output_dir=previews_root, skip_previews=False, menus_per_preview=menus_per_preview,
                    force=False, cancel_check=cancel_check,
                )
            return {"status": "found", "seed": seed, "run_id": run_id, "reused": False, "attempts": i + 1}

        reason = ", ".join(_failing_requirement_labels(requirements)) or "requirements not met"
        shutil.rmtree(run_dir, ignore_errors=True)
        _rebuild_catalogs(runs_root, data_root, previews_root)
        skipped.append({"seed": seed, "reason": f"failed: {reason}"})

    return {"status": "exhausted", "start_seed": start_seed, "attempts": max_attempts, "skipped": skipped}
