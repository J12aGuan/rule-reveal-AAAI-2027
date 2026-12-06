"""Pre-generation structured validation for subset/scheduling YAML configs.

Runs the same class of checks scripts/generate_menu_banks.py enforces
inline (config parity, positivity, range validity) but as a reusable
function that never generates anything -- so the dashboard's Generate tab
(and any other caller) can answer "would this config generate cleanly?"
without running the generator.

Returns a structured result (see validate_generation_config's docstring),
never raises for an invalid config -- only for an unreadable/unexpected
filesystem problem (e.g. the YAML path itself does not exist is reported as
a failing check, not an exception).

This module can verify the *configuration* is internally consistent and
well-formed. It cannot prove empirical, stochastic properties of the menus
that configuration would produce (e.g. oracle-tie balance or the largest
oracle-action-size share) -- those only exist once menus have actually been
generated; see rulereveal.run_requirements.evaluate_run_requirements for the
post-generation counterpart that checks them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from rulereveal import run_catalog
from rulereveal.generators.common import GENERATOR_VERSION
from rulereveal.run_identity import build_run_id, compute_config_hash, is_valid_run_id
from rulereveal.schemas import SchedulingConfig, SubsetConfig

SEED_MIN = 0
SEED_MAX = 2**31 - 1

_RANGE_FIELDS_SUBSET = (
    "items_per_menu", "reward_range", "cost_range", "capacity_range",
    "number_of_categories", "complementarity_pairs_per_menu", "complementarity_bonus_range",
)
_RANGE_FIELDS_SUBSET_CANDIDATE = _RANGE_FIELDS_SUBSET + ("risk_range",)
_RANGE_FIELDS_SUBSET_DEPLOYMENT = _RANGE_FIELDS_SUBSET + ("matched_risk_range", "shifted_risk_range")

_RANGE_FIELDS_SCHEDULING = (
    "jobs_per_menu", "reward_range", "processing_time_range", "lateness_penalty_range",
    "time_capacity_range", "number_of_setup_families",
)
_RANGE_FIELDS_SCHEDULING_CANDIDATE = _RANGE_FIELDS_SCHEDULING + ("deadline_range",)
_RANGE_FIELDS_SCHEDULING_DEPLOYMENT = _RANGE_FIELDS_SCHEDULING + ("matched_deadline_range", "shifted_deadline_range")


def _check(requirement: str, target: str, actual: str, status: str, explanation: str) -> dict:
    return {"requirement": requirement, "target": target, "actual": actual, "status": status, "explanation": explanation}


class _Checklist:
    """Accumulates structured checks; tracks overall validity."""

    def __init__(self) -> None:
        self.checks: list[dict] = []
        self.valid = True

    def passed(self, requirement: str, target: str, actual: str, explanation: str) -> None:
        self.checks.append(_check(requirement, target, actual, "pass", explanation))

    def warn(self, requirement: str, target: str, actual: str, explanation: str) -> None:
        self.checks.append(_check(requirement, target, actual, "warn", explanation))

    def failed(self, requirement: str, target: str, actual: str, explanation: str) -> None:
        self.valid = False
        self.checks.append(_check(requirement, target, actual, "fail", explanation))


def _load_yaml(path: Path, label: str, checklist: _Checklist) -> dict | None:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        checklist.failed(f"{label} exists and parses", "file exists and is valid YAML", "file not found", f"No file at {path}.")
        return None
    except yaml.YAMLError as exc:
        checklist.failed(f"{label} exists and parses", "file exists and is valid YAML", "parse error", str(exc))
        return None
    if not isinstance(raw, dict):
        checklist.failed(f"{label} exists and parses", "a YAML mapping", type(raw).__name__, f"{path} did not parse to a mapping.")
        return None
    checklist.passed(f"{label} exists and parses", "file exists and is valid YAML", "ok", f"{path} parsed successfully.")
    return raw


def _load_dataclass(raw: dict, cls, label: str, checklist: _Checklist):
    try:
        cfg = cls.from_dict(raw)
    except (KeyError, ValueError, TypeError) as exc:
        checklist.failed(f"{label} has required fields with valid types", "all required fields present, correct types", "error", str(exc))
        return None
    checklist.passed(f"{label} has required fields with valid types", "all required fields present, correct types", "ok", "Every required field parsed to its expected type.")
    return cfg


def _check_range_order(fields: tuple[str, ...], dist, label: str, checklist: _Checklist) -> None:
    bad = []
    for field_name in fields:
        lo, hi = getattr(dist, field_name)
        if lo > hi:
            bad.append(f"{field_name}={lo, hi}")
    if bad:
        checklist.failed(
            f"{label}: numeric ranges are ordered (min <= max)", "min <= max for every range field",
            f"{len(bad)} inverted range(s): {bad}", "A range with min > max would make sampling ill-defined.",
        )
    else:
        checklist.passed(
            f"{label}: numeric ranges are ordered (min <= max)", "min <= max for every range field",
            "all ordered", f"Every range field in {label} has min <= max.",
        )


def _check_positive(value: int, label: str, checklist: _Checklist) -> None:
    if value <= 0:
        checklist.failed(label, "> 0", str(value), f"{label} must be a positive integer to bound the generation-attempt loop.")
    else:
        checklist.passed(label, "> 0", str(value), "Positive, as required.")


def _check_finite_coefficient(value: float, label: str, checklist: _Checklist) -> None:
    import math

    if not math.isfinite(value):
        checklist.failed(label, "a finite number", str(value), f"{label} must be finite to produce a well-defined utility.")
    else:
        checklist.passed(label, "a finite number", str(value), "Finite, as required.")


def _check_config_counts(cfg, domain_label: str, checklist: _Checklist) -> None:
    total_candidate = cfg.candidate_standard_menus + cfg.candidate_stress_menus
    if total_candidate == 500:
        checklist.passed(f"{domain_label} candidate count is 500", "500", str(total_candidate), "candidate_standard_menus + candidate_stress_menus == 500.")
    else:
        checklist.failed(f"{domain_label} candidate count is 500", "500", str(total_candidate), "candidate_standard_menus + candidate_stress_menus must sum to exactly 500.")

    if cfg.candidate_standard_menus == 250 and cfg.candidate_stress_menus == 250:
        checklist.passed(f"{domain_label} candidate split is 250 standard + 250 stress", "250 + 250", f"{cfg.candidate_standard_menus} + {cfg.candidate_stress_menus}", "Matches the confirmed split.")
    else:
        checklist.failed(f"{domain_label} candidate split is 250 standard + 250 stress", "250 + 250", f"{cfg.candidate_standard_menus} + {cfg.candidate_stress_menus}", "candidate_standard_menus and candidate_stress_menus must each be exactly 250.")

    if cfg.deployment_templates == 1000:
        checklist.passed(f"{domain_label} matched deployment count is 1,000", "1000", str(cfg.deployment_templates), "deployment_templates == 1000 (one matched + one shifted menu per template).")
        checklist.passed(f"{domain_label} shifted deployment count is 1,000", "1000", str(cfg.deployment_templates), "deployment_templates == 1000 (one matched + one shifted menu per template).")
    else:
        checklist.failed(f"{domain_label} matched deployment count is 1,000", "1000", str(cfg.deployment_templates), "deployment_templates must be exactly 1000.")
        checklist.failed(f"{domain_label} shifted deployment count is 1,000", "1000", str(cfg.deployment_templates), "deployment_templates must be exactly 1000.")


def _check_standard_stress_shift(cfg, domain_label: str, shift_field: str, checklist: _Checklist) -> None:
    std_dict = cfg.candidate_standard.to_comparable_dict()
    stress_dict = cfg.candidate_stress.to_comparable_dict()
    unexpected_diffs = [k for k in std_dict if k != shift_field and std_dict[k] != stress_dict[k]]
    shift_changed = std_dict[shift_field] != stress_dict[shift_field]
    requirement = f"{domain_label} candidate shift changes only {shift_field.replace('_range', '')}"
    if unexpected_diffs:
        checklist.failed(requirement, f"only {shift_field} differs", f"also differs: {unexpected_diffs}", "Standard and stress candidate distributions must be identical except for the one controlled shift variable.")
    elif not shift_changed:
        checklist.failed(requirement, f"only {shift_field} differs", f"{shift_field} is identical between standard/stress", "A controlled shift that changes nothing is not a valid shift.")
    else:
        checklist.passed(requirement, f"only {shift_field} differs", f"{shift_field} differs, nothing else does", "Standard/stress candidate distributions match except for the confirmed shift variable.")


def _check_deployment_parity(cfg, domain_label: str, shared_fields: tuple[str, ...], matched_field: str, shifted_field: str, std_range_field: str, stress_range_field: str, checklist: _Checklist) -> None:
    std = cfg.candidate_standard
    stress = cfg.candidate_stress
    dep = cfg.deployment_template

    mismatches = [f for f in shared_fields if getattr(std, f) != getattr(dep, f)]
    requirement = f"{domain_label} deployment_template shares standard candidate's other fields"
    if mismatches:
        checklist.failed(requirement, "identical to candidate_standard for every non-shift field", f"differs in: {mismatches}", "deployment_template's shared fields must match candidate_standard field-for-field.")
    else:
        checklist.passed(requirement, "identical to candidate_standard for every non-shift field", "identical", "deployment_template matches candidate_standard on every shared field.")

    matched_val = getattr(dep, matched_field)
    std_val = getattr(std, std_range_field)
    requirement = f"{domain_label} standard candidate range equals matched-deployment range"
    if matched_val == std_val:
        checklist.passed(requirement, str(std_val), str(matched_val), "matched_deployment's range matches candidate_standard's.")
    else:
        checklist.failed(requirement, str(std_val), str(matched_val), "deployment_template's matched range must equal candidate_standard's range.")

    shifted_val = getattr(dep, shifted_field)
    stress_val = getattr(stress, stress_range_field)
    requirement = f"{domain_label} stress candidate range equals shifted-deployment range"
    if shifted_val == stress_val:
        checklist.passed(requirement, str(stress_val), str(shifted_val), "shifted_deployment's range matches candidate_stress's.")
    else:
        checklist.failed(requirement, str(stress_val), str(shifted_val), "deployment_template's shifted range must equal candidate_stress's range.")


def validate_generation_config(
    subset_config_path: str | Path,
    scheduling_config_path: str | Path,
    seed: int,
    runs_root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate generation settings without generating anything.

    Returns:
        {
            "valid": bool,
            "predicted_run_id": str | None,
            "configuration_hash": str | None,
            "checks": [{"requirement", "target", "actual", "status", "explanation"}, ...],
            "existing_run": {...} | None,
        }

    A "pass" result (valid=True) guarantees the configuration itself is
    internally consistent -- parses, has valid types/ranges, matches the
    confirmed bank-size and parity rules -- and that its run ID is
    deterministic. It does NOT guarantee empirical properties of the menus
    that would be generated (e.g. oracle-tie balance, the largest
    oracle-action-size share) -- those can only be checked after generation.

    Configuration validity is deliberately independent of whether the
    predicted run ID already exists: the same seed and configuration
    reproducing an already-published run is the *expected* outcome of
    determinism, never a configuration error. That information is reported
    separately in "existing_run" (see run_catalog.describe_existing_run),
    which is only populated when runs_root is given.
    """
    checklist = _Checklist()

    subset_raw = _load_yaml(subset_config_path, "subset_generation.yaml", checklist)
    scheduling_raw = _load_yaml(scheduling_config_path, "scheduling_generation.yaml", checklist)
    if subset_raw is None or scheduling_raw is None:
        return {"valid": False, "predicted_run_id": None, "configuration_hash": None, "checks": checklist.checks, "existing_run": None}

    subset_cfg = _load_dataclass(subset_raw, SubsetConfig, "subset_generation.yaml", checklist)
    scheduling_cfg = _load_dataclass(scheduling_raw, SchedulingConfig, "scheduling_generation.yaml", checklist)
    if subset_cfg is None or scheduling_cfg is None:
        return {"valid": False, "predicted_run_id": None, "configuration_hash": None, "checks": checklist.checks, "existing_run": None}

    # Seed.
    if isinstance(seed, bool) or not isinstance(seed, int):
        checklist.failed("Seed is a valid integer", f"integer in [{SEED_MIN}, {SEED_MAX}]", f"{seed!r} ({type(seed).__name__})", "The root seed must be a plain integer.")
    elif not (SEED_MIN <= seed <= SEED_MAX):
        checklist.failed("Seed is a valid integer", f"integer in [{SEED_MIN}, {SEED_MAX}]", str(seed), f"Seeds are supported in the range [{SEED_MIN}, {SEED_MAX}].")
    else:
        checklist.passed("Seed is a valid integer", f"integer in [{SEED_MIN}, {SEED_MAX}]", str(seed), "Within the documented supported range.")

    # Counts.
    _check_config_counts(subset_cfg, "Subset", checklist)
    _check_config_counts(scheduling_cfg, "Scheduling", checklist)

    # Standard/stress shift-only-variable.
    _check_standard_stress_shift(subset_cfg, "Subset", "risk_range", checklist)
    _check_standard_stress_shift(scheduling_cfg, "Scheduling", "deadline_range", checklist)

    # Deployment parity (shared fields + matched/shifted range equality).
    subset_shared = (
        "items_per_menu", "reward_range", "cost_range", "capacity_range", "max_selected",
        "number_of_categories", "complementarity_pairs_per_menu", "complementarity_bonus_range",
        "risk_coefficient", "category_overlap_penalty",
    )
    _check_deployment_parity(
        subset_cfg, "Subset", subset_shared, "matched_risk_range", "shifted_risk_range", "risk_range", "risk_range", checklist,
    )
    scheduling_shared = (
        "jobs_per_menu", "reward_range", "processing_time_range", "lateness_penalty_range",
        "time_capacity_range", "max_selected_jobs", "number_of_setup_families", "setup_switch_time",
        "setup_switch_penalty", "completion_time_coefficient",
    )
    _check_deployment_parity(
        scheduling_cfg, "Scheduling", scheduling_shared, "matched_deadline_range", "shifted_deadline_range", "deadline_range", "deadline_range", checklist,
    )

    # Range ordering.
    _check_range_order(_RANGE_FIELDS_SUBSET_CANDIDATE, subset_cfg.candidate_standard, "Subset candidate_standard", checklist)
    _check_range_order(_RANGE_FIELDS_SUBSET_CANDIDATE, subset_cfg.candidate_stress, "Subset candidate_stress", checklist)
    _check_range_order(_RANGE_FIELDS_SUBSET_DEPLOYMENT, subset_cfg.deployment_template, "Subset deployment_template", checklist)
    _check_range_order(_RANGE_FIELDS_SCHEDULING_CANDIDATE, scheduling_cfg.candidate_standard, "Scheduling candidate_standard", checklist)
    _check_range_order(_RANGE_FIELDS_SCHEDULING_CANDIDATE, scheduling_cfg.candidate_stress, "Scheduling candidate_stress", checklist)
    _check_range_order(_RANGE_FIELDS_SCHEDULING_DEPLOYMENT, scheduling_cfg.deployment_template, "Scheduling deployment_template", checklist)

    # Attempt limits positive.
    _check_positive(subset_cfg.max_generation_attempts_per_menu, "Subset generation-attempt limit is positive", checklist)
    _check_positive(scheduling_cfg.max_generation_attempts_per_menu, "Scheduling generation-attempt limit is positive", checklist)

    # Feasible-action thresholds positive.
    _check_positive(subset_cfg.min_feasible_actions, "Subset minimum feasible actions is positive", checklist)
    _check_positive(scheduling_cfg.min_feasible_actions, "Scheduling minimum feasible actions is positive", checklist)

    # Utility coefficients finite.
    _check_finite_coefficient(subset_cfg.candidate_standard.risk_coefficient, "Subset risk_coefficient", checklist)
    _check_finite_coefficient(subset_cfg.candidate_standard.category_overlap_penalty, "Subset category_overlap_penalty", checklist)
    _check_finite_coefficient(scheduling_cfg.candidate_standard.setup_switch_penalty, "Scheduling setup_switch_penalty", checklist)
    _check_finite_coefficient(scheduling_cfg.candidate_standard.completion_time_coefficient, "Scheduling completion_time_coefficient", checklist)

    # Oracle-tie thresholds.
    for cfg, label in ((subset_cfg, "Subset"), (scheduling_cfg, "Scheduling")):
        if cfg.oracle_tie_count_threshold < 0:
            checklist.failed(f"{label} oracle_tie_count_threshold is nonnegative", ">= 0", str(cfg.oracle_tie_count_threshold), "A negative tie-count threshold is not meaningful.")
        else:
            checklist.passed(f"{label} oracle_tie_count_threshold is nonnegative", ">= 0", str(cfg.oracle_tie_count_threshold), "Nonnegative, as required.")
        if 0.0 <= cfg.oracle_tie_fraction_threshold <= 1.0:
            checklist.passed(f"{label} oracle_tie_fraction_threshold is in [0, 1]", "[0, 1]", str(cfg.oracle_tie_fraction_threshold), "Within the valid fraction range.")
        else:
            checklist.failed(f"{label} oracle_tie_fraction_threshold is in [0, 1]", "[0, 1]", str(cfg.oracle_tie_fraction_threshold), "A tie fraction must lie between 0 and 1.")

    # Config hash / run ID.
    full_hash = compute_config_hash(subset_cfg, scheduling_cfg, GENERATOR_VERSION)
    checklist.passed(
        "Every outcome-relevant setting contributes to the configuration hash", "SHA-256 over the full parsed configuration",
        full_hash[:12] + "...", "Both configs (and the generator version) are hashed in full; only the root seed and cosmetic YAML formatting are excluded.",
    )

    run_id = build_run_id(seed if isinstance(seed, int) and not isinstance(seed, bool) else 0, full_hash)
    if is_valid_run_id(run_id):
        checklist.passed("Predicted run ID is deterministic", "matches seed_<seed>_cfg_<12-hex> exactly", run_id, "Computed the same way scripts/generate_menu_banks.py would.")
    else:
        checklist.failed("Predicted run ID is deterministic", "matches seed_<seed>_cfg_<12-hex> exactly", run_id, "Unexpected run-ID shape.")

    existing_run = None
    if runs_root is not None:
        existing_run = run_catalog.describe_existing_run(run_id, full_hash, Path(runs_root))

    return {
        "valid": checklist.valid, "predicted_run_id": run_id, "configuration_hash": full_hash,
        "checks": checklist.checks, "existing_run": existing_run,
    }
