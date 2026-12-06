"""Presentation-only grouping, labeling, and summarization for the
pre-generation and post-generation structured validation results.

Every function here is a pure transform over the exact structured checks
already returned by rulereveal.generation_validation.validate_generation_config
and rulereveal.run_requirements.evaluate_run_requirements: it groups checks
into sections, adds plain-language display labels, sorts failures first,
and computes summary counts -- it never invents a status, never recomputes
a target/actual value, and never mutates a check's original
requirement/target/actual/status/explanation/domain/bank fields. The same
checks list always produces the same grouping and the same summary counts
(pass/warn/fail totals here are always a plain tally of the input checks'
own `status` field).

This module is deliberately dumb: if generation_validation.py or
run_requirements.py gains or removes a check, the only consequence here is
that check landing in the trailing "Other checks" bucket (for pre-generation)
or being dropped from the six-bank/oracle-comparison views (for
post-generation) until this module's section rules are updated -- it can
never silently flip a pass to a fail or vice versa.
"""

from __future__ import annotations

import re
from typing import Callable

from rulereveal.schemas import BANKS, DOMAINS

DOMAIN_LABELS: dict[str, str] = {"subset": "Subset selection", "scheduling": "Scheduling"}
BANK_LABELS: dict[str, str] = {
    "candidate": "Candidate", "matched_deployment": "Matched deployment", "shifted_deployment": "Shifted deployment",
}

# Known internal snake_case identifiers that show up inside check
# requirement/target/actual/explanation text, mapped to plain-language
# phrasing for the default visible view. Any *other* snake_case token is
# still humanized generically (underscores -> spaces) by humanize_label,
# so a new field added to the validators degrades gracefully instead of
# staying invisible-until-someone-updates-this-dict.
LABEL_OVERRIDES: dict[str, str] = {
    "candidate_standard": "standard candidate",
    "candidate_stress": "stress candidate",
    "deployment_template": "paired deployment template",
    "risk_range": "item-risk range",
    "deadline_range": "deadline range",
    "matched_risk_range": "matched item-risk range",
    "shifted_risk_range": "shifted item-risk range",
    "matched_deadline_range": "matched deadline range",
    "shifted_deadline_range": "shifted deadline range",
    "oracle_tie_count_threshold": "oracle tie count threshold",
    "oracle_tie_fraction_threshold": "oracle tie fraction threshold",
    "risk_coefficient": "risk coefficient",
    "category_overlap_penalty": "category overlap penalty",
    "setup_switch_penalty": "setup switch penalty",
    "completion_time_coefficient": "completion-time coefficient",
    "max_generation_attempts_per_menu": "generation-attempt limit",
    "min_feasible_actions": "minimum feasible actions",
}

_SNAKE_CASE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")


def humanize_label(text: str) -> str:
    """Replace internal snake_case identifiers in `text` with plain language.

    Known identifiers use LABEL_OVERRIDES; any other snake_case token found
    is generically humanized (underscores -> spaces). Never touches text
    that isn't a snake_case token (numbers, punctuation, ordinary words).
    """

    def _replace(match: re.Match) -> str:
        token = match.group(0)
        return LABEL_OVERRIDES.get(token, token.replace("_", " "))

    return _SNAKE_CASE_RE.sub(_replace, text)


def format_domain_bank(domain: str | None, bank: str | None) -> str:
    """Plain-language 'Domain — Bank' label, degrading gracefully for
    cross-bank checks (bank is None) or domain-agnostic checks (both None).
    """
    domain_label = DOMAIN_LABELS.get(domain, domain) if domain else None
    bank_label = BANK_LABELS.get(bank, bank) if bank else None
    if domain_label and bank_label:
        return f"{domain_label} — {bank_label}"
    if domain_label:
        return domain_label
    return "—"


def _display_check(check: dict) -> dict:
    """A copy of `check` with added display_* (humanized) fields; every
    original field (requirement/target/actual/status/explanation/domain/
    bank) is preserved verbatim for technical-detail disclosure and for
    any caller that depends on the original contract.
    """
    display = dict(check)
    display["display_requirement"] = humanize_label(check["requirement"])
    display["display_target"] = humanize_label(str(check["target"]))
    display["display_actual"] = humanize_label(str(check["actual"]))
    display["display_explanation"] = humanize_label(check["explanation"])
    display["display_domain_bank"] = format_domain_bank(check.get("domain"), check.get("bank"))
    return display


def _status_rank(status: str) -> int:
    return {"fail": 0, "warn": 1, "pass": 2}.get(status, 3)


def _summary_counts(checks: list[dict]) -> dict:
    total = len(checks)
    passed = sum(1 for c in checks if c["status"] == "pass")
    warned = sum(1 for c in checks if c["status"] == "warn")
    failed = sum(1 for c in checks if c["status"] == "fail")
    return {"total": total, "passed": passed, "warned": warned, "failed": failed}


def _needs_attention(checks: list[dict]) -> list[dict]:
    """Failing checks first, then warnings -- never passes. Original list
    order is preserved within each status tier (stable sort).
    """
    flagged = [c for c in checks if c["status"] in ("fail", "warn")]
    ordered = sorted(flagged, key=lambda c: _status_rank(c["status"]))
    return [_display_check(c) for c in ordered]


def _group_checks(checks: list[dict], sections: list[tuple[str, Callable[[dict], bool]]]) -> list[dict]:
    """Assign every check to the first matching section (in declaration
    order); any check matched by no rule lands in a trailing "Other
    checks" bucket instead of being silently dropped.
    """
    remaining = list(checks)
    grouped: list[dict] = []
    for title, predicate in sections:
        matched = [c for c in remaining if predicate(c)]
        remaining = [c for c in remaining if not predicate(c)]
        if not matched:
            continue
        display_checks = [_display_check(c) for c in matched]
        worst = min((_status_rank(c["status"]) for c in matched), default=2)
        grouped.append({
            "title": title,
            "checks": display_checks,
            "all_pass": worst == 2,
            "counts": _summary_counts(matched),
        })
    if remaining:
        display_checks = [_display_check(c) for c in remaining]
        worst = min((_status_rank(c["status"]) for c in remaining), default=2)
        grouped.append({
            "title": "Other checks",
            "checks": display_checks,
            "all_pass": worst == 2,
            "counts": _summary_counts(remaining),
        })
    return grouped


# --- Pre-generation section rules --------------------------------------------

def _pre_gen_sections() -> list[tuple[str, Callable[[dict], bool]]]:
    return [
        ("Configuration files", lambda c: (
            c["requirement"].endswith("exists and parses")
            or c["requirement"].endswith("has required fields with valid types")
        )),
        ("Bank structure", lambda c: (
            "candidate count is 500" in c["requirement"]
            or "candidate split is 250" in c["requirement"]
            or "matched deployment count" in c["requirement"]
            or "shifted deployment count" in c["requirement"]
        )),
        ("Distribution shifts", lambda c: (
            "candidate shift changes only" in c["requirement"]
            or "deployment_template shares standard candidate" in c["requirement"]
            or "standard candidate range equals matched-deployment range" in c["requirement"]
            or "stress candidate range equals shifted-deployment range" in c["requirement"]
        )),
        ("Parameter validity", lambda c: (
            "numeric ranges are ordered" in c["requirement"]
            or "generation-attempt limit is positive" in c["requirement"]
            or "minimum feasible actions is positive" in c["requirement"]
            or c["requirement"].endswith("risk_coefficient")
            or c["requirement"].endswith("category_overlap_penalty")
            or c["requirement"].endswith("setup_switch_penalty")
            or c["requirement"].endswith("completion_time_coefficient")
            or "oracle_tie_count_threshold" in c["requirement"]
            or "oracle_tie_fraction_threshold" in c["requirement"]
        )),
        ("Reproducibility", lambda c: (
            c["requirement"] == "Seed is a valid integer"
            or "configuration hash" in c["requirement"]
            or c["requirement"] == "Predicted run ID is deterministic"
        )),
    ]


def build_pregeneration_report(validation: dict) -> dict:
    """Group/label/summarize validate_generation_config()'s exact output.

    `validation` must be the dict returned by
    rulereveal.generation_validation.validate_generation_config -- this
    function reads it read-only and never recomputes any check.
    """
    checks = validation["checks"]
    counts = _summary_counts(checks)
    issues = counts["failed"] + counts["warned"]
    summary = {
        **counts,
        "valid": validation["valid"],
        "headline": f"{counts['passed']} of {counts['total']} checks passed",
        "message": (
            "Configuration is ready for generation." if validation["valid"]
            else f"{issues} issue{'s' if issues != 1 else ''} must be resolved before generation."
        ),
    }
    return {
        "summary": summary,
        "needs_attention": _needs_attention(checks),
        "sections": _group_checks(checks, _pre_gen_sections()),
        "predicted_run_id": validation["predicted_run_id"],
        "configuration_hash": validation["configuration_hash"],
        "existing_run": validation["existing_run"],
    }


# --- Post-generation section rules -------------------------------------------

_ORACLE_SHARE_REQUIREMENT = "Largest oracle-action-size share"
_PAIRED_ACTION_CHANGE_REQUIREMENT = "Paired oracle-action change rate"
_PAIRED_SIZE_CHANGE_REQUIREMENT = "Paired oracle-size change rate"
_EMPTY_ORACLE_SHARE_REQUIREMENT = "Empty-oracle share"


def _post_gen_sections() -> list[tuple[str, Callable[[dict], bool]]]:
    return [
        ("Bank sizes and composition", lambda c: c["requirement"] in (
            "Candidate menu count", "Candidate composition (standard + stress)",
            "Matched deployment menu count", "Shifted deployment menu count",
        )),
        ("Menu quality", lambda c: c["requirement"] in (
            "Minimum feasible subset actions", "Minimum feasible schedules", "Utility variation",
            "Excessive oracle ties", "Every accepted menu passes its per-menu requirements",
        )),
        # Oracle action-size balance, paired-deployment-shift, and
        # empty-oracle-share are intentionally excluded here -- each is
        # rendered once as its own dedicated comparison table (see
        # oracle_size_comparison / paired_deployment_shift / empty_oracle_share
        # below), never as repetitive per-domain/per-bank detail-section rows.
        ("Pairing and controlled shifts", lambda c: (
            "1:1 bijection" in c["requirement"] or "Complementarity pair identities" in c["requirement"]
        )),
        ("Integrity and reproducibility", lambda c: c["requirement"] in (
            "Manifest, checksums, generator version, schema version, and configuration hash are valid",
            "IDs are unique within this bank", "IDs are unique across all six banks",
            "Deterministic bank_menu_index ordering",
        )),
    ]


def _fmt_int_commas(value: str) -> str:
    """Thousands-separated display of an integer-valued string; passes
    through unchanged if it isn't a plain integer (never guesses).
    """
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return value


def _fmt_trim(value: float) -> str:
    """Two-decimal display with one trailing zero trimmed (8.00 -> 8.0,
    9.1590... already-rounded string -> 9.16). Never re-derives the value
    itself, purely a display trim of an already-computed float.
    """
    text = f"{value:.2f}"
    if text.endswith("0"):
        text = text[:-1]
    return text


_NUMERIC_PREFIX_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _leading_number(text: str) -> float | None:
    match = _NUMERIC_PREFIX_RE.match(text.strip())
    return float(match.group(0)) if match else None


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _paired_deployment_shift_table(paired_deployment_shift: list[dict]) -> list[dict]:
    """Recommended 'Paired deployment shift' table (one row per domain):
    Domain, Valid pairs, Oracle action changed (count + %), Oracle size
    changed (count + %), Status. Empirical, post-generation-only checks
    C.1/C.2 -- see rulereveal.run_requirements._paired_oracle_change_stats.
    """
    rows = []
    for row in paired_deployment_shift:
        rows.append({
            "domain": row["domain"],
            "display_domain": DOMAIN_LABELS.get(row["domain"], row["domain"]),
            "valid_pairs": row["valid_pairs"],
            "display_valid_pairs": _fmt_int_commas(str(row["valid_pairs"])),
            "oracle_action_changed_count": row["oracle_action_changed_count"],
            "oracle_action_changed_rate": row["oracle_action_changed_rate"],
            "display_oracle_action_changed": f"{row['oracle_action_changed_count']} ({_fmt_pct(row['oracle_action_changed_rate'])})",
            "oracle_size_changed_count": row["oracle_size_changed_count"],
            "oracle_size_changed_rate": row["oracle_size_changed_rate"],
            "display_oracle_size_changed": f"{row['oracle_size_changed_count']} ({_fmt_pct(row['oracle_size_changed_rate'])})",
            "pairing_problems": row["pairing_problems"],
            "display_pairing_problems": "; ".join(row["pairing_problems"]) if row["pairing_problems"] else "—",
            "status": row["status"],
        })
    return rows


def _empty_oracle_share_table(empty_oracle_share: list[dict]) -> list[dict]:
    """Recommended 'Empty-oracle share' table (one row per bank, all six):
    Domain, Bank, Empty oracles, Total menus, Share, Required, Status.
    Empirical, post-generation-only check C.3.
    """
    rows = []
    for row in empty_oracle_share:
        rows.append({
            "domain": row["domain"], "bank": row["bank"],
            "display_domain": DOMAIN_LABELS.get(row["domain"], row["domain"]),
            "display_bank": BANK_LABELS.get(row["bank"], row["bank"]),
            "empty_oracle_count": row["empty_oracle_count"],
            "total_menus": row["total_menus"],
            "share": row["share"],
            "display_share": _fmt_pct(row["share"]),
            "required_max_share": row["required_max_share"],
            "display_required": f"<= {_fmt_pct(row['required_max_share'])}",
            "status": row["status"],
        })
    return rows


def _six_bank_overview(checks: list[dict]) -> list[dict]:
    by_domain_bank: dict[tuple[str, str], list[dict]] = {}
    for c in checks:
        if c.get("domain") and c.get("bank"):
            by_domain_bank.setdefault((c["domain"], c["bank"]), []).append(c)

    def _find(bucket: list[dict], requirement: str) -> dict | None:
        for c in bucket:
            if c["requirement"] == requirement:
                return c
        return None

    rows = []
    for domain in DOMAINS:
        for bank in BANKS:
            bucket = by_domain_bank.get((domain, bank), [])
            if not bucket:
                continue
            count_requirement = {
                "candidate": "Candidate menu count",
                "matched_deployment": "Matched deployment menu count",
                "shifted_deployment": "Shifted deployment menu count",
            }[bank]
            count_check = _find(bucket, count_requirement)
            feas_requirement = "Minimum feasible subset actions" if domain == "subset" else "Minimum feasible schedules"
            feas_check = _find(bucket, feas_requirement)
            utility_check = _find(bucket, "Utility variation")
            share_check = _find(bucket, _ORACLE_SHARE_REQUIREMENT)

            worst = min((_status_rank(c["status"]) for c in bucket), default=2)
            status = {0: "fail", 1: "warn", 2: "pass"}[worst]

            utility_display = "—"
            if utility_check is not None:
                num = _leading_number(str(utility_check["actual"]))
                utility_display = _fmt_trim(num) if num is not None else utility_check["actual"]

            rows.append({
                "domain": domain, "bank": bank,
                "display_domain": DOMAIN_LABELS.get(domain, domain),
                "display_bank": BANK_LABELS.get(bank, bank),
                "menu_count": count_check["actual"] if count_check else "—",
                "display_menu_count": _fmt_int_commas(count_check["actual"]) if count_check else "—",
                "feasible_action_minimum": feas_check["actual"] if feas_check else "—",
                "utility_range_minimum": utility_display,
                "largest_oracle_size_share": share_check["actual"] if share_check else "—",
                "status": status,
            })
    return rows


def build_run_pregeneration_identity_report(result: dict) -> dict:
    """Group/label/summarize evaluate_run_pregeneration_identity()'s exact
    output -- the official, selected-run-scoped pre-generation identity
    report (see rulereveal.run_pregeneration_identity). A pure presentation
    transform, same contract as build_pregeneration_report/
    build_postgeneration_report: never recomputes a check, never invents a
    status.

    If `result["detailed_validation"]` is present (a run whose saved
    pre-generation artifacts were checksum-verified successfully), the
    returned dict's "detailed_report" is built by handing that exact
    validate_generation_config-shaped dict to build_pregeneration_report --
    the identical grouping/labeling logic used for the Generate tab's
    draft check, since the shape is the same; otherwise "detailed_report"
    is None (see the "Detailed configuration checklist"/integrity rows in
    "checks" for why).
    """
    checks = result["checks"]
    counts = _summary_counts(checks)
    summary = {
        **counts,
        "valid": result["valid"],
        "headline": f"{counts['passed']} of {counts['total']} identity checks passed",
        "message": (
            "This run's recorded identity fields are internally consistent." if result["valid"]
            else "This run's recorded identity fields are inconsistent -- see needs attention below."
        ),
    }
    detailed_validation = result.get("detailed_validation")
    detailed_report = build_pregeneration_report(detailed_validation) if detailed_validation is not None else None
    return {
        "summary": summary,
        "needs_attention": _needs_attention(checks),
        "checks": [_display_check(c) for c in checks],
        "detailed_checklist_available": result.get("detailed_checklist_available", False),
        "detailed_report": detailed_report,
        "run_id": result["run_id"], "root_seed": result["root_seed"],
        "full_config_hash": result["full_config_hash"], "short_config_hash": result["short_config_hash"],
        "generator_version": result["generator_version"], "run_schema_version": result["run_schema_version"],
        "run_status": result["run_status"],
    }


def build_postgeneration_report(result: dict, freeze_eligible: bool | None = None) -> dict:
    """Group/label/summarize evaluate_run_requirements()'s exact output.

    `result` must be the dict returned by
    rulereveal.run_requirements.evaluate_run_requirements -- this function
    reads it read-only and never recomputes any check.

    `freeze_eligible`, if given, is reported alongside `result["valid"]`
    but kept fully independent of it: `result["valid"]` reflects the
    *active* (possibly customized) evaluation profile shown in the checks
    below, while freeze eligibility must always reflect the confirmed
    default targets regardless of what profile produced these checks (see
    rulereveal.run_requirements.evaluate_run_requirements's own freeze-time
    call with profile_overrides=None). Defaults to result["valid"] only
    when the caller has nothing else to report (e.g. no active overrides).
    """
    checks = result["checks"]
    counts = _summary_counts(checks)
    if freeze_eligible is None:
        freeze_eligible = result["valid"]
    summary = {
        **counts,
        "valid": result["valid"],
        "freeze_eligible": freeze_eligible,
        "headline": f"{counts['passed']} of {counts['total']} checks passed",
        "freeze_message": (
            "Run qualifies for freezing under confirmed default targets." if freeze_eligible
            else "Run does not qualify for freezing."
        ),
    }
    oracle_checks = [c for c in checks if c["requirement"] == _ORACLE_SHARE_REQUIREMENT]
    _excluded_requirements = {
        _ORACLE_SHARE_REQUIREMENT, _PAIRED_ACTION_CHANGE_REQUIREMENT,
        _PAIRED_SIZE_CHANGE_REQUIREMENT, _EMPTY_ORACLE_SHARE_REQUIREMENT,
    }
    non_oracle_checks = [c for c in checks if c["requirement"] not in _excluded_requirements]
    return {
        "summary": summary,
        "needs_attention": _needs_attention(checks),
        "six_bank_overview": _six_bank_overview(checks),
        "oracle_size_comparison": [_display_check(c) for c in oracle_checks],
        "paired_deployment_shift": _paired_deployment_shift_table(result.get("paired_deployment_shift", [])),
        "empty_oracle_share": _empty_oracle_share_table(result.get("empty_oracle_share", [])),
        "sections": _group_checks(non_oracle_checks, _post_gen_sections()),
        "profile": result["profile"],
    }
