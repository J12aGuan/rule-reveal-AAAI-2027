"""Robustness claim audit: maps each robustness-related paper statement
to its source artifact, exact field/calculation, run/configuration
identity, and a truthful verdict -- always RECOMPUTED from saved
artifacts, never a hardcoded copy of the paper's own reported numbers.

paper_reported_value is carried on every entry purely as human-readable
reference context (what the paper itself claims) -- it is NEVER
substituted for recomputed_value, and a claim is never marked "pass"
merely because paper_reported_value looks right. Where the paper's claim
is a logical/structural property (e.g. "exhaustive search and greedy
never disagree", "the bound holds in every trial"), the audit checks that
exact property against the recomputed data, not a numeric match against
the paper's own (different-random-seed) empirical figure.

Status vocabulary (CLAIM_AUDIT_STATUSES) is deliberately five-valued, not
a simple pass/fail:

- "pass": the recomputed evidence satisfies the claim's exact condition,
  AND that evidence was computed at the paper's own claimed scale
  (paper_scale=True) -- e.g. the paper's stated instance/trial/
  configuration count, not a smaller demo-rehearsal substitute.
- "fail": the recomputed evidence contradicts the claim's exact
  condition. A failure is reported regardless of scale -- if a claim
  fails even on a small demo instance, that is real, reportable evidence
  against it, never suppressed or downgraded.
- "not_verified_demo": the exact condition was satisfied, but only by a
  demo/smoke-scale computation (paper_scale=False) -- this NEVER counts
  as proof of the paper-scale claim, and must never render as "pass".
- "missing_evidence": no recomputed value (or no required comparison
  reference, e.g. a matching worst-case bound) was supplied at all.
- "not_applicable": the claim has no defined pass/fail rule to judge it
  by (recomputed_value is present but purely descriptive), or this claim
  does not apply in the current track/context.

A claim may reach "pass" ONLY when its exact condition is satisfied AND
paper_scale=True was explicitly asserted by the caller -- this module
itself never assumes paper scale; a demo/rehearsal caller must never set
it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from rulereveal.rendering import render_table_html

CLAIM_AUDIT_STATUSES = ("pass", "fail", "not_verified_demo", "missing_evidence", "not_applicable")


@dataclass(frozen=True)
class ClaimAuditEntry:
    claim_id: str
    claim_text: str
    source_artifact: str
    field_or_calculation: str
    run_config_identity: dict[str, Any]
    paper_reported_value: Any
    recomputed_value: Any
    status: str
    tolerance: float | None
    rendered_location: str
    notes: str = ""


def audit_claim(
    *,
    claim_id: str,
    claim_text: str,
    source_artifact: str,
    field_or_calculation: str,
    run_config_identity: dict[str, Any],
    paper_reported_value: Any = None,
    recomputed_value: Any = None,
    tolerance: float | None = None,
    rendered_location: str = "",
    notes: str = "",
    pass_predicate: Callable[[Any], bool] | None = None,
    paper_scale: bool = False,
) -> ClaimAuditEntry:
    """Build one audit entry.

    If recomputed_value is None, status is "missing_evidence" (the
    supporting computation has not been run/supplied yet -- never
    silently treated as pass or fail). If pass_predicate is given (or, for
    a simple numeric claim, tolerance + paper_reported_value are both
    given), that exact condition is evaluated against recomputed_value:
    a failing condition is always "fail"; a satisfied condition is "pass"
    only when paper_scale=True, otherwise "not_verified_demo" (satisfied
    at demo/smoke scale, which is not proof of the paper-scale claim).
    Otherwise (no rule to judge by at all) the claim is "not_applicable".
    """
    if recomputed_value is None:
        status = "missing_evidence"
    elif pass_predicate is not None:
        status = "pass" if pass_predicate(recomputed_value) else "fail"
        if status == "pass" and not paper_scale:
            status = "not_verified_demo"
    elif tolerance is not None and paper_reported_value is not None and isinstance(recomputed_value, (int, float)):
        status = "pass" if abs(recomputed_value - paper_reported_value) <= tolerance else "fail"
        if status == "pass" and not paper_scale:
            status = "not_verified_demo"
    else:
        status = "not_applicable"
        if not notes:
            notes = "no pass/fail rule is defined for this claim -- recomputed_value is descriptive only"

    return ClaimAuditEntry(
        claim_id=claim_id, claim_text=claim_text, source_artifact=source_artifact,
        field_or_calculation=field_or_calculation, run_config_identity=run_config_identity,
        paper_reported_value=paper_reported_value, recomputed_value=recomputed_value,
        status=status, tolerance=tolerance, rendered_location=rendered_location, notes=notes,
    )


def _sweep_field(item: Any, key: str) -> Any:
    """table2_sweep_results entries may be live GreedyVsExactComparison
    instances or their persisted per_instance_records dict form (see
    rulereveal.study.compute_or_get_exact_solver_sweep / rulereveal.
    exact_selection's own identically-named helper) -- read either
    uniformly.
    """
    return item[key] if isinstance(item, dict) else getattr(item, key)


def build_robustness_claim_audit(
    *,
    run_config_identity: dict[str, Any],
    table2_sweep_results: list | None = None,
    pairwise_characterization_result=None,
    concentration_bound_result=None,
    empirical_robustness_result=None,
    conditional_ool_result=None,
    score_equivalence_result=None,
    hardness_reduction_result=None,
    bootstrap_summary=None,
    bootstrap_worst_case_bound: float | None = None,
    cross_regime_results: list[dict] | None = None,
    paper_scale: bool = False,
    rendered_locations: dict[str, str] | None = None,
) -> list[ClaimAuditEntry]:
    """Every robustness-related claim from the paper, mapped to whatever
    already-computed input the caller supplies (any input left None
    yields a "missing_evidence" entry, never a fabricated pass). This
    function performs no computation itself -- it only audits results
    computed elsewhere (rulereveal.exact_selection, .theorem_checks,
    .bootstrap_deployment, .cross_regime_analysis).

    paper_scale must be True only when every supplied result was computed
    at the paper's own claimed scale (its stated instance/trial/
    configuration counts) -- a demo/rehearsal caller (paper_scale=False,
    the default) can never reach "pass" on a numeric/predicate claim here,
    only "not_verified_demo" or "fail". This module never infers scale
    from the data itself; the caller must know and assert it honestly.

    rendered_locations lets the caller point every claim's evidence
    reference at the filename it ACTUALLY packages into its bundle (the
    defaults below are placeholders -- a caller that packages a bundle
    must always override them to match its real file list, so this audit
    never cites a rendered table/figure that was not actually included).
    Keys: "exact_solver", "theorem_checks", "bootstrap", "cross_regime".
    """
    locations = {
        "exact_solver": "exact_solver_sweep.json", "theorem_checks": "theorem_checks.json",
        "bootstrap": "bootstrap_summary.json", "cross_regime": "cross_regime.json",
    }
    if rendered_locations:
        locations.update(rendered_locations)
    entries: list[ClaimAuditEntry] = []

    entries.append(audit_claim(
        claim_id="exact_vs_exhaustive_agreement",
        claim_text="Exhaustive search and the branch-and-bound solver (never an ILP library -- a hand-rolled exact search, see rulereveal.exact_selection's module docstring) agree on the optimal objective in every tiny instance.",
        source_artifact="exact_selection.run_table2_sweep output",
        field_or_calculation="exhaustive_vs_bnb_mismatch across every instance",
        run_config_identity=run_config_identity,
        paper_reported_value="0 mismatches in 200 tiny instances (paper's Table 1: exact selection against greedy on tiny instances)",
        recomputed_value=(None if table2_sweep_results is None else sum(1 for r in table2_sweep_results if _sweep_field(r, "exhaustive_vs_bnb_mismatch"))),
        rendered_location=locations["exact_solver"],
        pass_predicate=(None if table2_sweep_results is None else (lambda mismatches: mismatches == 0)),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="greedy_within_worst_case_guarantee",
        claim_text="Greedy attains at least the (1 - 1/e) worst-case approximation ratio on every tiny instance.",
        source_artifact="exact_selection.run_table2_sweep output",
        field_or_calculation="min(greedy_to_exact_ratio) across every instance",
        run_config_identity=run_config_identity,
        paper_reported_value="greedy attained at least the (1 - 1/e) ratio in all 200 instances",
        recomputed_value=(None if table2_sweep_results is None else min((_sweep_field(r, "greedy_to_exact_ratio") for r in table2_sweep_results), default=None)),
        rendered_location=locations["exact_solver"],
        pass_predicate=(None if table2_sweep_results is None else (lambda ratio: ratio >= (1 - 1 / 2.718281828) - 1e-9)),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="greedy_attains_exact_optimum_every_instance",
        claim_text="Greedy attained the exact optimum (greedy_to_exact_ratio == 1) in every tiny instance.",
        source_artifact="exact_selection.run_table2_sweep output",
        field_or_calculation="min(greedy_to_exact_ratio) across every instance",
        run_config_identity=run_config_identity,
        paper_reported_value="greedy attained the exact optimum in all 200 instances",
        recomputed_value=(None if table2_sweep_results is None else min((_sweep_field(r, "greedy_to_exact_ratio") for r in table2_sweep_results), default=None)),
        rendered_location=locations["exact_solver"],
        pass_predicate=(None if table2_sweep_results is None else (lambda ratio: ratio >= 1.0 - 1e-9)),
        notes=(
            "" if table2_sweep_results is None else
            "distinct from greedy_within_worst_case_guarantee -- a ratio below 1.0 means at least one instance "
            "did NOT reach the exact optimum, which is a real fail on this exact (stronger) claim even though the "
            "weaker (1-1/e) guarantee still holds"
        ),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="pairwise_characterization_holds",
        claim_text="A menu set is epsilon-diagnostic if and only if it separates every pair with deployment distance exceeding epsilon (Proposition 1).",
        source_artifact="theorem_checks.pairwise_characterization_check output",
        field_or_calculation="violations",
        run_config_identity=run_config_identity,
        paper_reported_value="verified exhaustively over 2,097,152 configurations, 0 violations",
        recomputed_value=(None if pairwise_characterization_result is None else pairwise_characterization_result.observed_result["violations"]),
        rendered_location=locations["theorem_checks"],
        pass_predicate=(None if pairwise_characterization_result is None else (lambda v: v == 0)),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="concentration_bound_holds",
        claim_text="Estimated pairwise deployment distances concentrate within the stated Hoeffding-style bound at rate consistent with delta.",
        source_artifact="theorem_checks.concentration_bound_simulation output",
        field_or_calculation="violation_rate vs. delta",
        run_config_identity=run_config_identity,
        paper_reported_value="typical maximum deviation 0.092 against a bound of 0.144, holds in every trial",
        recomputed_value=(None if concentration_bound_result is None else concentration_bound_result.observed_result["violation_rate"]),
        rendered_location=locations["theorem_checks"],
        pass_predicate=(None if concentration_bound_result is None else (lambda rate: rate <= concentration_bound_result.parameters["delta"] + 0.02)),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="empirical_robustness_guarantee_holds",
        claim_text="The additive-error guarantee for greedy selection under estimated deployment weights (Corollary 3) holds in every trial.",
        source_artifact="theorem_checks.empirical_robustness_guarantee_check output",
        field_or_calculation="violations",
        run_config_identity=run_config_identity,
        paper_reported_value="no violation in 300 trials",
        recomputed_value=(None if empirical_robustness_result is None else empirical_robustness_result.observed_result["violations"]),
        rendered_location=locations["theorem_checks"],
        pass_predicate=(None if empirical_robustness_result is None else (lambda v: v == 0)),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="conditional_out_of_library_bound_holds",
        claim_text="The conditional out-of-library prediction bound (Proposition 4) holds whenever its proximity condition is satisfied.",
        source_artifact="theorem_checks.conditional_out_of_library_bound_check output",
        field_or_calculation="violations",
        run_config_identity=run_config_identity,
        paper_reported_value="holds in all 500 checks",
        recomputed_value=(None if conditional_ool_result is None else conditional_ool_result.observed_result["violations"]),
        rendered_location=locations["theorem_checks"],
        pass_predicate=(None if conditional_ool_result is None else (lambda v: v == 0)),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="score_equivalence_construction_holds",
        claim_text="The score-equivalence construction (Proposition 2) satisfies every clause: identical test regret, distinct signatures, differing deployment regret.",
        source_artifact="theorem_checks.score_equivalence_construction_check output",
        field_or_calculation="passed",
        run_config_identity=run_config_identity,
        paper_reported_value="satisfies every clause for B<=10, strict maximizer on every menu",
        recomputed_value=(None if score_equivalence_result is None else score_equivalence_result.passed),
        rendered_location=locations["theorem_checks"],
        pass_predicate=(None if score_equivalence_result is None else (lambda passed: passed is True)),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="hardness_reduction_construction_holds",
        claim_text=(
            "Theorem 2 (computational hardness): selecting at most B menus to maximize F(S) is NP-hard, and finding "
            "the smallest menu set separating every positively-weighted pair is NP-hard, even for deterministic "
            "agents and binary-action menus -- verified via the weighted-maximum-coverage/minimum-set-cover "
            "reduction construction."
        ),
        source_artifact="theorem_checks.hardness_reduction_construction_check output",
        field_or_calculation="all_conditions_hold",
        run_config_identity=run_config_identity,
        paper_reported_value="reduction construction verified: F(S) equals covered weight; optimal budgeted F(S) equals optimal max-coverage; min separating menus equals min set-cover size",
        recomputed_value=(None if hardness_reduction_result is None else hardness_reduction_result.observed_result["all_conditions_hold"]),
        rendered_location=locations["theorem_checks"],
        pass_predicate=(None if hardness_reduction_result is None else (lambda passed: passed is True)),
        notes=(
            "" if hardness_reduction_result is None else
            "a small, exhaustively-enumerated reduction instance can only ever confirm the construction is correct "
            "-- NP-hardness itself is a claim about asymptotic worst-case complexity that no finite computation can "
            "verify, so this claim can never reach paper_scale='pass' regardless of instance size; "
            "not_verified_demo is the correct ceiling status even when every condition holds"
        ),
        paper_scale=False,
    ))
    entries.append(audit_claim(
        claim_id="bootstrap_distance_estimation_more_stable_than_worst_case",
        claim_text="Bootstrap resampling of deployment menus produces pairwise-distance deviations substantially smaller than the simultaneous worst-case bound.",
        source_artifact="bootstrap_deployment.BootstrapRunSummary vs. theorem_checks.concentration_bound_simulation's eta",
        field_or_calculation="max_pairwise_distance_error vs. bootstrap_worst_case_bound",
        run_config_identity=run_config_identity,
        paper_reported_value="maximum ranges 0.019-0.024 across settings, 95th percentile at most 0.031",
        # recomputed_value is None (forcing "missing_evidence", never
        # "not_applicable") whenever EITHER half of the comparison this
        # claim actually needs is absent -- max_pairwise_distance_error
        # alone, with no worst-case bound to compare it against, is not a
        # judgeable value for THIS claim (a real bug previously reported
        # this exact situation as "not_applicable" while its own notes
        # field said evidence was missing -- a real contradiction).
        recomputed_value=(
            None if (bootstrap_summary is None or bootstrap_worst_case_bound is None)
            else bootstrap_summary.max_pairwise_distance_error
        ),
        rendered_location=locations["bootstrap"],
        pass_predicate=(
            None if (bootstrap_summary is None or bootstrap_worst_case_bound is None)
            else (lambda err: err < bootstrap_worst_case_bound)
        ),
        notes=(
            "requires a worst-case bound computed under matching parameters (agent count, sample size, delta) -- "
            "without one supplied, this claim cannot be judged and is reported missing_evidence rather than guessed"
            if bootstrap_worst_case_bound is None else ""
        ),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="bootstrap_suite_identity_less_stable_than_objective",
        claim_text="Across bootstrap resamples, the selected suite's Jaccard overlap with the full-sample suite is meaningfully below 1 (menu-identity is less stable than the diagnostic objective).",
        source_artifact="bootstrap_deployment.BootstrapRunSummary",
        field_or_calculation="mean_jaccard_overlap_with_full_sample",
        run_config_identity=run_config_identity,
        paper_reported_value="Jaccard overlap between 0.64 and 0.85",
        recomputed_value=(None if bootstrap_summary is None else bootstrap_summary.mean_jaccard_overlap_with_full_sample),
        rendered_location=locations["bootstrap"],
        pass_predicate=(None if bootstrap_summary is None else (lambda jaccard: jaccard < 0.99)),
        paper_scale=paper_scale,
    ))
    entries.append(audit_claim(
        claim_id="wrong_regime_penalty_exceeds_one",
        claim_text="Selecting under the wrong deployment regime leaves strictly more residual ambiguity than selecting under the correct regime, for every reported budget.",
        source_artifact="cross_regime_analysis.evaluate_cross_regime outputs",
        field_or_calculation="min(wrong_regime_penalty_ratio_shifted_target, wrong_regime_penalty_ratio_matched_target) "
        "over every domain/distance_type/budget combination -- BOTH regime directions represented in each "
        "comparison, never only the shifted-target ratio (a claim about the wrong-regime penalty in general is not "
        "verified by checking only one of the two directions the evidence actually contains).",
        run_config_identity=run_config_identity,
        paper_reported_value="1.17x to 4.04x across domains",
        recomputed_value=(None if cross_regime_results is None else min(
            (
                ratio
                for r in cross_regime_results
                for ratio in (r["wrong_regime_penalty_ratio_shifted_target"], r["wrong_regime_penalty_ratio_matched_target"])
            ),
            default=None,
        )),
        rendered_location=locations["cross_regime"],
        # "exceeds one" means STRICTLY greater than one -- a ratio of exactly
        # 1.0 (matched and shifted selecting the identical suite, so the
        # wrong-regime residual equals the correct-regime residual by
        # arithmetic identity) demonstrates NO regime effect at all, and
        # must fail this claim, never pass it. The tiny +1e-6 slack absorbs
        # only floating-point round-off, never a genuine near-tie.
        pass_predicate=(None if cross_regime_results is None else (lambda min_ratio: min_ratio > 1.0 + 1e-6)),
        paper_scale=paper_scale,
    ))
    return entries


def render_claim_audit(entries: list[ClaimAuditEntry]) -> str:
    rows = [
        [e.claim_id, e.status, e.paper_reported_value, e.recomputed_value, e.source_artifact, e.rendered_location, e.notes]
        for e in entries
    ]
    return render_table_html(
        ["Claim", "Status", "Paper-reported (reference only)", "Recomputed", "Source artifact", "Rendered location", "Notes"],
        rows, title="Robustness claim audit",
    )
