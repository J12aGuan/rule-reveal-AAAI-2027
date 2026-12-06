"""Content-freeze verification analyses (packet Tasks 1-8).

Every test here builds its own tiny, fully-enumerated fixture rather than
reading the seed-2099 artifacts: the point is to pin the CALCULATIONS, and
a calculation whose expected value is copied out of the same run it is
checking would pin nothing. The one exception is
test_llm_template_sample_rule_is_executed_not_quoted, which necessarily
needs the real bank because reproducing the real draw IS the claim.
"""

from __future__ import annotations

import atexit
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from rulereveal.content_freeze import (
    LLM_TEMPLATE_SAMPLE_SEED,
    LLM_TEMPLATE_SAMPLE_SIZE,
    MANIFEST_COLUMNS,
    ClaimRow,
    _percentile,
    _pearson,
    _rank,
    _spearman,
    _verdict,
    predict_action_signature,
    predict_score_nearest_neighbour,
    write_csv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# --- Task 1: the two predictors differ only in their distance ---------------


def test_action_signature_averages_over_every_tied_reference():
    """The tie rule is "average the tied references", not "take the
    lexicographic winner" -- a predictor that broke ties by picking one
    agent would return 0.10 here instead of 0.20."""
    reference_signatures = {"A": ["x", "x"], "B": ["x", "x"], "C": ["y", "y"]}
    reference_mean = {"A": 0.10, "B": 0.30, "C": 0.90}
    prediction, tied = predict_action_signature(["x", "x"], reference_signatures, reference_mean)
    assert tied == ["A", "B"]
    assert prediction == pytest.approx(0.20)


def test_score_nearest_neighbour_l1_and_l2_can_disagree():
    """L1 and L2 are genuinely different distances, not aliases: this
    fixture is built so the L1 winner and the L2 winner are different
    agents. If someone collapsed the two branches, this fails."""
    reference_scores = {"A": [0.0, 0.0], "B": [0.30, 0.30]}
    reference_mean = {"A": 1.0, "B": 2.0}
    probe = [0.35, 0.0]  # L1: A=0.35, B=0.35 (tie); L2: A=0.35, B=0.3041 (B wins)
    l1_prediction, l1_tied = predict_score_nearest_neighbour(probe, reference_scores, reference_mean, norm="l1")
    l2_prediction, l2_tied = predict_score_nearest_neighbour(probe, reference_scores, reference_mean, norm="l2")
    assert l1_tied == ["A", "B"] and l1_prediction == pytest.approx(1.5)
    assert l2_tied == ["B"] and l2_prediction == pytest.approx(2.0)


def test_score_nearest_neighbour_rejects_unknown_norm():
    with pytest.raises(ValueError, match="unknown norm"):
        predict_score_nearest_neighbour([0.0], {"A": [0.0]}, {"A": 0.0}, norm="linf")


def test_score_nearest_neighbour_uses_the_same_tie_rule_as_the_action_predictor():
    """The packet's whole design is that the two predictors see the same
    evidence at the same budget and differ ONLY in the distance. If the
    score predictor tie-broke differently, a comparison between them would
    confound distance with tie handling."""
    reference_scores = {"A": [0.0], "B": [0.0], "C": [1.0]}
    reference_mean = {"A": 0.0, "B": 1.0, "C": 5.0}
    prediction, tied = predict_score_nearest_neighbour([0.0], reference_scores, reference_mean, norm="l1")
    assert tied == ["A", "B"]
    assert prediction == pytest.approx(0.5)


# --- correlation helpers (no scipy in this repo) ----------------------------


def test_pearson_matches_numpy_corrcoef():
    left = [0.1, 0.4, 0.2, 0.9, 0.5]
    right = [0.2, 0.5, 0.1, 0.8, 0.6]
    assert _pearson(left, right) == pytest.approx(float(np.corrcoef(left, right)[0, 1]))


def test_rank_uses_average_ties():
    assert _rank([10.0, 20.0, 20.0, 40.0]) == [1.0, 2.5, 2.5, 4.0]


def test_spearman_is_one_for_a_monotone_nonlinear_relation():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    squared = [v ** 3 for v in values]
    assert _spearman(values, squared) == pytest.approx(1.0)
    assert _pearson(values, squared) < 0.99  # and Pearson is not, which is the point


def test_percentile_matches_numpy():
    values = [float(v) for v in range(1, 101)]
    assert _percentile(values, 95.0) == pytest.approx(float(np.percentile(values, 95.0)))


# --- Task 7: verdicts and discrepancy reporting -----------------------------


def test_verdict_is_verified_no_when_either_side_is_missing():
    assert _verdict(None, 0.5, tolerance=0.1) == "verified_no"
    assert _verdict(0.5, None, tolerance=0.1) == "verified_no"


def test_verdict_respects_the_tolerance():
    assert _verdict(0.1004, 0.10, tolerance=0.0005) == "verified_yes"
    assert _verdict(0.1010, 0.10, tolerance=0.0005) == "verified_no"


def test_failed_claim_row_reports_both_values_not_just_the_recomputed_one():
    """The packet requires a failed check to report the discrepancy rather
    than silently updating it, so a verified_no row must name the
    manuscript value a reader would otherwise have to go look up."""
    row = ClaimRow(
        claim_id="c", section="s", claim_short_description="d", metric="m",
        value=3, unit="repetitions", source_script_or_notebook="x", source_output="y",
        manuscript_value=7, verified="verified_no",
    ).to_manifest_row("run")
    assert "DISCREPANCY" in row["notes"]
    assert "7" in row["notes"] and "3" in row["notes"]


def test_passing_claim_row_carries_no_discrepancy_banner():
    row = ClaimRow(
        claim_id="c", section="s", claim_short_description="d", metric="m",
        value=7, unit="repetitions", source_script_or_notebook="x", source_output="y",
        manuscript_value=7, verified="verified_yes", notes="fine",
    ).to_manifest_row("run")
    assert row["notes"] == "fine"


def test_manifest_columns_cover_every_column_the_packet_names():
    required = {
        "claim_id", "section", "claim_short_description", "metric", "domain", "regime",
        "distance_specification", "budget", "population", "value", "unit", "n",
        "source_script_or_notebook", "source_output", "config_hash_or_run_id", "random_seed",
        "verified_yes_no", "notes",
    }
    # the packet's required columns plus the audit's supplementary status
    # (supplementary only: it never replaces or reorders the primary verdict)
    assert required | {"supplementary_status"} == set(MANIFEST_COLUMNS)
    assert MANIFEST_COLUMNS.index("supplementary_status") == MANIFEST_COLUMNS.index("verified_yes_no") + 1


def test_supplementary_status_only_on_tie_sensitive_verified_no():
    from rulereveal.content_freeze import TIE_SENSITIVE_CLAIM_IDS, TIE_VALIDATED_SUPPLEMENTARY_STATUS

    tie_claim = next(iter(TIE_SENSITIVE_CLAIM_IDS))
    row = ClaimRow(
        claim_id=tie_claim, section="s", claim_short_description="d", metric="m",
        value=2.09, unit="ratio", source_script_or_notebook="x", source_output="y",
        manuscript_value=2.02, tolerance=0.005,
    )
    assert row.verified == "verified_no"
    assert row.supplementary_status == TIE_VALIDATED_SUPPLEMENTARY_STATUS
    manifest = row.to_manifest_row("run")
    assert manifest["verified_yes_no"] == "verified_no"  # primary verdict untouched
    assert manifest["supplementary_status"] == TIE_VALIDATED_SUPPLEMENTARY_STATUS
    assert "07_tie_validation" in manifest["notes"]

    # a tie-sensitive claim that verifies is NOT decorated
    row_yes = ClaimRow(
        claim_id=tie_claim, section="s", claim_short_description="d", metric="m",
        value=2.02, unit="ratio", source_script_or_notebook="x", source_output="y",
        manuscript_value=2.02, tolerance=0.005,
    )
    assert row_yes.verified == "verified_yes"
    assert row_yes.supplementary_status == ""

    # non-tie-sensitive verified_no rows are never decorated
    row_other = ClaimRow(
        claim_id="some_other_claim", section="s", claim_short_description="d", metric="m",
        value=1.0, unit="ratio", source_script_or_notebook="x", source_output="y",
        manuscript_value=2.0, tolerance=0.005,
    )
    assert row_other.verified == "verified_no"
    assert row_other.supplementary_status == ""


# --- deterministic writing --------------------------------------------------


def test_write_csv_is_byte_identical_across_runs(tmp_path):
    rows = [{"b": 2, "a": 1}, {"b": 4, "a": 3}]
    first, second = tmp_path / "one.csv", tmp_path / "two.csv"
    write_csv(first, rows, ("a", "b"))
    write_csv(second, rows, ("a", "b"))
    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8") == "a,b\n1,2\n3,4\n"


def test_write_csv_fills_missing_keys_rather_than_raising(tmp_path):
    path = tmp_path / "x.csv"
    write_csv(path, [{"a": 1}], ("a", "b"))
    assert path.read_text(encoding="utf-8") == "a,b\n1,\n"


# --- Task 9: diagnostic radius epsilon(S) -----------------------------------
#
# Four reference agents, two candidate menus, and a two-menu deployment bank
# small enough that every quantity is checkable by hand.
#
#   candidate actions        deployment actions (2 menus)
#   agent  c0    c1          agent  d0    d1
#   A0     x     x           A0     p     p
#   A1     x     x           A1     p     q     -> D(A0,A1) = 1/2
#   A2     y     x           A2     r     r
#   A3     y     y           A3     s     s     -> D(A2,A3) = 1
#
# At B=1 the suite is [c0]: signatures are (x),(x),(y),(y), so the classes are
# {A0,A1} and {A2,A3} and epsilon(S) = max(1/2, 1) = 1.
# At B=2 the suite is [c0,c1]: signatures are (x,x),(x,x),(y,x),(y,y), so the
# only shared class is {A0,A1} and epsilon(S) = 1/2. A3 splits away from A2,
# which is exactly the pair that carried the larger deployment distance.


_TASK9_DEPLOYMENT_ACTIONS = {"A0": ("p", "p"), "A1": ("p", "q"), "A2": ("r", "r"), "A3": ("s", "s")}
_TASK9_CANDIDATE_ACTIONS = {"A0": ("x", "x"), "A1": ("x", "x"), "A2": ("y", "x"), "A3": ("y", "y")}
# Regret values whose pairwise mean absolute differences are deliberately NOT
# equal to the action distances, so reusing one distance for both
# specifications cannot pass: D_regret(A0,A1)=0.2 vs D_action(A0,A1)=0.5, and
# D_regret(A2,A3)=0.4 vs D_action(A2,A3)=1.0.
_TASK9_DEPLOYMENT_REGRET = {"A0": 0.0, "A1": 0.2, "A2": 0.5, "A3": 0.9}

# Written into the fixture's budget_curve.csv as the value Task 9's
# cross-check must reproduce. Spelled out as literals -- deriving them with
# the same partition walk the code under test uses would check nothing.
# Uniform priors give p_i*p_j = 0.0625 for every pair.
_TASK9_EXPECTED_RESIDUAL = {
    # B=1 leaves both {A0,A1} and {A2,A3} unseparated; B=2 leaves only {A0,A1}.
    "action": {1: 0.0625 * (0.5 + 1.0), 2: 0.0625 * 0.5},
    "regret": {1: 0.0625 * (0.2 + 0.4), 2: 0.0625 * 0.2},
}


def _write_task9_fixture(root: Path, *, priors=(0.25, 0.25, 0.25, 0.25), budgets=(1, 2)):
    """A ContentFreezeSources tree carrying only what Task 9 reads."""
    from rulereveal.content_freeze import write_csv

    agents = list(_TASK9_CANDIDATE_ACTIONS)
    matrices = root / "core_matrices"
    write_csv(
        matrices / "reference_agents.csv",
        [
            {"agent_index": i, "agent_id": a, "agent_family": "fam", "current_prior": p}
            for i, (a, p) in enumerate(zip(agents, priors))
        ],
        ("agent_index", "agent_id", "agent_family", "current_prior"),
    )
    for domain in ("subset", "scheduling"):
        write_csv(
            matrices / domain / "candidate" / "actions.csv",
            [{"agent_id": a, "M0": _TASK9_CANDIDATE_ACTIONS[a][0], "M1": _TASK9_CANDIDATE_ACTIONS[a][1]} for a in agents],
            ("agent_id", "M0", "M1"),
        )
        for condition in ("matched_deployment", "shifted_deployment"):
            write_csv(
                matrices / domain / condition / "actions.csv",
                [{"agent_id": a, "D0": _TASK9_DEPLOYMENT_ACTIONS[a][0], "D1": _TASK9_DEPLOYMENT_ACTIONS[a][1]} for a in agents],
                ("agent_id", "D0", "D1"),
            )
            write_csv(
                matrices / domain / condition / "regret.csv",
                [{"agent_id": a, "D0": _TASK9_DEPLOYMENT_REGRET[a], "D1": _TASK9_DEPLOYMENT_REGRET[a]} for a in agents],
                ("agent_id", "D0", "D1"),
            )
            for distance_type in ("action", "regret"):
                coordinate = root / "main_results" / f"{domain}__{condition}__{distance_type}__graded"
                write_csv(
                    coordinate / "selected_menus.csv",
                    [
                        {"method": "rulereveal_direct", "step": 1, "menu_index": 0, "menu_id": "M0", "selection_kind": "actual"},
                        {"method": "rulereveal_direct", "step": 2, "menu_index": 1, "menu_id": "M1", "selection_kind": "actual"},
                    ],
                    ("method", "step", "menu_index", "menu_id", "selection_kind"),
                )
                write_csv(
                    coordinate / "budget_curve.csv",
                    [
                        {
                            "method": "rulereveal_direct", "budget": b,
                            "residual_weighted_ambiguity": _TASK9_EXPECTED_RESIDUAL[distance_type][b],
                        }
                        for b in budgets
                    ],
                    ("method", "budget", "residual_weighted_ambiguity"),
                )
    return root


def _task9_sources(root: Path):
    from rulereveal.content_freeze import ContentFreezeSources

    return ContentFreezeSources(
        core_matrices=root / "core_matrices", main_results=root / "main_results", robustness=root,
        llm_case_study=root, menu_banks=root, llm_published_slot=root,
    )


def test_diagnostic_radius_is_the_worst_distance_left_inside_a_signature_class(tmp_path, monkeypatch):
    """epsilon(S) is a max over SAME-signature pairs only.

    The largest deployment distance in the fixture is D(A2,A3)=1, and at B=2
    the suite separates that pair -- so a 1.0 here would mean the code is
    reporting the bank's worst pair rather than the worst pair the benchmark
    still hides, which is the whole distinction the metric exists to draw.
    """
    import rulereveal.content_freeze as cf

    monkeypatch.setattr(cf, "REQUIRED_DEPLOYMENT_BANK_MENUS", 2)
    monkeypatch.setattr(cf, "SPECIFICATION_BUDGETS", (1, 2))
    rows = cf.task9_diagnostic_radius(_task9_sources(_write_task9_fixture(tmp_path)))

    by_budget = {
        r["budget"]: r for r in rows
        if r["domain"] == "subset" and r["deployment_regime"] == "matched_deployment"
        and r["distance_specification"] == "action"
    }
    assert by_budget[1]["epsilon_s"] == pytest.approx(1.0)
    assert by_budget[2]["epsilon_s"] == pytest.approx(0.5)
    assert by_budget[1]["num_signature_classes"] == 2
    assert by_budget[2]["num_signature_classes"] == 3
    assert by_budget[1]["num_same_signature_pairs"] == 2
    assert by_budget[2]["num_same_signature_pairs"] == 1
    assert by_budget[2]["epsilon_s_attained_by_agents"] == "A0|A1"
    assert all(r["residual_ambiguity_crosscheck_passed"] for r in rows)


def test_diagnostic_radius_covers_every_coordinate_and_budget(tmp_path, monkeypatch):
    import rulereveal.content_freeze as cf

    monkeypatch.setattr(cf, "REQUIRED_DEPLOYMENT_BANK_MENUS", 2)
    monkeypatch.setattr(cf, "SPECIFICATION_BUDGETS", (1, 2))
    rows = cf.task9_diagnostic_radius(_task9_sources(_write_task9_fixture(tmp_path)))
    # 2 domains x 2 regimes x 2 distance types x 2 budgets.
    assert len(rows) == 16
    assert len({(r["domain"], r["deployment_regime"], r["distance_specification"], r["budget"]) for r in rows}) == 16


def test_diagnostic_radius_reports_regret_distance_in_its_own_units(tmp_path, monkeypatch):
    """Action and regret radii must not be silently the same number.

    The fixture's regret values give D_regret(A0,A1)=0.2 where the action
    distance for that same pair is 0.5, so reading the wrong matrix -- or
    reusing one distance for both specifications -- changes the answer.
    """
    import rulereveal.content_freeze as cf

    monkeypatch.setattr(cf, "REQUIRED_DEPLOYMENT_BANK_MENUS", 2)
    monkeypatch.setattr(cf, "SPECIFICATION_BUDGETS", (2,))
    rows = cf.task9_diagnostic_radius(_task9_sources(_write_task9_fixture(tmp_path, budgets=(2,))))
    regret = next(
        r for r in rows
        if r["domain"] == "subset" and r["deployment_regime"] == "matched_deployment"
        and r["distance_specification"] == "regret"
    )
    assert regret["epsilon_s"] == pytest.approx(0.2)


def test_diagnostic_radius_raises_when_the_partition_contradicts_the_frozen_curve(tmp_path, monkeypatch):
    """The cross-check is the guarantee, so it must be able to fail.

    A wrong prior changes the residual ambiguity this module derives without
    changing the frozen budget curve it is checked against. That has to raise
    rather than emit a plausible epsilon(S) beside a silently-false pass.
    """
    import rulereveal.content_freeze as cf

    monkeypatch.setattr(cf, "REQUIRED_DEPLOYMENT_BANK_MENUS", 2)
    monkeypatch.setattr(cf, "SPECIFICATION_BUDGETS", (1, 2))
    root = _write_task9_fixture(tmp_path, priors=(0.4, 0.2, 0.2, 0.2))
    with pytest.raises(ValueError, match="does not reproduce the frozen residual ambiguity"):
        cf.task9_diagnostic_radius(_task9_sources(root))


# --- Task 5: the selection rule is executed, never merely quoted ------------


BANK = REPO_ROOT / "data" / "generated" / "runs" / "seed_2099_cfg_8f11d6007bac"
RUN_ID_2099 = "seed_2099_cfg_8f11d6007bac"

_needs_frozen_run = pytest.mark.skipif(
    not BANK.is_dir(),
    reason="requires the frozen seed-2099 menu bank",
)

_live_input_workspace = None


def _live_input_dir(component: str) -> Path:
    """Materialize the configured live artifact store's official Input
    archive for the frozen run, or skip. Reads only the store the
    environment configures (hermetic tmp store inside the suite), so these
    real-data integration checks reactivate the moment the live Input for
    seed-2099 exists in a store the runner points at."""
    global _live_input_workspace
    from rulereveal.artifact_store import ArtifactStore, ArtifactStoreError
    from rulereveal.official_artifacts import OfficialInputWorkspace

    if _live_input_workspace is None:
        _live_input_workspace = OfficialInputWorkspace(lambda: ArtifactStore(None))
        atexit.register(_live_input_workspace.close)
    try:
        materialized = _live_input_workspace.materialized_dir(component, RUN_ID_2099)
    except ArtifactStoreError:
        materialized = None
    if materialized is None:
        pytest.skip(f"live {component} Input archive not present in the configured artifact store")
    return materialized


def _llm_slot() -> Path:
    return _live_input_dir("llm_case_study")


@_needs_frozen_run
def test_llm_template_sample_rule_is_executed_not_quoted():
    """Re-running the supplied seeded draw against the frozen bank must
    return exactly the templates the language models were scored on, in
    BOTH regimes. This is the check that turns a narrative provenance
    statement into a verified one -- if it ever stops holding, Task 5 must
    go back to HOLD rather than keep the claim."""
    from rulereveal.content_freeze import ContentFreezeSources, reproduce_llm_template_sample

    sources = ContentFreezeSources(
        core_matrices=BANK, main_results=BANK, robustness=BANK, llm_case_study=BANK,
        menu_banks=BANK, llm_published_slot=_llm_slot(),
    )
    reproduction = reproduce_llm_template_sample(sources)
    assert reproduction.population_size == 1000
    assert len(reproduction.drawn_base_ids) == LLM_TEMPLATE_SAMPLE_SIZE
    assert not reproduction.has_duplicates
    assert reproduction.reproduces_matched_set
    assert reproduction.reproduces_shifted_set
    # Stored column order is the SORTED draw, not the draw order: a
    # matrix-writer convention, recorded so the difference is explained.
    assert reproduction.matched_columns_are_sorted_draw
    assert reproduction.shifted_columns_are_sorted_draw
    assert not reproduction.matches_matched_column_order
    assert reproduction.verified


@_needs_frozen_run
def test_llm_template_draw_depends_only_on_the_seed_and_the_frozen_bank():
    """The provenance argument is structural: the draw is a pure function
    of a constant and the frozen bank, so no model output can enter it. A
    different seed must give a different subset, which is what makes the
    matching seed informative."""
    with open(BANK / "matched_deployment" / "subset" / "menus.csv", newline="", encoding="utf-8") as handle:
        bases = sorted(row["base_menu_id"] for row in csv.DictReader(handle))
    drawn = random.Random(LLM_TEMPLATE_SAMPLE_SEED).sample(bases, LLM_TEMPLATE_SAMPLE_SIZE)
    again = random.Random(LLM_TEMPLATE_SAMPLE_SEED).sample(bases, LLM_TEMPLATE_SAMPLE_SIZE)
    other = random.Random(LLM_TEMPLATE_SAMPLE_SEED + 1).sample(bases, LLM_TEMPLATE_SAMPLE_SIZE)
    assert drawn == again
    assert set(drawn) != set(other)


@_needs_frozen_run
def test_llm_agents_all_share_one_complete_template_set():
    """Task 5's sharing/pairing/denominator requirements, checked against
    the matrices themselves rather than against a metadata field."""
    from rulereveal.content_freeze import read_labeled_matrix

    matrices = _llm_slot() / "matrices" / "llm" / "subset"
    matched = read_labeled_matrix(matrices / "matched_deployment" / "actions.csv")
    shifted = read_labeled_matrix(matrices / "shifted_deployment" / "actions.csv")

    assert len(matched.row_ids) == len(shifted.row_ids) == 19
    assert matched.row_ids == shifted.row_ids
    for matrix in (matched, shifted):
        assert len(matrix.column_ids) == LLM_TEMPLATE_SAMPLE_SIZE
        assert len(set(matrix.column_ids)) == LLM_TEMPLATE_SAMPLE_SIZE
        assert len(set(matrix.row_ids)) == len(matrix.row_ids)
        assert all(cell != "" for row in matrix.cells for cell in row)
    ordinal = lambda menu_id: menu_id.rsplit("-", 1)[-1]  # noqa: E731
    assert [ordinal(m) for m in matched.column_ids] == [ordinal(s) for s in shifted.column_ids]


@_needs_frozen_run
def test_llm_template_sensitivity_reproduces_the_supplied_statistics():
    """The independently recomputed sensitivity must reproduce the values
    supplied alongside the provenance statement. Reported to the packet's
    six-decimal precision; float-level differences are expected and fine,
    a real disagreement is not."""
    from rulereveal.content_freeze import ContentFreezeSources, task5_sensitivity, task5_template_audit

    supplied_path = REPO_ROOT / "docs" / "provenance" / "LLM_DEPLOYMENT_SUBSAMPLE_SENSITIVITY.json"
    if not supplied_path.is_file():
        pytest.skip("supplied sensitivity evidence not present")
    supplied = {row["bank"]: row for row in json.loads(supplied_path.read_text(encoding="utf-8"))}

    sources = ContentFreezeSources(
        core_matrices=_core_matrices_root(), main_results=BANK, robustness=BANK,
        llm_case_study=BANK, menu_banks=BANK, llm_published_slot=_llm_slot(),
    )
    audit = task5_template_audit(sources)
    recomputed = task5_sensitivity(sources, audit)
    for bank, expected in supplied.items():
        actual = recomputed[bank]
        assert actual["pearson_correlation"] == pytest.approx(expected["pearson"], abs=1e-12)
        assert actual["spearman_correlation"] == pytest.approx(expected["spearman"], abs=1e-12)
        assert actual["mean_absolute_difference"] == pytest.approx(expected["mad"], abs=1e-12)
        assert actual["max_absolute_difference"] == pytest.approx(expected["maxad"], abs=1e-12)
        assert actual["full_bank_menus"] == expected["n_full"]
        assert actual["llm_template_menus"] == expected["n_sub"]


def _core_matrices_root() -> Path:
    """The EXTERNAL (official) core-matrices payload, materialized from the
    configured live artifact store's Input archive -- never guessed from a
    path, and never the 18-agent demo library."""
    return _live_input_dir("core_matrices")


# --- Task 6: the repeat pass spans two files -------------------------------


def _repeat_row(agent, menu, rep, action, *, attempt=1, flags="", backend="openai",
                prompt=100, completion=20, latency=2.0, call_id=None):
    transcript = [{"prompt_tokens": prompt, "completion_tokens": completion, "latency_seconds": latency}]
    if attempt > 1:
        transcript.insert(0, {"prompt_tokens": prompt, "completion_tokens": completion, "latency_seconds": latency})
    return {
        "agent_id": agent, "menu_id": menu, "repetition": str(rep), "attempt_number": str(attempt),
        "action": action, "flags": flags, "backend": backend, "run_id": "r", "domain": "subset",
        "prompt_tokens": str(prompt), "completion_tokens": str(completion),
        "latency_seconds": str(latency), "provider_call_id": call_id or f"{agent}-{menu}-{rep}",
        "transcript": json.dumps(transcript),
    }


def _official_sources(root: Path):
    """A sources object whose only relevant property is track=Official, so a
    paper-design violation raises the way it does for the real bundle."""
    from rulereveal.content_freeze import ContentFreezeSources

    return ContentFreezeSources(
        core_matrices=root, main_results=root, robustness=root,
        llm_case_study=root, menu_banks=root, llm_published_slot=root, official=True,
    )


def _demo_sources(root: Path):
    from rulereveal.content_freeze import ContentFreezeSources

    return ContentFreezeSources(
        core_matrices=root, main_results=root, robustness=root,
        llm_case_study=root, menu_banks=root, llm_published_slot=root, official=False,
    )


def _write_repeat_pass(slot: Path, *, repeats=7, agents=15, menus=8, retry_cells=0):
    from rulereveal.content_freeze import REPEAT_PASS_FILES, write_csv
    rows = []
    for a in range(agents):
        for m in range(menus):
            for rep in range(repeats):
                retry = 2 if (retry_cells and a * menus + m < retry_cells and rep == 0) else 1
                rows.append(_repeat_row(f"A{a}", f"SUB-CAND-{m:06d}", rep, f"act{rep % 2}", attempt=retry))
    slot.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    split = [r for r in rows if int(r["repetition"]) < 3], [r for r in rows if int(r["repetition"]) >= 3]
    for name, part in zip(REPEAT_PASS_FILES, split):
        write_csv(slot / name, part, columns)
    return rows


def test_repeat_pass_requires_both_halves(tmp_path):
    """The original bundle shipped only the first half, which is what made an
    earlier audit see three repeats and fail to reconcile the manuscript. A
    missing half must raise, never be summarised as if complete."""
    from rulereveal.content_freeze import ContentFreezeSources, _load_repeat_pass_calls

    slot = tmp_path / "slot"
    _write_repeat_pass(slot)
    (slot / "provenance_calls_extra.csv").unlink()
    sources = ContentFreezeSources(
        core_matrices=tmp_path, main_results=tmp_path, robustness=tmp_path,
        llm_case_study=tmp_path, menu_banks=tmp_path, llm_published_slot=slot,
    )
    with pytest.raises(FileNotFoundError, match="provenance_calls_extra.csv"):
        _load_repeat_pass_calls(sources)


def test_repeat_pass_shape_rejects_a_partial_pass(tmp_path):
    from rulereveal.content_freeze import _require_repeat_pass_shape

    rows = _write_repeat_pass(tmp_path / "s", repeats=3)
    with pytest.raises(ValueError, match="repetitions"):
        _require_repeat_pass_shape(_official_sources(tmp_path), rows)


def test_repeat_pass_shape_rejects_duplicated_call_ids(tmp_path):
    """A duplicated provider_call_id is the signature of a file copied or
    concatenated onto itself -- the cheapest way a 'seven-repeat' pass could
    be faked from a three-repeat one."""
    from rulereveal.content_freeze import _require_repeat_pass_shape

    rows = _write_repeat_pass(tmp_path / "s")
    rows[1]["provider_call_id"] = rows[0]["provider_call_id"]
    with pytest.raises(ValueError, match="duplicated provider_call_id"):
        _require_repeat_pass_shape(_official_sources(tmp_path), rows)


def test_api_calls_sum_attempts_rather_than_counting_rows(tmp_path):
    """Each row is one DECISION; attempt_number says how many calls it cost.
    Counting rows would report 840 calls where the manuscript says 957."""
    from rulereveal.content_freeze import _require_repeat_pass_shape

    rows = _write_repeat_pass(tmp_path / "s", retry_cells=10)
    shape = _require_repeat_pass_shape(_official_sources(tmp_path), rows)
    assert shape["decisions"] == 15 * 8 * 7
    assert shape["retries"] == 10
    assert shape["api_calls"] == shape["decisions"] + 10


def test_tokens_come_from_the_transcript_not_the_flat_columns(tmp_path):
    """The flat columns hold only each decision's final attempt. Reading them
    instead of the transcript is exactly the 88,983-token undercount the
    supplement quantifies."""
    from rulereveal.content_freeze import _require_repeat_pass_shape

    rows = _write_repeat_pass(tmp_path / "s", retry_cells=10)
    shape = _require_repeat_pass_shape(_official_sources(tmp_path), rows)
    # 10 retried decisions carry a second transcript attempt of 100+20.
    assert shape["total_tokens"] == shape["final_attempt_only_tokens"] + 10 * 120


# --- withdrawn claims keep their history -----------------------------------


def test_withdrawn_verdict_is_neither_yes_nor_no():
    from rulereveal.content_freeze import WITHDRAWN_VERDICT

    assert WITHDRAWN_VERDICT not in ("verified_yes", "verified_no")


def test_every_withdrawn_claim_records_what_was_asserted_and_why_it_went():
    """A withdrawn row must carry the manuscript's original value, where it
    was asserted, and the decision that removed it. Without all three a
    reader cannot tell 'never claimed' from 'claimed, failed, withdrawn'."""
    from rulereveal.content_freeze import WITHDRAWAL_DECISION, WITHDRAWN_MANUSCRIPT_CLAIMS

    assert len(WITHDRAWN_MANUSCRIPT_CLAIMS) == 5
    for claim in WITHDRAWN_MANUSCRIPT_CLAIMS:
        assert claim["claim_id"] and claim["description"]
        assert claim["manuscript_value"] is not None
        assert "line" in claim["locations"]
    assert "declined" in WITHDRAWAL_DECISION and "shifted_deployment/regret" in WITHDRAWAL_DECISION


def test_manifest_is_pinned_to_a_named_manuscript_revision():
    """The manifest compares against a SPECIFIC manuscript text. An
    approved-but-unapplied prose change must keep showing as a discrepancy,
    which only works if the audited revision is explicit."""
    from rulereveal.content_freeze import AUDITED_MANUSCRIPT_REVISION

    # Names a file, and may additionally name which replacement packets are
    # applied -- "paper-v10.tex" and "paper-v10.tex with packet v4 applied"
    # are different manuscripts and the manifest must say which it audited.
    assert ".tex" in AUDITED_MANUSCRIPT_REVISION


def test_four_verdicts_are_distinct_and_only_verified_no_signals_a_defect():
    """The gate must distinguish "the evidence contradicts the paper" from
    "the paper no longer says this" and from "no artifact can ever settle
    this". Collapsing them would either report resolved items as failures or
    hide a manuscript number from the manifest entirely."""
    from rulereveal.content_freeze import NOT_RECOMPUTABLE_VERDICT, WITHDRAWN_VERDICT

    verdicts = {"verified_yes", "verified_no", WITHDRAWN_VERDICT, NOT_RECOMPUTABLE_VERDICT}
    assert len(verdicts) == 4


def test_not_recomputable_is_reserved_for_evidence_outside_the_package():
    from rulereveal.content_freeze import NOT_RECOMPUTABLE_VERDICT

    row = ClaimRow(
        claim_id="study_total_provider_charge", section="Supplement",
        claim_short_description="provider charge", metric="provider_billing",
        value="", unit="USD", manuscript_value=327,
        source_script_or_notebook="not recomputable",
        source_output="provider billing; no bundle carries billing records",
        verified=NOT_RECOMPUTABLE_VERDICT, notes="rests on billing statements",
    ).to_manifest_row("run")
    # It still reports what the manuscript claims -- the row exists precisely
    # so the number is not invisible.
    assert "327" in row["notes"]
    assert row["verified_yes_no"] == NOT_RECOMPUTABLE_VERDICT


def test_verdict_derives_from_the_row_s_own_manuscript_value():
    """The expected value must appear exactly once per row. This module
    briefly shipped a row whose verdict compared against 5 while its own
    recorded expectation said 4, because the number was passed both to a
    _verdict() call and to manuscript_value. Deriving the verdict from
    manuscript_value makes that drift impossible."""
    row = ClaimRow(
        claim_id="c", section="s", claim_short_description="d", metric="m",
        value=4, unit="agents", source_script_or_notebook="x", source_output="y",
        manuscript_value=4, tolerance=0,
    ).to_manifest_row("run")
    assert row["verified_yes_no"] == "verified_yes"

    # Change only the recorded expectation: the verdict must follow it.
    row = ClaimRow(
        claim_id="c", section="s", claim_short_description="d", metric="m",
        value=4, unit="agents", source_script_or_notebook="x", source_output="y",
        manuscript_value=5, tolerance=0,
    ).to_manifest_row("run")
    assert row["verified_yes_no"] == "verified_no"
    assert "5" in row["notes"] and "4" in row["notes"]


def test_an_explicit_verdict_still_wins_over_derivation():
    """withdrawn and not_recomputable rows set their verdict directly and
    must not be overridden by a tolerance comparison."""
    from rulereveal.content_freeze import WITHDRAWN_VERDICT

    row = ClaimRow(
        claim_id="c", section="s", claim_short_description="d", metric="m",
        value="", unit="", source_script_or_notebook="x", source_output="y",
        manuscript_value=0.98, verified=WITHDRAWN_VERDICT,
    ).to_manifest_row("run")
    assert row["verified_yes_no"] == WITHDRAWN_VERDICT


# --- Demo track: same files, shortfalls recorded rather than raised ---------


def test_demo_track_summarises_a_partial_repeat_pass_instead_of_raising(tmp_path):
    """The Demo bundle exists to show the SHAPE of the deliverable set.

    Raising on a demo-scale fixture leaves the Demo bundle with no
    repeat-pass content at all, which is the one thing that track is for
    showing. It must summarise what it has and say where the shape departs
    from the design.
    """
    from rulereveal.content_freeze import _require_repeat_pass_shape

    rows = _write_repeat_pass(tmp_path / "s", repeats=3, agents=2, menus=4)
    shape = _require_repeat_pass_shape(_demo_sources(tmp_path), rows)
    assert shape["num_agents"] == 2
    assert shape["decisions"] == len(rows)
    problems = " ".join(shape["shape_problems"])
    assert "2 agents, expected 15" in problems
    assert "4 menus, expected 8" in problems


def test_official_track_still_refuses_a_partial_repeat_pass(tmp_path):
    """The Demo tolerance must not have loosened Official."""
    from rulereveal.content_freeze import _require_repeat_pass_shape

    rows = _write_repeat_pass(tmp_path / "s", repeats=3, agents=2, menus=4)
    with pytest.raises(ValueError, match="unexpected shape"):
        _require_repeat_pass_shape(_official_sources(tmp_path), rows)


def test_a_conforming_pass_records_no_shape_problems(tmp_path):
    from rulereveal.content_freeze import _require_repeat_pass_shape

    rows = _write_repeat_pass(tmp_path / "s")
    for sources in (_official_sources(tmp_path), _demo_sources(tmp_path)):
        assert _require_repeat_pass_shape(sources, rows)["shape_problems"] == []


def test_bootstrap_design_shortfall_raises_on_official_and_is_recorded_on_demo(tmp_path):
    from rulereveal.content_freeze import (
        REQUIRED_BOOTSTRAP_REPETITIONS,
        _require_bootstrap_design,
    )

    entry = {"num_repetitions": 20}
    with pytest.raises(ValueError, match="requires 500 bootstrap replicates"):
        _require_bootstrap_design(_official_sources(tmp_path), entry, "subset/matched/action")
    recorded = _require_bootstrap_design(_demo_sources(tmp_path), entry, "subset/matched/action")
    assert "20" in recorded and str(REQUIRED_BOOTSTRAP_REPETITIONS) in recorded

    conforming = {"num_repetitions": REQUIRED_BOOTSTRAP_REPETITIONS}
    assert _require_bootstrap_design(_official_sources(tmp_path), conforming, "k") == ""
    assert _require_bootstrap_design(_demo_sources(tmp_path), conforming, "k") == ""


def test_demo_track_resolves_the_demo_robustness_filenames(tmp_path):
    """content_freeze knows artifacts by their clean Official names; the Demo
    track writes several of them with a "_demo" infix. Reading the Official
    name off a Demo directory would silently find nothing."""
    official = _official_sources(tmp_path)
    demo = _demo_sources(tmp_path)
    assert official.robustness_file("bootstrap_summary.json").name == "bootstrap_summary.json"
    assert demo.robustness_file("bootstrap_summary.json").name == "bootstrap_demo_summary.json"
    assert demo.main_results_file("cross_regime.json").name == "cross_regime_demo.json"
    # A filename with no Demo counterpart is shared, not mangled.
    assert demo.robustness_file("figure2_source_data.json").name == "figure2_source_data.json"


# --------------------------------------------------------------------------
# Task 10 -- duplicate-policy and leakage audit
# --------------------------------------------------------------------------

# Three menus, and the fixture is built so the answer over the FULL bank
# differs from the answer over any prefix of it. R0 and R1 agree on M0/M1
# and split only on M2, so a reader of the first two menus would call them
# one policy; over the whole bank they are two. E0 reproduces R2 exactly.
# E1 shadows R0 on M0/M1 and diverges on M2, so it is the agent that a
# suite-only audit would wrongly report as a duplicate.
_TASK10_REFERENCE = {
    "R0": ("a", "a", "a"),
    "R1": ("a", "a", "b"),
    "R2": ("b", "b", "b"),
    "R3": ("b", "b", "b"),
}
_TASK10_EVALUATION = {
    "E0": ("b", "b", "b"),
    "E1": ("a", "a", "c"),
    "E2": ("c", "c", "c"),
    "E3": ("a", "a", "a"),
}
_TASK10_REGISTRY = {
    "E0": ("test", True),
    "E1": ("test", True),
    "E2": ("test", False),
    "E3": ("calibration", True),
}


def _write_task10_fixture(root: Path) -> Path:
    from rulereveal.content_freeze import write_csv

    matrices = root / "core_matrices"
    menus = ("M0", "M1", "M2")
    for domain in ("subset", "scheduling"):
        for name, table in (("actions.csv", _TASK10_REFERENCE), ("evaluation_actions.csv", _TASK10_EVALUATION)):
            write_csv(
                matrices / domain / "candidate" / name,
                [{"agent_id": a, **dict(zip(menus, v))} for a, v in table.items()],
                ("agent_id", *menus),
            )
    write_csv(
        matrices / "agent_registry.csv",
        [
            {"agent_id": a, "domain": d, "split": split, "represented_family": str(represented)}
            for d in ("subset", "scheduling")
            for a, (split, represented) in _TASK10_REGISTRY.items()
        ],
        ("agent_id", "domain", "split", "represented_family"),
    )
    return root


def _task10_rows(root: Path, domain: str = "subset") -> dict[str, dict]:
    import rulereveal.content_freeze as cf

    rows = cf.task10_duplicate_policy_audit(_task9_sources(_write_task10_fixture(root)))
    return {r["population"]: r for r in rows if r["domain"] == domain}


def test_duplicate_audit_counts_reference_agents_sharing_a_vector_self_exclusively(tmp_path):
    """R2 and R3 are identical; R0 and R1 differ only on the last menu.

    A count of 4 would mean R0/R1 were folded together, which is exactly the
    error a suite-only comparison makes.
    """
    row = _task10_rows(tmp_path)["reference_library"]
    assert row["num_agents_matching_a_reference_policy"] == 2
    assert sorted(row["matching_agent_ids"].split("|")) == ["R2", "R3"]
    assert row["num_distinct_action_vectors_within_population"] == 3
    assert row["num_duplicate_groups_within_population"] == 1
    assert row["largest_duplicate_group_size_within_population"] == 2
    assert row["match_is_self_exclusive"] is True


def test_duplicate_audit_uses_the_whole_bank_not_the_selected_prefix(tmp_path):
    """E1 matches R0 on M0/M1 and diverges only on M2.

    Counting it as a duplicate would mean the audit is measuring signature
    collision (which is what eps(S) reports) rather than policy identity.
    """
    row = _task10_rows(tmp_path)["represented_family_test"]
    assert row["num_agents_matching_a_reference_policy"] == 1
    assert row["matching_agent_ids"] == "E0"
    assert "E1" not in row["matching_agent_ids"]
    assert row["match_is_self_exclusive"] is False


def test_duplicate_audit_separates_families_and_excludes_calibration(tmp_path):
    """E3 reproduces R0 exactly but is a calibration agent, so it must not
    appear in any test-population count."""
    rows = _task10_rows(tmp_path)
    assert rows["represented_family_test"]["num_agents"] == 2
    assert rows["outside_family_test"]["num_agents"] == 1
    assert rows["outside_family_test"]["num_agents_matching_a_reference_policy"] == 0
    assert "E3" not in "|".join(r["matching_agent_ids"] for r in rows.values())


def test_duplicate_audit_covers_every_domain_and_population(tmp_path):
    import rulereveal.content_freeze as cf

    rows = cf.task10_duplicate_policy_audit(_task9_sources(_write_task10_fixture(tmp_path)))
    assert {(r["domain"], r["population"]) for r in rows} == {
        (d, p) for d in ("subset", "scheduling")
        for p in ("reference_library", "represented_family_test", "outside_family_test")
    }
    assert all(r["num_candidate_menus"] == 3 for r in rows)
    assert all(r["num_reference_agents"] == 4 for r in rows)


def test_duplicate_audit_rejects_mismatched_menu_banks(tmp_path):
    """Comparing vectors column-by-column is meaningful only if both
    matrices span the same bank; a mismatch would otherwise read as
    'no duplicates anywhere'."""
    import rulereveal.content_freeze as cf
    from rulereveal.content_freeze import write_csv

    root = _write_task10_fixture(tmp_path)
    write_csv(
        root / "core_matrices" / "subset" / "candidate" / "evaluation_actions.csv",
        [{"agent_id": a, "M0": v[0], "M1": v[1]} for a, v in _TASK10_EVALUATION.items()],
        ("agent_id", "M0", "M1"),
    )
    with pytest.raises(ValueError, match="different menu banks"):
        cf.task10_duplicate_policy_audit(_task9_sources(root))


def test_bank_completeness_counts_collection_not_analysis_membership(tmp_path):
    """A configuration excluded from the final analysis can still have a
    complete collected bank.

    Reading completeness off the analysis matrices made every excluded
    agent look uncollected, which is how llm_attrition.csv came to deny
    seven candidate banks the manuscript reports.
    """
    import rulereveal.content_freeze as cf
    from rulereveal.content_freeze import write_csv

    slot = tmp_path / "slot"
    # EXCLUDED is absent from the analysis matrix but has a full candidate bank.
    rows = []
    for agent, banks in (("KEPT", ("candidate", "matched", "shifted")), ("EXCLUDED", ("candidate",))):
        for bank in banks:
            size = 500 if bank == "candidate" else 250
            rows += [{"agent_id": agent, "bank": bank, "menu_id": f"M{i}"} for i in range(size)]
    write_csv(slot / "parsed_actions_LONG.csv", rows, ("agent_id", "bank", "menu_id"))
    write_csv(
        slot / "matrices" / "llm" / "subset" / "candidate" / "actions.csv",
        [{"agent_id": "KEPT", "M0": "a"}], ("agent_id", "M0"),
    )

    banks = cf._llm_collected_banks(cf.ContentFreezeSources(
        core_matrices=slot, main_results=slot, robustness=slot,
        llm_case_study=slot, menu_banks=slot, llm_published_slot=slot,
    ))
    assert banks["candidate"] == {"KEPT", "EXCLUDED"}
    assert banks["matched_deployment"] == {"KEPT"}
    assert banks["shifted_deployment"] == {"KEPT"}


def test_bank_completeness_requires_a_full_bank_not_merely_some_rows(tmp_path):
    """A partial collection is not a complete bank."""
    import rulereveal.content_freeze as cf
    from rulereveal.content_freeze import write_csv

    slot = tmp_path / "slot"
    write_csv(
        slot / "parsed_actions_LONG.csv",
        [{"agent_id": "PARTIAL", "bank": "candidate", "menu_id": f"M{i}"} for i in range(499)],
        ("agent_id", "bank", "menu_id"),
    )
    banks = cf._llm_collected_banks(cf.ContentFreezeSources(
        core_matrices=slot, main_results=slot, robustness=slot,
        llm_case_study=slot, menu_banks=slot, llm_published_slot=slot,
    ))
    assert banks["candidate"] == set()
