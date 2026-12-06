"""Tests for rulereveal.robustness_bundle: Robustness-specific required-
component evaluation for bundle readiness.
"""

from __future__ import annotations

from rulereveal.robustness_bundle import required_robustness_components


def _all_present(**overrides):
    base = dict(
        bootstrap_available=True, cross_regime_available=True, exact_solver_available=True,
        theorem_checks_available=True, claim_audit_available=True, bootstrap_is_paper_run=True,
        remaining_baselines_available=True, runtime_memory_available=True,
    )
    base.update(overrides)
    return required_robustness_components(**base)


def test_all_components_present_and_paper_run():
    components = _all_present()
    assert all(c.present for c in components)
    bootstrap = next(c for c in components if "bootstrap" in c.name)
    assert bootstrap.detail == ""


def test_missing_component_reported():
    components = _all_present(exact_solver_available=False, exact_solver_detail="not yet run")
    solver = next(c for c in components if "exact-selection" in c.name)
    assert solver.present is False
    assert solver.detail == "not yet run"


def test_smoke_test_bootstrap_is_present_but_labeled_non_paper():
    components = _all_present(bootstrap_is_paper_run=False)
    bootstrap = next(c for c in components if "bootstrap" in c.name)
    assert bootstrap.present is True
    assert "smoke-test" in bootstrap.detail
    assert "not yet a confirmed paper-scale run" in bootstrap.detail


def test_smoke_test_label_appends_to_existing_detail():
    components = _all_present(bootstrap_is_paper_run=False, bootstrap_detail="20 repetitions, base_seed=1")
    bootstrap = next(c for c in components if "bootstrap" in c.name)
    assert "20 repetitions" in bootstrap.detail
    assert "smoke-test" in bootstrap.detail


def test_returns_every_source_of_truth_component():
    """Source of Truth Section 10's component list for
    03_robustness_seed2099.zip: bootstrap, cross-regime, exact-solver
    sweep, the remaining K-center/facility-location/max-regret baselines,
    runtime and memory, theorem-construction checks, and the claim audit."""
    names = [c.name for c in _all_present()]
    assert len(names) == 7, names
    assert any("bootstrap" in n for n in names)
    assert any("cross-regime" in n for n in names)
    assert any("exact-selection" in n for n in names)
    assert any("remaining baselines" in n for n in names)
    assert any("runtime and memory" in n for n in names)
    assert any("theorem" in n for n in names)
    assert any("claim audit" in n for n in names)


def test_missing_runtime_memory_is_reported():
    components = _all_present(runtime_memory_available=False, runtime_memory_detail="not yet measured")
    component = next(c for c in components if "runtime and memory" in c.name)
    assert component.present is False
    assert component.detail == "not yet measured"


def test_missing_remaining_baselines_is_reported():
    components = _all_present(remaining_baselines_available=False, remaining_baselines_detail="not yet run")
    component = next(c for c in components if "remaining baselines" in c.name)
    assert component.present is False
    assert component.detail == "not yet run"


def test_missing_bootstrap_entirely_has_no_smoke_test_label():
    components = _all_present(bootstrap_available=False, bootstrap_detail="not run yet")
    bootstrap = next(c for c in components if "bootstrap" in c.name)
    assert bootstrap.present is False
    assert bootstrap.detail == "not run yet"  # no spurious "smoke-test" label when absent entirely
