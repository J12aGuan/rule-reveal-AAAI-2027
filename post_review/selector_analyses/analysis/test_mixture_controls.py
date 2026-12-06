"""Mixture protocol checks with distinct endpoint distances and paired targets."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "supplementary" / "benchmark_pipeline" / "src"))
import numpy as np
import pandas as pd
from evaluator import TargetBank
from mixture_controls import align_paired_targets, mixture_target, safe_ratio, add_ratio_columns
from selection import select_suites, suite_diagnostics


class MixtureControlsTests(unittest.TestCase):
    def test_pairing_uses_recorded_template_ids_and_mixed_targets_preserve_endpoints(self):
        matched = pd.DataFrame([[.8, .2], [.6, .4]], index=["a", "b"], columns=["m2", "m1"])
        shifted = pd.DataFrame([[.9, .1], [.7, .3]], index=["b", "a"], columns=["s1", "s2"])
        data = SimpleNamespace(domain="synthetic", menu_metadata={
            "matched_deployment": pd.DataFrame({"menu_id": ["m2", "m1"], "base_menu_id": ["t2", "t1"]}),
            "shifted_deployment": pd.DataFrame({"menu_id": ["s2", "s1"], "base_menu_id": ["t2", "t1"]})},
            targets={"matched_deployment": TargetBank("m", matched), "shifted_deployment": TargetBank("s", shifted)})
        aligned, pairing = align_paired_targets(data)
        self.assertEqual(list(aligned["matched_deployment"].columns), ["t1", "t2"])
        self.assertEqual(pairing[0]["matched_menu_id"], "m1")
        self.assertEqual(pairing[0]["shifted_menu_id"], "s1")
        self.assertEqual(aligned["shifted_deployment"].loc["a", "t1"], .7)
        left, right = aligned["matched_deployment"], aligned["shifted_deployment"]
        pd.testing.assert_frame_equal(mixture_target(left, right, 1, bank_id="end").regrets, left)
        pd.testing.assert_frame_equal(mixture_target(left, right, 0, bank_id="end").regrets, right)
        mixed = mixture_target(left, right, .25, bank_id="mix")
        np.testing.assert_allclose(mixed.regrets.mean(axis=1), .25 * left.mean(axis=1) + .75 * right.mean(axis=1))
        self.assertIsNone(mixed.actions)

    def test_explicit_labeled_reference_distance_changes_weighted_selector_and_diagnostics(self):
        actions = pd.DataFrame([["x", "x"], ["x", "y"], ["y", "x"]], index=["a", "b", "c"], columns=["m0", "m1"])
        regrets = pd.DataFrame(0., index=actions.index, columns=actions.columns)
        deployment = pd.DataFrame("x", index=actions.index, columns=["d"])
        ab = pd.DataFrame([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]], index=actions.index, columns=actions.index)
        ac = pd.DataFrame([[0., 0., 1.], [0., 0., 0.], [1., 0., 0.]], index=actions.index, columns=actions.index)
        kwargs = dict(candidate_actions=actions, candidate_regrets=regrets, deployment_actions=deployment,
            deployment_regrets=None, priors=np.full(3, 1/3), embeddings=None, budget=1, task="J3",
            domain="synthetic", methods=("rulereveal",))
        self.assertEqual(select_suites(**kwargs, distance_matrix=ab.loc[["c", "b", "a"], ["b", "a", "c"]])[0].selected_menu_ids, ["m1"])
        self.assertEqual(select_suites(**kwargs, distance_matrix=ac)[0].selected_menu_ids, ["m0"])
        diagnostic = suite_diagnostics(actions, deployment, np.full(3, 1/3), ["m0"], distance_matrix=ab)
        self.assertAlmostEqual(diagnostic["A"], 1/9)
        self.assertEqual(diagnostic["diagnostic_radius"], 1.)
        with self.assertRaises(ValueError):
            select_suites(**kwargs, distance_matrix=np.ones((2, 2)))

    def test_zero_denominator_ratios_are_missing_and_endpoint_wrong_regime_is_explicit(self):
        self.assertEqual(safe_ratio(2, 0), {"value": None, "numerator": 2, "denominator": 0, "zero_denominator": True})
        grid = pd.DataFrame([
            {"domain": "x", "mixture_lambda": 1., "budget": 8, "readout": "action", "population": "test", "strategy": "mixture_weighted", "A": 0., "mae": .01},
            {"domain": "x", "mixture_lambda": 1., "budget": 8, "readout": "action", "population": "test", "strategy": "shifted_weighted", "A": .1, "mae": .02}])
        output = add_ratio_columns(grid)
        row = output.iloc[1]
        self.assertTrue(row.A_ratio_zero_denominator)
        self.assertTrue(pd.isna(row.A_ratio_to_mixture_weighted))
        self.assertTrue(row.wrong_regime_endpoint_comparison)
        self.assertEqual(row.wrong_regime_penalty_mae, 2.)


if __name__ == "__main__":
    unittest.main()
