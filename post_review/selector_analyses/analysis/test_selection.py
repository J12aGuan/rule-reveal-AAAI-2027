"""Protocol checks against submitted selectors and hand-computable diagnostics."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "supplementary" / "benchmark_pipeline" / "src"))
import numpy as np
import pandas as pd

from selection import select_suites, suite_diagnostics, stable_seed
from rulereveal.j2 import compute_action_distance, build_pair_weights, build_pair_index, build_menu_coverage
from rulereveal.j3 import rulereveal_greedy
from rulereveal.j4 import score_profile_coreset
from rulereveal.j5 import (unweighted_disagreement, max_average_regret,
                           kcenter_menu_diversity, facility_location_coreset)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.actions = pd.DataFrame([["x", "x", "y", "y"], ["x", "y", "x", "y"],
                                     ["y", "x", "x", "y"]], index=["a", "b", "c"], columns=["m0", "m1", "m2", "m3"])
        self.regrets = pd.DataFrame([[0., .1, .2, .3], [.2, .4, .1, 0.], [.3, 0., .2, .1]],
                                    index=self.actions.index, columns=self.actions.columns)
        self.deployment = pd.DataFrame([["x", "x"], ["x", "y"], ["y", "y"]], index=self.actions.index)
        self.embeddings = pd.DataFrame({"menu_id": self.actions.columns, "menu_index": range(4), "feature": [0., 1., 3., 8.]})
        self.priors = np.full(3, 1. / 3)

    def call(self, **overrides):
        kwargs = dict(candidate_actions=self.actions, candidate_regrets=self.regrets,
                      deployment_actions=self.deployment, deployment_regrets=None,
                      priors=self.priors, embeddings=self.embeddings, budget=2,
                      task="J1", domain="synthetic", bank="candidate", exact_budget=False)
        kwargs.update(overrides)
        return select_suites(**kwargs)

    def test_each_deterministic_suite_matches_submitted_function(self):
        menus = list(self.actions.columns)
        pairs = build_pair_index(3)
        weights = build_pair_weights(compute_action_distance(self.deployment.to_numpy(), np.full(2, .5)), self.priors, "graded")
        expected = {
            "rulereveal": rulereveal_greedy(build_menu_coverage(self.actions.to_numpy()), [weights[i, j] for i, j in pairs], 2, pairs, menus),
            "unweighted_disagreement": unweighted_disagreement(self.actions.to_numpy(), menus, 2),
            "max_average_regret": max_average_regret(self.regrets.to_numpy(), self.priors, menus, 2),
            "kcenter": kcenter_menu_diversity(self.embeddings[["feature"]].to_numpy(), menus, 2),
            "facility_location": facility_location_coreset(self.embeddings[["feature"]].to_numpy(), menus, 2),
            "score_profile_coreset": score_profile_coreset(self.regrets.to_numpy(), menus, 2),
        }
        suites = self.call()
        self.assertEqual(len(suites), 106)
        for suite in suites[:6]:
            self.assertEqual(suite.selected_menu_ids, expected[suite.method].selected_menu_ids)

    def test_random_draws_are_paired_across_regime_and_budget_exactness_is_explicit(self):
        left = [s for s in self.call() if s.method == "random"]
        right = [s for s in self.call(deployment_actions=self.deployment.iloc[:, ::-1]) if s.method == "random"]
        self.assertEqual(left, right)
        self.assertEqual(left[0].seed, stable_seed("J1", "synthetic", "candidate", 0))
        constant = self.actions.copy()
        constant.loc[:, :] = "x"
        exact = self.call(candidate_actions=constant, exact_budget=True)
        rr = next(s for s in exact if s.method == "rulereveal")
        self.assertEqual(rr.selected_menu_ids, ["m0", "m1"])
        self.assertEqual(rr.padding_count, 2)

    def test_diagnostics_match_unresolved_pair_definition(self):
        empty = suite_diagnostics(self.actions, self.deployment, self.priors, [])
        first = suite_diagnostics(self.actions, self.deployment, self.priors, ["m0"])
        full = suite_diagnostics(self.actions, self.deployment, self.priors, list(self.actions.columns))
        self.assertAlmostEqual(empty["A"], (0.5 + 1.0 + 0.5) / 9)
        self.assertAlmostEqual(first["A"], 0.5 / 9)
        self.assertEqual(first["diagnostic_radius"], .5)
        self.assertEqual(full["A"], 0.)
        self.assertEqual(full["diagnostic_radius"], 0.)


if __name__ == "__main__":
    unittest.main()
