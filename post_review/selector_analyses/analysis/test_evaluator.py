"""Scientific regression checks against the submitted prediction functions.

Run with the supplementary ``benchmark_pipeline/src`` on PYTHONPATH:
    python -m unittest discover -s analysis -p test_evaluator.py -v
"""

import unittest

import numpy as np
import pandas as pd

from evaluator import CutoffRule, TargetBank, evaluate_suite
from rulereveal import novelty
from rulereveal.content_freeze import predict_score_nearest_neighbour


class EvaluatorContractTests(unittest.TestCase):
    def setUp(self):
        self.references = ["r_b", "r_a", "r_c"]
        self.tests = ["h_tie", "h_far"]
        self.menus = ["m2", "m1"]
        ids = self.references + self.tests
        self.actions = pd.DataFrame(
            [["a", "a"], ["a", "a"], ["b", "b"], ["a", "a"], ["a", "b"]],
            index=ids, columns=self.menus,
        )
        self.scores = pd.DataFrame(
            [[0.1, 0.3], [0.1, 0.3], [0.7, 0.6], [0.1, 0.3], [0.2, 0.4]],
            index=ids, columns=self.menus,
        )
        self.construction = TargetBank(
            "A", pd.DataFrame([[0.1, 0.3], [0.5, 0.7], [0.8, 0.9]], index=self.references, columns=["d1", "d2"]),
        )
        self.target = TargetBank(
            "B", pd.DataFrame([[0.3, 0.4], [0.2, 0.9]], index=self.tests, columns=["d3", "d4"]),
            pd.DataFrame(
                [["x", "x"], ["x", "y"], ["y", "y"], ["x", "x"], ["y", "x"]],
                index=ids, columns=["d3", "d4"],
            ),
        )

    def run_evaluator(self, **overrides):
        kwargs = dict(
            library_ids=self.references, selected_menu_ids=self.menus,
            candidate_actions=self.actions, candidate_regrets=self.scores,
            construction_targets=self.construction, test_targets=self.target,
            evaluation_ids=self.tests, cutoff_rule=CutoffRule("unconditional", 1.0),
            readouts=("action_signature", "score_nn_l1", "score_nn_l2", "library_mean"),
        )
        kwargs.update(overrides)
        return evaluate_suite(**kwargs)

    def test_exact_production_equivalence_and_all_ties(self):
        got = self.run_evaluator().set_index(["agent_id", "readout"])
        reference_mean = {a: float(self.construction.regrets.loc[a].to_numpy().mean()) for a in self.references}
        actual_mean = {a: float(self.target.regrets.loc[a].to_numpy().mean()) for a in self.tests}
        reference_actions = {a: self.actions.loc[a].tolist() for a in self.references}
        reference_scores = {a: self.scores.loc[a].tolist() for a in self.references}
        records = novelty.compute_predictions(
            {a: self.actions.loc[a].tolist() for a in self.tests}, reference_actions,
            reference_mean, actual_mean, "subset", dict.fromkeys(self.tests, "test"), dict.fromkeys(self.tests, True),
        )
        for record in records:
            row = got.loc[(record.agent_id, "action_signature")]
            self.assertEqual(row.predicted_regret, record.predicted_regret)
            self.assertEqual(row.prediction_error, record.prediction_error)
            self.assertEqual(row.novelty_score, record.novelty_score)
            self.assertEqual(row.nearest_reference_tie_ids, "|".join(record.nearest_reference_tie_ids))
            self.assertEqual(row.signature_free_baseline_prediction, record.signature_free_baseline_prediction)
        self.assertEqual(got.loc[("h_tie", "action_signature")].nearest_reference_tie_ids, "r_a|r_b")
        self.assertEqual(got.loc[("h_tie", "action_signature")].mean_deployment_behavioral_distance, 0.25)
        for agent in self.tests:
            for norm in ("l1", "l2"):
                prediction, ties = predict_score_nearest_neighbour(self.scores.loc[agent].tolist(), reference_scores, reference_mean, norm=norm)
                row = got.loc[(agent, "score_nn_" + norm)]
                self.assertEqual(row.predicted_regret, prediction)
                self.assertEqual(row.nearest_reference_tie_ids, "|".join(ties))

    def test_changing_evaluation_targets_cannot_change_predictions_or_ties(self):
        original = self.run_evaluator()
        changed = self.run_evaluator(test_targets=TargetBank("different evaluation target", self.target.regrets * 0, self.target.actions))
        for column in ("predicted_regret", "nearest_reference_tie_ids", "novelty_score", "decision"):
            self.assertEqual(original[column].tolist(), changed[column].tolist())
        self.assertNotEqual(original.actual_regret.tolist(), changed.actual_regret.tolist())

    def test_abstain_all_distinct_from_zero_and_missing_actions_rejected(self):
        zero = self.run_evaluator(cutoff_rule=CutoffRule("fixed_zero", 0.0))
        abstain_all = self.run_evaluator(cutoff_rule=CutoffRule("paper_no_eligible_cutoff", None))
        self.assertTrue((zero[zero.agent_id == "h_tie"].decision == "accept").all())
        self.assertTrue((abstain_all.decision == "abstain").all())
        incomplete = self.actions.copy()
        incomplete.loc["h_tie", "m2"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing actions"):
            self.run_evaluator(candidate_actions=incomplete)

    def test_library_mask_and_label_order_are_respected(self):
        full = self.run_evaluator()
        masked = self.run_evaluator(library_ids=["r_c"])
        self.assertTrue((masked.nearest_reference_tie_ids == "r_c").all())
        self.assertFalse(full.predicted_regret.equals(masked.predicted_regret))
        reordered = self.run_evaluator(candidate_actions=self.actions.iloc[::-1, ::-1], candidate_regrets=self.scores.iloc[::-1, ::-1])
        self.assertEqual(full.predicted_regret.tolist(), reordered.predicted_regret.tolist())


if __name__ == "__main__":
    unittest.main()
