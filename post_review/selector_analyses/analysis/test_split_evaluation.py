"""J2 pairing, target-access separation and aggregation checks."""

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from evaluator import TargetBank
from split_evaluation import _fold_summary, fold_target_banks, make_deployment_folds


class SplitEvaluationTests(unittest.TestCase):
    def metadata(self):
        return {"subset": {
            "matched_deployment": pd.DataFrame({"menu_id": ["m4", "m2", "m1", "m3"], "base_menu_id": ["t4", "t2", "t1", "t3"]}),
            "shifted_deployment": pd.DataFrame({"menu_id": ["s2", "s3", "s4", "s1"], "base_menu_id": ["t2", "t3", "t4", "t1"]}),
        }}

    def test_pairing_uses_template_ids_not_row_order(self):
        metadata = self.metadata()
        first = make_deployment_folds(metadata, expected_templates=4)
        changed_order = {"subset": {bank: frame.iloc[::-1] for bank, frame in metadata["subset"].items()}}
        second = make_deployment_folds(changed_order, expected_templates=4)
        self.assertEqual(first.to_dict("records"), second.to_dict("records"))
        self.assertEqual(first.half.value_counts().to_dict(), {"A": 2, "B": 2})
        for row in first.itertuples():
            self.assertEqual(row.matched_menu_id[1:], row.shifted_menu_id[1:])
        metadata["subset"]["shifted_deployment"].loc[0, "base_menu_id"] = "unexpected_template"
        with self.assertRaisesRegex(ValueError, "sets differ"):
            make_deployment_folds(metadata, expected_templates=4)

    def test_fold_objects_physically_exclude_other_half_and_test_targets(self):
        folds = make_deployment_folds(self.metadata(), expected_templates=4)
        values = pd.DataFrame(np.arange(12).reshape(3, 4) / 12, index=["ref", "cal", "test"], columns=["m1", "m2", "m3", "m4"])
        actions = values.loc[["ref"]].astype(str)
        data = SimpleNamespace(domain="subset", reference_ids=["ref"], calibration_ids=["cal"], test_ids=["test"],
            targets={"matched_deployment": TargetBank("all", values)}, reference_deployment_actions={"matched_deployment": actions})
        construction, calibration, evaluation, construct_actions, eval_actions = fold_target_banks(data, "matched_deployment", folds, 1)
        self.assertEqual(list(construction.regrets.index), ["ref", "cal"])
        self.assertEqual(list(calibration.regrets.index), ["cal"])
        self.assertEqual(list(evaluation.regrets.index), ["test"])
        self.assertFalse(set(construction.regrets.columns) & set(evaluation.regrets.columns))
        self.assertEqual(set(construct_actions.columns), set(construction.regrets.columns))
        self.assertEqual(set(eval_actions.columns), set(evaluation.regrets.columns))
        changed = values.copy()
        changed.loc["test", evaluation.regrets.columns] = 1.0
        data.targets["matched_deployment"] = TargetBank("modified_test", changed)
        new_construction, new_calibration, new_evaluation, _, _ = fold_target_banks(data, "matched_deployment", folds, 1)
        self.assertEqual(construction.regrets.to_dict(), new_construction.regrets.to_dict())
        self.assertEqual(calibration.regrets.to_dict(), new_calibration.regrets.to_dict())
        self.assertNotEqual(evaluation.regrets.to_dict(), new_evaluation.regrets.to_dict())

    def test_absolute_errors_are_averaged_instead_of_predictions(self):
        rows = []
        # Opposite signed errors would cancel if predictions were pooled first.
        for fold, error in ((1, .2), (2, .4)):
            for draw in (0, 1):
                rows.append(dict(domain="subset", target="matched_deployment", fold=fold, budget=8,
                    method="random", readout="action_signature", agent_id="test", represented_family=True,
                    absolute_error=error, decision="accept", suite_id=f"fold{fold}_draw{draw}"))
        summary, per_agent = _fold_summary(pd.DataFrame(rows))
        self.assertAlmostEqual(per_agent.absolute_error.iloc[0], .3)
        averaged = summary[(summary.fold == "average_of_absolute_errors") & (summary.population == "all_original_test")]
        self.assertAlmostEqual(averaged.mae.iloc[0], .3)


if __name__ == "__main__":
    unittest.main()
