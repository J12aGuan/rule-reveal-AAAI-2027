"""Behavioral checks for the cutoff audit; synthetic data is never scientific output."""
import csv
from pathlib import Path
import tempfile
import unittest

from cutoff_audit import audit_predictions, select_paper_cutoff


SOURCE = Path(__file__).resolve().parents[1] / "supplementary"
TEST_TMP = Path(__file__).resolve().parents[1] / "tmp" / "cutoff_tests"
TEST_TMP.mkdir(parents=True, exist_ok=True)
if not (SOURCE / "benchmark_pipeline").is_dir():
    SOURCE = Path(__file__).resolve().parents[3]  # the package root


def records(cal_count=10, cal_error=.01, test_error=.02):
    return [
        *[{"domain": "synthetic", "agent_id": f"c{i}", "split": "calibration",
           "novelty_score": i / max(cal_count, 1), "predicted_regret": 0.,
           "actual_regret": cal_error} for i in range(cal_count)],
        {"domain": "synthetic", "agent_id": "test_zero", "split": "test",
         "novelty_score": 0., "predicted_regret": 0., "actual_regret": test_error,
         "represented_family": True},
        {"domain": "synthetic", "agent_id": "external", "split": "test",
         "novelty_score": 1., "predicted_regret": 0., "actual_regret": test_error,
         "population": "external_algorithm"},
    ]


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class CutoffAuditTests(unittest.TestCase):
    def run_audit(self, rows, directory):
        audit_predictions(rows, directory, source_root=SOURCE)

    def test_defaults_equal_paper_and_test_outcomes_cannot_select_cutoff(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as left, tempfile.TemporaryDirectory(dir=TEST_TMP) as right:
            self.run_audit(records(test_error=.001), left)
            self.run_audit(records(test_error=.9), right)
            first = read(Path(left) / "cutoff_rule_audit.csv")
            second = read(Path(right) / "cutoff_rule_audit.csv")
            self.assertEqual(first, second)
            self.assertTrue(all(r["thresholds_equal"] == "True" for r in first))
            ten = [r for r in first if r["minimum_accepted_count"] == "10"]
            self.assertTrue(all(r["paper_threshold"] == "0.9" for r in ten))

    def test_null_abstain_all_differs_from_zero_numeric_cutoff(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as directory:
            self.run_audit(records(cal_count=9), directory)
            audit = read(Path(directory) / "cutoff_rule_audit.csv")
            self.assertTrue(all(r["paper_threshold"] == "" for r in audit))
            curves = read(Path(directory) / "risk_coverage.csv")
            core = [r for r in curves if r["population"] == "all_original_test"]
            null = next(r for r in core if r["state"] == "abstain_all")
            zero = next(r for r in core if r["threshold"] == "0.0")
            self.assertEqual(null["accepted_count"], "0")
            self.assertEqual(null["accepted_mae"], "")
            self.assertEqual(zero["accepted_count"], "1")
            external = [r for r in curves if r["population"] == "external_algorithm"]
            self.assertTrue(external)
            self.assertTrue(all(r["total_count"] == "1" for r in external))
            self.assertTrue(all(r["total_count"] == "1" for r in core))

    def test_duplicate_or_missing_observations_fail_closed(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as directory:
            rows = records()
            with self.assertRaises(ValueError):
                self.run_audit([*rows, rows[0]], directory)
            rows[0].pop("actual_regret")
            with self.assertRaises(KeyError):
                self.run_audit(rows, directory)

    def test_paper_calibration_helper_rejects_test_rows(self):
        with self.assertRaises(ValueError):
            select_paper_cutoff(records())
        result = select_paper_cutoff([r for r in records() if r["split"] == "calibration"])
        self.assertEqual(result["threshold"], .9)
        self.assertEqual(result["accepted_count"], 10)


if __name__ == "__main__":
    unittest.main()
