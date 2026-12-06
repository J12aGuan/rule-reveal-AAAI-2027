"""Check inferential units: agents for pairing, draws for random variation."""
import unittest
import pandas as pd
from run_work_packet import summarize, paired_differences


class ResultAggregationTests(unittest.TestCase):
    def test_random_is_averaged_within_agent_before_paired_median(self):
        rows = []
        # Reference errors .2/.4; random average errors .3/.2 give paired
        # differences .1/-.2, whose mean and median are both -.05.
        for method, draw, errors in [
            ("unweighted_disagreement", 0, [.2, .4]),
            ("score_profile_coreset", 0, [.1, .3]),
            ("random", 0, [.1, .3]),
            ("random", 1, [.5, .1]),
        ]:
            for agent, error in zip(["a", "b"], errors):
                rows.append(dict(domain="toy", target="matched", budget=8,
                    readout="action_signature", method=method, draw=draw,
                    suite_id=f"{method}{draw}", agent_id=agent,
                    represented_family=agent == "a", absolute_error=error))
        data = pd.DataFrame(rows)
        summary = summarize(data)
        random = summary[(summary.method == "random") & (summary.population == "all_original_test")].iloc[0]
        self.assertEqual(random.agent_count, 2)
        self.assertEqual(random.suite_count, 2)
        self.assertAlmostEqual(random.mae, .25)
        long, paired = paired_differences(data)
        self.assertEqual(len(long[long.method == "random"]), 4)
        cell = paired[(paired.method == "random") & (paired.competitor == "unweighted_disagreement") & (paired.population == "all_original_test")].iloc[0]
        self.assertEqual(cell.agent_count, 2)
        self.assertAlmostEqual(cell.mean_paired_error_difference, -.05)
        self.assertAlmostEqual(cell.median_paired_error_difference, -.05)


if __name__ == "__main__":
    unittest.main()
