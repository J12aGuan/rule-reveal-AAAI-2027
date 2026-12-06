"""Contract and aggregation checks for the external population extension."""
import unittest

import pandas as pd

from external_evaluation import external_paired, external_summary, read_external_action_matrix


class ExternalEvaluationTests(unittest.TestCase):
    def test_transport_whitespace_preserves_observed_actions(self):
        data = b"algorithm_agent_id,m1,m2\r\r\na1,subset:EMPTY,subset:I01\r\r\na2,subset:I01,subset:EMPTY\r\r\n"
        result = read_external_action_matrix(data, domain="subset")
        self.assertEqual(result.shape, (2, 2))
        self.assertEqual(result.loc["a1", "m1"], "subset:EMPTY")
        self.assertEqual(result.loc["a2", "m1"], "subset:I01")

    def test_missing_response_duplicate_ids_and_noncanonical_actions_rejected(self):
        for data, message in ((b"algorithm_agent_id,m1\na1,\n", "missing external response"),
                              (b"algorithm_agent_id,m1\na1,subset:EMPTY\na1,subset:I01\n", "duplicate agent"),
                              (b"algorithm_agent_id,m1,m1\na1,subset:EMPTY,subset:I01\n", "duplicate columns")):
            with self.assertRaisesRegex(ValueError, message):
                read_external_action_matrix(data, domain="subset")
        with self.assertRaises(ValueError):
            read_external_action_matrix(b"algorithm_agent_id,m1\na1,schedule:J01\n", domain="subset")

    def test_random_errors_are_averaged_per_agent_and_competitors_prespecified(self):
        rows = []
        for method, errors in (("rulereveal", [[.2, .4]]), ("unweighted_disagreement", [[.3, .3]]),
                               ("score_profile_coreset", [[.1, .5]]), ("random", [[.1, .8], [.3, .2]])):
            for draw, agent_errors in enumerate(errors):
                for agent, error in zip(("a1", "a2"), agent_errors):
                    rows.append(dict(domain="subset", target="matched_deployment", budget=8,
                        method=method, readout="action_signature", agent_id=agent, draw=draw,
                        absolute_error=error, mean_deployment_behavioral_distance=.25, suite_id=f"{method}_{draw}"))
        data = pd.DataFrame(rows)
        summary = external_summary(data)
        random = summary[summary.method == "random"].iloc[0]
        self.assertAlmostEqual(random.mae, .35)
        self.assertEqual(random.agent_count, 2)
        self.assertEqual(random.suite_count, 2)
        self.assertEqual(set(summary.population), {"external_algorithms"})
        long, paired = external_paired(data)
        self.assertEqual(set(paired.competitor), {"unweighted_disagreement", "score_profile_coreset"})
        contrast = long[(long.method == "random") & (long.competitor == "unweighted_disagreement")]
        self.assertAlmostEqual(contrast.paired_error_difference.mean(), .05)
        self.assertEqual(set(long.population), {"external_algorithms"})


if __name__ == "__main__":
    unittest.main()
