"""Origin classification is metadata based, including noncontiguous banks."""
import unittest
import pandas as pd
from bank_controls import candidate_restrictions


class BankControlsTests(unittest.TestCase):
    def test_explicit_metadata_defines_origins_not_column_position(self):
        ids = [f"m{i}" for i in range(500)]
        metadata = pd.DataFrame({"menu_id": ids,
            "candidate_condition": ["standard" if i % 2 else "stress" for i in range(500)]})
        restrictions, conditions = candidate_restrictions(metadata.sample(frac=1, random_state=1), ids)
        self.assertEqual(restrictions["matched_origin"], ids[1::2])
        self.assertEqual(restrictions["shifted_origin"], ids[::2])
        self.assertEqual(restrictions["full"], ids)
        self.assertEqual(conditions["m0"], "stress")

    def test_unknown_or_incomplete_origin_metadata_fails(self):
        metadata = pd.DataFrame({"menu_id": ["m0"], "candidate_condition": ["unknown"]})
        with self.assertRaises(ValueError):
            candidate_restrictions(metadata, ["m0"])


if __name__ == "__main__":
    unittest.main()
