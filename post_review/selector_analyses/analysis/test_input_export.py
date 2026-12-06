"""Tests for the canonical observed-action scalar exporter."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from input_export import _cached_candidate_scores, score_candidate_responses
from rulereveal.deployed_algorithm_analysis import load_bank_frames, score_actions_on_bank


class CandidateExportTests(unittest.TestCase):
    def setUp(self):
        temp_root = Path(__file__).resolve().parents[1] / "tmp"
        temp_root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temp_root)
        self.root = Path(self.temp.name)
        self.bank = self.root / "bank"
        self.bank.mkdir()
        pd.DataFrame([
            dict(menu_id="m1", capacity=3, max_selected=2, risk_coefficient=1, category_overlap_penalty=0),
            dict(menu_id="m2", capacity=2, max_selected=1, risk_coefficient=2, category_overlap_penalty=0),
        ]).to_csv(self.bank / "menus.csv", index=False)
        pd.DataFrame([
            dict(menu_id=menu, item_index=index, item_id=item, reward=reward, cost=cost, risk=risk, category=category)
            for menu in ("m1", "m2")
            for index, item, reward, cost, risk, category in ((0, "I01", 5, 1, 0.1, "A"), (1, "I02", 3, 2, 0.2, "B"))
        ]).to_csv(self.bank / "items.csv", index=False)
        pd.DataFrame(columns=["menu_id", "item_id_1", "item_id_2", "bonus"]).to_csv(self.bank / "complementarities.csv", index=False)
        self.actions = pd.DataFrame(
            [["subset:I01", "subset:I01"], ["subset:I01", "subset:EMPTY"], ["subset:EMPTY", "subset:EMPTY"]],
            index=["r1", "h1", "h2"], columns=["m1", "m2"],
        )
        self.actions.index.name = "agent_id"

    def tearDown(self):
        self.temp.cleanup()

    def test_unique_response_reuse_matches_every_direct_canonical_score(self):
        got, details = score_candidate_responses("subset", self.bank, self.actions)
        menus, choices, comps = load_bank_frames(self.bank, "subset")
        for agent in self.actions.index:
            expected = score_actions_on_bank("subset", menus, choices, comps, self.actions.loc[agent].to_dict())
            for menu, score in expected.items():
                self.assertEqual(got.loc[agent, menu], score.normalized_regret)
        self.assertEqual(details["unique_menu_action_pairs"], 4)
        self.assertEqual(details["observed_response_cells"], 6)

    def test_cache_reuse_checks_bytes_and_input_identity(self):
        cache = self.root / "cache"
        first, created = _cached_candidate_scores("subset", self.bank, self.actions, cache, None)
        second, reused = _cached_candidate_scores("subset", self.bank, self.actions, cache, None)
        self.assertEqual(created["cache_status"], "created")
        self.assertEqual(reused["cache_status"], "reused")
        self.assertEqual(first.to_numpy().tolist(), second.to_numpy().tolist())
        changed = self.actions.copy()
        changed.loc["h1", "m1"] = "subset:EMPTY"
        _, new = _cached_candidate_scores("subset", self.bank, changed, cache, None)
        self.assertNotEqual(new["input_key"], created["input_key"])
        csv_path = Path(created["cache_path"])
        csv_path.write_text(csv_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "corrupted"):
            _cached_candidate_scores("subset", self.bank, self.actions, cache, None)

    def test_missing_response_and_menu_mismatch_are_rejected(self):
        missing = self.actions.copy()
        missing.loc["h1", "m1"] = ""
        with self.assertRaisesRegex(ValueError, "missing candidate response"):
            score_candidate_responses("subset", self.bank, missing)
        with self.assertRaisesRegex(ValueError, "exactly match"):
            score_candidate_responses("subset", self.bank, self.actions[["m1"]])


if __name__ == "__main__":
    unittest.main()
