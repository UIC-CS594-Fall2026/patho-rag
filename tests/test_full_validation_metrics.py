"""Check metric semantics, including incomplete relevance judgments."""

import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_full_validation import ndcg_bounds, normalized_gain, per_query_metrics, verify_judgments


class RetrievalMetricsTests(unittest.TestCase):
    def test_precision_keeps_five_slots_and_reports_unknown_bounds(self):
        labels = ["2", "U", "1", "0", "2"]
        metrics = per_query_metrics(labels, ["no", "uncertain", "no", "yes", "no"], labels)
        self.assertEqual(metrics["strong"]["precision_at_5"], [0.4, 0.6])
        self.assertEqual(metrics["partial_or_strong"]["precision_at_5"], [0.6, 0.8])
        self.assertEqual(metrics["strong"]["precision_at_1"], [1.0, 1.0])
        self.assertEqual(metrics["strong"]["success_at_5"], [1.0, 1.0])
        self.assertEqual(metrics["potentially_misleading_at_5"], [0.2, 0.4])

    def test_uncertain_success_is_not_a_confirmed_failure(self):
        labels = ["U", "0", "1", "0", "0"]
        result = per_query_metrics(labels, ["uncertain"] * 5, labels)
        self.assertEqual(result["strong"]["success_at_5"], [0.0, 1.0])
        self.assertEqual(result["strong"]["precision_at_1"], [0.0, 1.0])

    def test_unknown_zero_ndcg_is_not_automatically_a_lower_bound(self):
        result = ndcg_bounds(["2", "0", "0", "0", "0"], ["2", "0", "0", "0", "0", "U", "U"])
        self.assertEqual(result["unknown_zero_scenario"], 1.0)
        self.assertLess(result["lower"], 0.5)
        self.assertEqual(result["upper"], 1.0)

    def test_optimized_ndcg_bounds_equal_exhaustive_pool_completions(self):
        labels = ["1", "U", "0", "U", "0"]
        pool = labels + ["2", "U", "1"]
        unknowns = [i for i, label in enumerate(pool) if label == "U"]
        scores = []
        for assignment in itertools.product([0, 1, 2], repeat=len(unknowns)):
            gains = [0 if label == "U" else int(label) for label in pool]
            for i, gain in zip(unknowns, assignment):
                gains[i] = gain
            scores.append(normalized_gain(gains[:5], gains))
        actual = ndcg_bounds(labels, pool)
        self.assertAlmostEqual(actual["lower"], min(scores))
        self.assertAlmostEqual(actual["upper"], max(scores))

    def test_known_zero_ideal_has_explicit_zero_convention(self):
        result = ndcg_bounds(["0"] * 5, ["0"] * 7)
        self.assertEqual(result["unknown_zero_scenario"], 0.0)
        self.assertEqual(result["lower"], 0.0)
        self.assertEqual(result["upper"], 0.0)
        self.assertTrue(result["known_pool_ideal_is_zero"])

    def test_all_unknown_pool_has_full_uncertainty(self):
        result = ndcg_bounds(["U"] * 5, ["U"] * 7)
        self.assertEqual(result["lower"], 0.0)
        self.assertEqual(result["upper"], 1.0)

    def test_missing_judgments_cannot_pass_as_full_evaluation(self):
        with self.assertRaisesRegex(AssertionError, "requires all 1 judgments"):
            verify_judgments([], [{"pair_id": "required-pair"}], {})


if __name__ == "__main__":
    unittest.main()
