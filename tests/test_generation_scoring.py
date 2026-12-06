"""Check lexical-score boundaries and the complete-generation gate."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_generation as scoring


class GenerationScoringTests(unittest.TestCase):
    def test_duplicate_and_binary_answers_do_not_inflate_coverage(self):
        pairs = [{"answer": value} for value in ["liver", "LIVER", "yes", "no", "necrosis"]]
        result = scoring.lexical_scores("Liver tissue.", pairs)
        self.assertEqual(result["unique_open_answers"], 2)
        self.assertEqual(result["open_answer_phrase_coverage"], 0.5)

    def test_phrase_match_has_word_boundaries_and_normalizes_punctuation(self):
        pairs = [{"answer": "liver"}, {"answer": "red cells"}]
        result = scoring.lexical_scores("Delivery of red-cells.", pairs)
        self.assertEqual(result["matched_open_answers"], ["red cells"])

    def test_binary_only_image_is_unscorable_not_zero_quality(self):
        result = scoring.lexical_scores("A description.", [{"answer": "yes"}])
        self.assertIsNone(result["open_answer_phrase_coverage"])

    def test_missing_verification_blocks_scoring_before_loading_annotations(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(scoring, "OUT", Path(folder)):
            with self.assertRaisesRegex(ValueError, "blocked"):
                scoring.verified_outputs()


if __name__ == "__main__":
    unittest.main()
