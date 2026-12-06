"""Ensure a stopped reader study is compared only on matched image targets."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_completed_reader import cohort_summary
from evaluate_description_reader import score_answer


def row(case, mode, answer, gold='yes', qid='Q1', unknown=False):
    return {'case': case, 'mode': mode, 'qid': qid, 'question': 'Is this present?',
            'gold_answer': gold, 'type': 'yes_no', 'status': 'unknown' if unknown else 'answered',
            'binary_answer_form_invalid': False, **score_answer(answer, gold, unknown)}


class CompletedReaderScoringTests(unittest.TestCase):
    def test_unpaired_results_are_scored_but_do_not_change_matched_comparison(self):
        rows = [row(1, 'image_only', 'yes'), row(1, 'rag', 'yes'), row(2, 'rag', 'no')]
        result = cohort_summary(rows)
        self.assertEqual(result['response_count'], 3)
        self.assertEqual(result['paired_case_ids'], [1])
        self.assertEqual(result['unpaired_images'], 1)
        self.assertEqual(result['all_completed_descriptive_metrics']['rag']['yes_no']['exact_match'], 0.5)
        self.assertEqual(result['paired_comparison_metrics']['rag']['yes_no']['exact_match'], 1)

    def test_unknown_stays_in_matched_accuracy_denominator(self):
        rows = [row(1, 'image_only', 'unknown', unknown=True), row(1, 'rag', 'yes')]
        result = cohort_summary(rows)['paired_comparison_metrics']
        self.assertEqual(result['image_only']['yes_no']['questions'], 1)
        self.assertEqual(result['image_only']['yes_no']['exact_match'], 0)
        self.assertEqual(result['image_only']['unknown_rate'], 1)

    def test_missing_question_in_a_pair_is_not_silently_dropped(self):
        rows = [row(1, 'image_only', 'yes'), row(1, 'rag', 'yes', qid='Q2')]
        with self.assertRaisesRegex(ValueError, 'different question IDs'):
            cohort_summary(rows)

    def test_different_gold_targets_in_a_pair_are_rejected(self):
        rows = [row(1, 'image_only', 'yes'), row(1, 'rag', 'no', gold='no')]
        with self.assertRaisesRegex(ValueError, 'different targets'):
            cohort_summary(rows)

    def test_duplicate_score_rows_are_rejected(self):
        a = row(1, 'image_only', 'yes')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            cohort_summary([a, dict(a), row(1, 'rag', 'yes')])


if __name__ == '__main__':
    unittest.main()
