"""Offline checks for the authorized test-reader allocation and scoring."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_test_reader import assign_cases, BUDGETS, DEFAULT_MODEL, parse_answers, request_for, score_answer, score_rows
import evaluate_test_reader as reader


class TestReaderTests(unittest.TestCase):
    def test_allocation_keeps_pairs_on_one_project_and_matches_request_caps(self):
        cases = [{'case': number} for number in range(1, 301)]
        assigned = assign_cases(cases)
        self.assertEqual(assigned, assign_cases(list(reversed(cases))))
        self.assertEqual(sum(p == 'project_1' for p in assigned.values()), 226)
        self.assertEqual(sum(p == 'project_2' for p in assigned.values()), 74)
        self.assertEqual(226 * 2 + 4, BUDGETS['project_1'])
        self.assertEqual(74 * 2 + 2, BUDGETS['project_2'])

    def test_payload_excludes_gold_and_other_condition(self):
        request = request_for('Lung.', [{'qid': 'Q1', 'question': 'Which organ?', 'answer': 'secret gold'}])
        payload = json.loads(request['contents'][0]['parts'][0]['text'])
        self.assertEqual(set(payload), {'description', 'questions'})
        self.assertNotIn('secret gold', json.dumps(request))

    def raw(self, answers):
        return {'modelVersion': DEFAULT_MODEL, 'candidates': [{'finishReason': 'STOP',
            'content': {'parts': [{'text': json.dumps({'answers': answers})}]}}]}

    def test_missing_question_is_a_completion_failure(self):
        request = request_for('', [{'qid': 'Q1', 'question': 'Which organ?'}])
        with self.assertRaises(ValueError):
            parse_answers(self.raw([]), request)

    def test_literal_warning_preserves_original_answer(self):
        request = request_for('Lung.', [{'qid': 'Q1', 'question': 'Which organ?'}])
        answer = {'qid': 'Q1', 'status': 'answered', 'answer': 'liver', 'quote': 'Liver.'}
        result, issues = parse_answers(self.raw([answer]), request)
        self.assertEqual(result['answers'], [answer])
        self.assertTrue(issues)

    def test_binary_tissue_answer_is_not_changed_to_yes(self):
        self.assertEqual(score_answer('liver', 'yes')['exact_match'], 0)
        self.assertEqual(score_answer('unknown', 'no', True)['exact_match'], 0)

    def test_metrics_include_unknown_in_denominator(self):
        rows = []
        for mode in ['image_only', 'rag']:
            rows.extend([{'mode': mode, 'type': 'yes_no', 'status': 'answered', **score_answer('yes', 'yes')},
                         {'mode': mode, 'type': 'yes_no', 'status': 'unknown', **score_answer('unknown', 'no', True)},
                         {'mode': mode, 'type': 'open', 'status': 'answered', **score_answer('lung tissue', 'lung')}])
        result = score_rows(rows)['rag']
        self.assertEqual(result['yes_no']['exact_match'], 0.5)
        self.assertEqual(result['open']['exact_match'], 0)
        self.assertAlmostEqual(result['open']['token_f1'], 2/3)
        self.assertAlmostEqual(result['unknown_rate'], 1/3)

    def test_failed_calibration_is_preserved_without_an_extra_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'prepared').mkdir()
            request = request_for('', [{'qid': 'Q1', 'question': 'Which organ?'}])
            for name in ['calibration', 'main']:
                (out / 'prepared' / f'{name}.json').write_text(json.dumps(request))
            failed = out / 'calls/calibration'
            failed.mkdir(parents=True)
            (failed / 'request.json').write_text(json.dumps(request))
            (failed / 'error.json').write_text(json.dumps({'connection_error': 'connection refused'}))
            (out / 'project_1_attempts.jsonl').write_text(json.dumps({'started_epoch': 0, 'name': 'calibration'}) + '\n')
            plan = {'budgets': {'project_1': 2}, 'jobs': [
                {'name': 'calibration', 'kind': 'calibration', 'project': 'project_1'},
                {'name': 'main', 'kind': 'main', 'project': 'project_1'}]}
            raw = self.raw([{'qid': 'Q1', 'status': 'unknown', 'answer': 'unknown', 'quote': ''}])
            with patch.object(reader, 'OUT', out), patch.object(reader, 'read_key', return_value='test-key'), patch.object(reader, 'call_gemini', return_value=raw) as call:
                self.assertTrue(reader.run_project('project_1', plan))
            self.assertEqual(call.call_count, 1)
            self.assertEqual(len((out / 'project_1_attempts.jsonl').read_text().splitlines()), 2)
            self.assertTrue((failed / 'error.json').exists())

    def request_fixture(self, directory, error=None, completed=False, raw_only=False):
        out = Path(directory)
        folder = out / 'calls/main'
        folder.mkdir(parents=True)
        request = request_for('', [{'qid': 'Q1', 'question': 'Which organ?'}])
        (folder / 'request.json').write_text(json.dumps(request))
        result = {'answers': [{'qid': 'Q1', 'status': 'unknown', 'answer': 'unknown', 'quote': ''}]}
        raw = self.raw(result['answers'])
        if completed or raw_only:
            (folder / 'raw_response.json').write_text(json.dumps(raw))
        if completed:
            (folder / 'result.json').write_text(json.dumps(result))
        if error is not None:
            (folder / 'error.json').write_text(json.dumps(error))
        attempts = [{'name': 'main', 'started_epoch': 0}]
        (out / 'project_1_attempts.jsonl').write_text(json.dumps(attempts[0]) + '\n')
        job = {'name': 'main', 'kind': 'main', 'project': 'project_1'}
        return out, folder, request, raw, result, attempts, job

    def test_completed_response_is_reused_even_at_request_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            out, folder, request, raw, result, attempts, job = self.request_fixture(directory, completed=True)
            with patch.object(reader, 'OUT', out), patch.object(reader, 'call_gemini') as call:
                actual, _ = reader.read_job('project_1', job, request, attempts, {'budgets': {'project_1': 1}}, 'test-key', 0)
            self.assertEqual(actual, result)
            call.assert_not_called()
            self.assertEqual(len(attempts), 1)

    def test_saved_raw_response_is_recovered_without_a_new_call(self):
        with tempfile.TemporaryDirectory() as directory:
            out, folder, request, raw, result, attempts, job = self.request_fixture(directory, raw_only=True)
            with patch.object(reader, 'OUT', out), patch.object(reader, 'call_gemini') as call:
                reader.read_job('project_1', job, request, attempts, {'budgets': {'project_1': 1}}, 'test-key', 0)
            call.assert_not_called()
            self.assertEqual(json.loads((folder / 'result.json').read_text()), result)

    def test_saved_503_is_archived_before_identical_request_is_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            out, folder, request, raw, result, attempts, job = self.request_fixture(directory, error={'http_status': 503})
            with patch.object(reader, 'OUT', out), patch.object(reader, 'wait_until') as wait, patch.object(reader, 'call_gemini', return_value=raw) as call:
                actual, _ = reader.read_job('project_1', job, request, attempts, {'budgets': {'project_1': 2}}, 'test-key', 0)
            self.assertEqual(actual, result)
            call.assert_called_once_with(request, 'test-key', DEFAULT_MODEL, folder)
            wait.assert_called_once()
            archived = list((out / 'failed_attempts/project_1').glob('*/error.json'))
            self.assertEqual(len(archived), 1)
            self.assertEqual(json.loads((archived[0].parent / 'recovery.json').read_text())['cooldown_seconds'], 60)
            self.assertEqual(len(attempts), 2)

    def test_quota_or_connection_error_is_not_retried(self):
        for error in [{'http_status': 429}, {'connection_error': 'timeout'}]:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory:
                out, folder, request, raw, result, attempts, job = self.request_fixture(directory, error=error)
                with patch.object(reader, 'OUT', out), patch.object(reader, 'call_gemini') as call:
                    with self.assertRaisesRegex(RuntimeError, 'no ambiguous retry'):
                        reader.read_job('project_1', job, request, attempts, {'budgets': {'project_1': 3}}, 'test-key', 0)
                call.assert_not_called()
                self.assertTrue((folder / 'error.json').exists())

    def test_retry_does_not_exceed_user_request_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            out, folder, request, raw, result, attempts, job = self.request_fixture(directory, error={'http_status': 503})
            with patch.object(reader, 'OUT', out), patch.object(reader, 'call_gemini') as call:
                with self.assertRaisesRegex(RuntimeError, 'allocation reached'):
                    reader.read_job('project_1', job, request, attempts, {'budgets': {'project_1': 1}}, 'test-key', 0)
            call.assert_not_called()
            self.assertTrue((folder / 'error.json').exists())

    def test_repeated_server_errors_have_a_retry_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            out, folder, request, raw, result, attempts, job = self.request_fixture(directory, error={'http_status': 503})
            attempts *= reader.MAX_JOB_ATTEMPTS
            with patch.object(reader, 'OUT', out), patch.object(reader, 'call_gemini') as call:
                with self.assertRaisesRegex(RuntimeError, 'retry limit reached'):
                    reader.read_job('project_1', job, request, attempts, {'budgets': {'project_1': 100}}, 'test-key', 0)
            call.assert_not_called()


if __name__ == '__main__':
    unittest.main()
