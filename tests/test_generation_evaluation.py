"""Check validation and rate-limit behavior without making network requests."""

import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_generation as evaluation


class GenerationEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "experiment"
        self.out.mkdir()

    def response_fixture(self):
        folder = self.root / "response"
        folder.mkdir()
        png = b"paired-image-bytes"
        image_hash = hashlib.sha256(png).hexdigest()
        request = {"contents": [{"parts": [{"text": "Describe"},
                    {"inlineData": {"data": base64.b64encode(png).decode()}}]}]}
        evaluation.save_json(folder / "request.json", request)
        evaluation.save_json(self.root / "prepared.json", request)
        evaluation.save_json(folder / "status.json", {"state": "complete"})
        raw = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Description."}]}}]}
        evaluation.save_json(folder / "raw_response.json", raw)
        result = {"request_sha256": evaluation.digest(folder / "request.json"), "query_image_id": "query-id",
                  "requested_model": "model", "generation_config": {}, "mode": "image_only", "reference_count": 0,
                  "script_sha256": "script-hash", "sent_image_sha256": image_hash, "description": "Description.",
                  "usage": {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110}}
        evaluation.save_json(folder / "result.json", result)
        (folder / "description.txt").write_text("Description.\n")
        job = {"output_dir": "response", "prepared_request": "prepared.json", "mode": "image_only",
               "image_id": "query-id", "sent_image_sha256": image_hash}
        plan = {"model": "model", "generation_config": {}, "input_sha256": {"scripts/describe_image.py": "script-hash"}}
        return folder, job, plan

    def test_spacing_survives_restart_using_saved_wall_clock(self):
        self.assertEqual(evaluation.wait_seconds([{"started_epoch": 100}], 104), 6)
        self.assertEqual(evaluation.wait_seconds([{"started_epoch": 100}], 165), 0)

    def test_token_reservation_delays_a_seventh_request(self):
        attempts = [{"started_epoch": i * 10} for i in range(6)]
        self.assertGreaterEqual(evaluation.wait_seconds(attempts, 55), 5.09)

    def test_high_observed_input_usage_increases_wait(self):
        self.assertGreater(evaluation.wait_seconds([{"started_epoch": 100, "prompt_tokens": 190000}], 115), 45)

    def test_complete_response_is_verified_against_prepared_request(self):
        folder, job, plan = self.response_fixture()
        with patch.object(evaluation, "ROOT", self.root):
            self.assertEqual(evaluation.validate_response(job, plan)["description"], "Description.")

    def test_wrong_image_result_cannot_pass(self):
        folder, job, plan = self.response_fixture()
        job["image_id"] = "different-image"
        with patch.object(evaluation, "ROOT", self.root), self.assertRaises(ValueError):
            evaluation.validate_response(job, plan)

    def test_truncated_response_cannot_pass(self):
        folder, job, plan = self.response_fixture()
        raw = json.loads((folder / "raw_response.json").read_text())
        raw["candidates"][0]["finishReason"] = "MAX_TOKENS"
        evaluation.save_json(folder / "raw_response.json", raw)
        with patch.object(evaluation, "ROOT", self.root), self.assertRaisesRegex(ValueError, "did not finish"):
            evaluation.validate_response(job, plan)

    @patch.object(evaluation.subprocess, "run")
    def test_exhausted_budget_never_dispatches_another_request(self, process):
        jobs = [{"output_dir": f"missing_{i}"} for i in range(100)]
        evaluation.save_json(self.out / "plan.json", {"cases": [{}] * 50, "jobs": jobs,
                             "max_generation_attempts": evaluation.MAX_ATTEMPTS, "input_sha256": {}})
        (self.out / "attempts.jsonl").write_text("{}\n" * evaluation.MAX_ATTEMPTS)
        with patch.object(evaluation, "ROOT", self.root), patch.object(evaluation, "OUT", self.out):
            with self.assertRaisesRegex(ValueError, "budget"):
                evaluation.run()
        process.assert_not_called()

    def test_explicit_503_is_archived_before_a_bounded_retry(self):
        folder, job, plan = self.response_fixture()
        job.update({"case": 1, "mode": "image_only"})
        evaluation.save_json(folder / "status.json", {"state": "failed"})
        evaluation.save_json(folder / "error.json", {"http_status": 503})
        attempts = [{"case": 1, "mode": "image_only", "attempt": 1, "started_epoch": 100}]
        with patch.object(evaluation, "ROOT", self.root), patch.object(evaluation, "OUT", self.out), patch.object(evaluation.time, "time", return_value=110):
            self.assertEqual(evaluation.preserve_transient_failure(job, attempts), 170)
        self.assertFalse(folder.exists())
        self.assertTrue((self.out / "failed_attempts/attempt_001/error.json").exists())

    def test_quota_failure_is_not_automatically_retried(self):
        folder, job, plan = self.response_fixture()
        job.update({"case": 1, "mode": "image_only"})
        evaluation.save_json(folder / "status.json", {"state": "failed"})
        evaluation.save_json(folder / "error.json", {"http_status": 429})
        attempts = [{"case": 1, "mode": "image_only", "attempt": 1, "started_epoch": 100}]
        with patch.object(evaluation, "ROOT", self.root), patch.object(evaluation, "OUT", self.out), self.assertRaises(RuntimeError):
            evaluation.preserve_transient_failure(job, attempts)
        self.assertTrue(folder.exists())


if __name__ == "__main__":
    unittest.main()
