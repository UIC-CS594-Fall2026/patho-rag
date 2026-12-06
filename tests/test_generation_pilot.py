"""Check request-budget and resume behavior without calling Gemini."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_generation as pilot


class PilotBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "pilot"
        self.out.mkdir()
        self.jobs = [{"case": i, "mode": "image_only", "query_image_id": str(i),
                      "image_path": "query.jpg", "output_dir": f"run_{i}"}
                     for i in range(9)]
        self.plan = {"jobs": self.jobs, "max_new_requests": 9,
                     "model": "test-model", "generation_config": {}, "input_sha256": {}}
        (self.out / "plan.json").write_text(json.dumps(self.plan))

    def run_pilot(self):
        with patch.object(pilot, "ROOT", self.root), patch.object(pilot, "OUT", self.out):
            pilot.run()

    @patch.object(pilot.subprocess, "run")
    def test_budget_exhausted_does_not_call_api(self, process):
        (self.out / "attempts.jsonl").write_text("{}\n" * 9)
        with self.assertRaisesRegex(ValueError, "budget"):
            self.run_pilot()
        process.assert_not_called()

    @patch.object(pilot.subprocess, "run")
    def test_completed_jobs_are_skipped(self, process):
        for job in self.jobs:
            folder = self.root / job["output_dir"]
            folder.mkdir()
            (folder / "status.json").write_text(json.dumps({"state": "complete"}))
            (folder / "result.json").write_text(json.dumps({
                "query_image_id": job["query_image_id"], "requested_model": "test-model",
                "generation_config": {}, "mode": "image_only"}))
        self.run_pilot()
        process.assert_not_called()
        self.assertFalse((self.out / "attempts.jsonl").exists())

    @patch.object(pilot.subprocess, "run")
    def test_incomplete_output_is_not_retried(self, process):
        (self.root / self.jobs[0]["output_dir"]).mkdir()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.run_pilot()
        process.assert_not_called()

    @patch.object(pilot.subprocess, "run")
    def test_failure_counts_one_attempt_and_stops(self, process):
        process.return_value.returncode = 1
        with self.assertRaisesRegex(RuntimeError, "No automatic retry"):
            self.run_pilot()
        self.assertEqual(process.call_count, 1)
        self.assertEqual(len(pilot.read_lines(self.out / "attempts.jsonl")), 1)
        status = json.loads((self.out / "status.json").read_text())
        self.assertEqual(status["state"], "stopped_on_error")


if __name__ == "__main__":
    unittest.main()
