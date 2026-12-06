"""Test collection isolation and failure handling without using Gemini."""

import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_test_responses as collection


class TestCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "collection"
        self.out.mkdir()

    def fixture(self):
        folder = self.root / "response"
        folder.mkdir()
        image = b"same-image-bytes"
        image_hash = hashlib.sha256(image).hexdigest()
        request = {"contents": [{"parts": [{"text": "Describe"},
                    {"inlineData": {"data": base64.b64encode(image).decode()}}]}]}
        collection.save_json(folder / "request.json", request)
        collection.save_json(self.root / "prepared.json", request)
        collection.save_json(folder / "status.json", {"state": "complete"})
        usage = {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110}
        raw = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Description."}]}}],
               "usageMetadata": usage}
        collection.save_json(folder / "raw_response.json", raw)
        result = {"request_sha256": collection.digest(folder / "request.json"), "query_image_id": "query",
                  "requested_model": "model", "response_model_version": "model", "generation_config": {},
                  "mode": "image_only", "reference_count": 0, "sent_image_sha256": image_hash,
                  "description": "Description.", "usage": usage}
        collection.save_json(folder / "result.json", result)
        (folder / "description.txt").write_text("Description.\n")
        job = {"case": 1, "project": "project_1", "output_dir": "response", "prepared_request": "prepared.json",
               "mode": "image_only", "image_id": "query", "sent_image_sha256": image_hash}
        plan = {"model": "model", "response_model_version": "model", "generation_config": {}}
        return folder, job, plan

    def test_separate_key_names_do_not_execute_shell_text(self):
        env = self.root / "keys.env"
        env.write_text('GEMINI_API_KEY="first"\nGEMINI_API_KEY_2="second$(literal)"\n')
        with patch.dict(collection.os.environ, {}, clear=True):
            self.assertEqual(collection.read_key("GEMINI_API_KEY", env), "first")
            self.assertEqual(collection.read_key("GEMINI_API_KEY_2", env), "second$(literal)")

    def test_sampling_excludes_train_and_validation_related_test_images(self):
        catalog = [{"sha256": str(i), "splits": ["test"]} for i in range(310)]
        members = [{"group_id": "one", "splits": "train", "image_sha256": "train"},
                   {"group_id": "one", "splits": "test", "image_sha256": "1"},
                   {"group_id": "two", "splits": "validation", "image_sha256": "validation"},
                   {"group_id": "two", "splits": "test", "image_sha256": "2"}]
        first, excluded, eligible = collection.sample_images(catalog, members, {"3"})
        second, _, _ = collection.sample_images(catalog, members, {"3"})
        self.assertEqual(first, second)
        self.assertEqual(len(first), 300)
        self.assertEqual(eligible, 307)
        self.assertFalse({r["sha256"] for r in first} & {"1", "2", "3"})

    def test_request_spacing_uses_each_projects_own_ledger(self):
        attempts = [{"started_epoch": 100, "reserved_input_tokens": 15000}]
        self.assertAlmostEqual(collection.wait_seconds(attempts, 15000, 103), 2.1)
        self.assertEqual(collection.wait_seconds([], 15000, 103), 0)

    def test_input_reservation_enforces_rolling_budget(self):
        attempts = [{"started_epoch": 100, "reserved_input_tokens": 190000}]
        self.assertGreater(collection.wait_seconds(attempts, 15000, 110), 50)

    def test_complete_response_is_checked_without_scoring(self):
        folder, job, plan = self.fixture()
        with patch.object(collection, "ROOT", self.root):
            self.assertEqual(collection.validate_response(job, plan)["description"], "Description.")

    def test_wrong_response_model_does_not_pass(self):
        folder, job, plan = self.fixture()
        plan["response_model_version"] = "different-model"
        with patch.object(collection, "ROOT", self.root), self.assertRaises(ValueError):
            collection.validate_response(job, plan)

    def test_truncated_response_does_not_pass(self):
        folder, job, plan = self.fixture()
        raw = json.loads((folder / "raw_response.json").read_text())
        raw["candidates"][0]["finishReason"] = "MAX_TOKENS"
        collection.save_json(folder / "raw_response.json", raw)
        with patch.object(collection, "ROOT", self.root), self.assertRaises(ValueError):
            collection.validate_response(job, plan)

    def test_quota_error_stops_without_project_switching(self):
        folder, job, plan = self.fixture()
        collection.save_json(folder / "status.json", {"state": "failed"})
        collection.save_json(folder / "error.json", {"http_status": 429})
        attempts = [{"case": 1, "mode": "image_only", "attempt": 1, "started_epoch": 100}]
        with patch.object(collection, "ROOT", self.root), patch.object(collection, "OUT", self.out):
            with self.assertRaisesRegex(RuntimeError, "No project switching"):
                collection.preserve_failure(job, attempts)
        self.assertTrue(folder.exists())

    def test_transient_failure_is_preserved_before_retry(self):
        folder, job, plan = self.fixture()
        collection.save_json(folder / "status.json", {"state": "failed"})
        collection.save_json(folder / "error.json", {"http_status": 503})
        attempts = [{"case": 1, "mode": "image_only", "attempt": 1, "started_epoch": 100}]
        with patch.object(collection, "ROOT", self.root), patch.object(collection, "OUT", self.out), patch.object(collection.time, "time", return_value=110):
            self.assertEqual(collection.preserve_failure(job, attempts), 140)
        self.assertTrue((self.out / "failed_attempts/project_1/attempt_001/error.json").exists())
        self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()
