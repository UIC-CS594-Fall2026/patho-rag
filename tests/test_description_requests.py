"""Check generation controls without sending requests or reading a real key."""

import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from describe_image import build_request, call_gemini, description_text, load_api_key, load_retrieval


class DescriptionRequestTests(unittest.TestCase):
    def test_baseline_has_no_reference_annotations_and_uses_same_instructions(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "query.png"
            Image.new("RGB", (13, 7), "white").save(image)
            baseline, base_metadata = build_request(image, None)
            retrieval = {"hits": [{"qa_pairs": [
                {"question": "Is necrosis present?", "answer": "no", "source": "local-only provenance"}
            ]}]}
            rag, rag_metadata = build_request(image, retrieval)
        self.assertEqual(baseline["systemInstruction"], rag["systemInstruction"])
        self.assertEqual(baseline["generationConfig"], rag["generationConfig"])
        self.assertEqual(base_metadata["sent_image_sha256"], rag_metadata["sent_image_sha256"])
        self.assertEqual(base_metadata["sent_image_size"], [13, 7])
        self.assertEqual(base_metadata["reference_count"], 0)
        self.assertNotIn("necrosis", json.dumps(baseline))
        context = rag["contents"][0]["parts"][-1]["text"]
        self.assertIn('"question": "Is necrosis present?", "answer": "no"', context)
        self.assertNotIn("local-only provenance", context)

    def test_cached_references_for_another_image_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            image = folder / "query.png"
            Image.new("RGB", (5, 5)).save(image)
            cached = folder / "retrieval.json"
            cached.write_text(json.dumps({"query_image_id": "different-image", "hits": []}))
            with self.assertRaisesRegex(ValueError, "different query image"):
                load_retrieval(image, cached, 5)

    def test_environment_key_takes_precedence_without_shell_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            env = Path(folder) / ".env"
            env.write_text('export GEMINI_API_KEY="file-test-value" # comment\n')
            with patch.dict(os.environ, {"GEMINI_API_KEY": "environment-test-value"}, clear=True):
                self.assertEqual(load_api_key(env), "environment-test-value")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(load_api_key(env), "file-test-value")

    def test_quota_error_is_redacted_and_never_retried(self):
        key = "fake-test-key"
        error = urllib.error.HTTPError("https://example.invalid", 429, "quota", {},
                                       io.BytesIO(json.dumps({"message": key}).encode()))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with patch("describe_image.urllib.request.urlopen", side_effect=error) as send:
                with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                    call_gemini({}, key, "gemini-3.5-flash-lite", folder)
            self.assertEqual(send.call_count, 1)
            self.assertNotIn(key, (folder / "error.json").read_text())
            self.assertIn("[REDACTED]", (folder / "error.json").read_text())

    def test_truncated_or_thought_only_responses_are_not_completed_descriptions(self):
        response = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "partial"}]}}]}
        with self.assertRaises(ValueError):
            description_text(response)
        response["candidates"][0]["finishReason"] = "STOP"
        response["candidates"][0]["content"]["parts"] = [{"text": "internal summary", "thought": True}]
        with self.assertRaises(ValueError):
            description_text(response)
        response["candidates"][0]["content"]["parts"].append({"text": "Visible tissue description."})
        self.assertEqual(description_text(response), "Visible tissue description.")


if __name__ == "__main__":
    unittest.main()
