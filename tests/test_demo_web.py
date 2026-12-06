"""Check the demo adapter without calling Gemini or changing the frozen pipeline."""

from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import demo_web as web


class DemoWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.root_patch = patch.object(web, 'ROOT', self.root)
        self.output_patch = patch.object(web, 'OUTPUT', self.root / 'data/demo_web')
        self.root_patch.start(); self.output_patch.start()
        self.addCleanup(self.root_patch.stop); self.addCleanup(self.output_patch.stop)
        self.demo = web.Demo()
        content = BytesIO(); Image.new('RGB', (20, 12), 'blue').save(content, format='PNG')
        self.image = content.getvalue()
        self.query = self.demo.upload(self.image)
        self.record = self.demo.query(self.query['id'])

    def successful_generation(self, command, **kwargs):
        folder = Path(command[command.index('--output-dir') + 1]); folder.mkdir()
        result = {'description': 'Example output.', 'response_model_version': 'gemini-3.5-flash-lite',
                  'seconds': 1.0, 'reference_count': 0 if '--without-retrieval' in command else 5,
                  'usage': {'totalTokenCount': 50}}
        (folder / 'result.json').write_text(json.dumps(result))
        return SimpleNamespace(returncode=0, stdout='Example output.', stderr='')

    def test_upload_keeps_original_bytes_and_does_not_run_models(self):
        self.assertEqual(self.record['path'].read_bytes(), self.image)
        self.assertEqual((self.query['width'], self.query['height']), (20, 12))
        self.assertNotIn('api_key', self.query)
        self.assertIsNone(self.record['retrieval'])

    def test_invalid_image_is_rejected(self):
        with self.assertRaises(OSError):
            self.demo.upload(b'not an image')

    def test_unknown_session_cannot_access_arbitrary_paths(self):
        with self.assertRaises(ValueError):
            self.demo.query('../../.env')

    def test_rag_requires_retrieved_context_before_any_api_attempt(self):
        with patch.object(web.subprocess, 'run') as run:
            with self.assertRaisesRegex(ValueError, 'Retrieve references'):
                self.demo.generate(self.query['id'], 'rag')
        run.assert_not_called()

    def test_baseline_uses_existing_generator_without_reference_context(self):
        with patch.object(web.subprocess, 'run', side_effect=self.successful_generation) as run:
            result = self.demo.generate(self.query['id'], 'image_only')
        command = run.call_args.args[0]
        self.assertIn(str(self.root / 'scripts/describe_image.py'), command)
        self.assertIn('--without-retrieval', command)
        self.assertNotIn('--retrieval-json', command)
        self.assertEqual(result['reference_count'], 0)
        self.assertEqual(run.call_count, 1)

    def test_rag_uses_existing_retrieval_file_not_new_generated_facts(self):
        self.record['retrieval'] = {'hits': []}
        with patch.object(web.subprocess, 'run', side_effect=self.successful_generation) as run:
            result = self.demo.generate(self.query['id'], 'rag')
        command = run.call_args.args[0]
        self.assertIn('--retrieval-json', command)
        self.assertEqual(command[command.index('--retrieval-json') + 1], str(self.record['directory'] / 'retrieval.json'))
        self.assertNotIn('--without-retrieval', command)
        self.assertEqual(result['reference_count'], 5)

    def test_rate_spacing_blocks_an_extra_request(self):
        self.demo.next_generation = time.time() + 30
        with patch.object(web.subprocess, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'Please wait'):
                self.demo.generate(self.query['id'], 'image_only')
        run.assert_not_called()

    def test_busy_generation_blocks_parallel_api_calls(self):
        self.demo.generation_lock.acquire()
        try:
            with patch.object(web.subprocess, 'run') as run:
                with self.assertRaisesRegex(RuntimeError, 'already running'):
                    self.demo.generate(self.query['id'], 'image_only')
            run.assert_not_called()
        finally:
            self.demo.generation_lock.release()

    def test_503_is_saved_and_does_not_automatically_retry(self):
        def busy(command, **kwargs):
            folder = Path(command[command.index('--output-dir') + 1]); folder.mkdir()
            (folder / 'error.json').write_text(json.dumps({'http_status': 503}))
            return SimpleNamespace(returncode=1, stdout='', stderr='Busy')
        with patch.object(web.subprocess, 'run', side_effect=busy) as run:
            with self.assertRaisesRegex(RuntimeError, 'No automatic retry'):
                self.demo.generate(self.query['id'], 'image_only')
        self.assertEqual(run.call_count, 1)
        self.assertGreater(self.demo.next_generation - time.time(), 59)

    def handler(self, path, values=None, origin=None):
        handler = object.__new__(web.Handler)
        handler.path = path
        body = json.dumps(values).encode() if values is not None else b''
        handler.headers = {'Host': '127.0.0.1:8765', 'Content-Length': str(len(body)),
                           'Content-Type': 'application/json'}
        if origin:
            handler.headers['Origin'] = origin
        handler.rfile = BytesIO(body)
        handler.reply = Mock()
        handler.demo = Mock()
        return handler

    def test_environment_file_is_not_served(self):
        handler = self.handler('/.env')
        handler.do_GET()
        self.assertEqual(handler.reply.call_args.args[0], 404)
        handler.demo.generate.assert_not_called()

    def test_cross_origin_generation_is_rejected_before_running_a_model(self):
        handler = self.handler('/api/generate', {'query_id': 'id', 'mode': 'rag'}, 'https://other.example')
        handler.do_POST()
        self.assertEqual(handler.reply.call_args.args[0], 403)
        handler.demo.generate.assert_not_called()

    def test_generation_payload_cannot_inject_gold_answers(self):
        handler = self.handler('/api/generate', {'query_id': 'id', 'mode': 'rag', 'gold_answer': 'hidden target'})
        handler.do_POST()
        self.assertEqual(handler.reply.call_args.args[0], 400)
        handler.demo.generate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
