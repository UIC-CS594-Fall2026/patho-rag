"""Serve the local video walkthrough using the existing retrieval/generation CLIs."""

import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse
from uuid import uuid4

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / 'web_demo'
OUTPUT = ROOT / 'data/demo_web'
MAX_UPLOAD = 10 * 1024 * 1024
METHODS = {
    'plip_crop': 'PLIP · center crop', 'plip_pad': 'PLIP · whole-image padding',
    'biomedclip_crop': 'BiomedCLIP · center crop',
    'plip20_biomedclip_rerank': 'PLIP + BiomedCLIP reranking',
    'plip_global_local': 'PLIP · global + local',
    'biomedclip_global_local': 'BiomedCLIP · global + local',
}


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def example_path(case):
    if case not in [24, 35]:
        raise ValueError('Unknown demonstration example.')
    plan = read_json(ROOT / 'data/generation_evaluation_50/plan.json')
    return ROOT / next(c['image_path'] for c in plan['cases'] if c['case'] == case)


def metadata():
    with (ROOT / 'results/retrieval_review_3008.csv').open() as stream:
        experiments = [{**row, 'label': METHODS[row['method']]} for row in csv.DictReader(stream)]
    return {'author': 'Neeraj Vijayakumar Pattanashetti',
            'results': read_json(ROOT / 'results/test_reader_evaluation_410.json'),
            'experiments': experiments, 'generator': 'gemini-3.5-flash-lite',
            'encoder': 'BiomedCLIP', 'indexed_images': 2599, 'vectors': 10396,
            'dataset_images': 4288, 'qa_rows': 29803,
            'model_files_present': (ROOT / 'data/multiview_comparison/biomedclip_global_local/summary.json').exists(),
            'generation_requests_on_page_load': 0}


class Demo:
    def __init__(self):
        self.queries = {}
        self.state_lock = threading.Lock()
        self.retrieval_lock = threading.Lock()
        self.generation_lock = threading.Lock()
        self.next_generation = 0

    def upload(self, content):
        if not content or len(content) > MAX_UPLOAD:
            raise ValueError('Choose an image smaller than 10 MB.')
        with Image.open(BytesIO(content)) as image:
            if image.format not in ['JPEG', 'PNG'] or image.width * image.height > 40000000:
                raise ValueError('Choose a JPEG or PNG with fewer than 40 million pixels.')
            extension = '.jpg' if image.format == 'JPEG' else '.png'
            image.verify()
        query_id = uuid4().hex
        directory = OUTPUT / query_id
        directory.mkdir(parents=True)
        path = directory / f'query{extension}'
        path.write_bytes(content)
        with Image.open(path) as source:
            width, height = ImageOps.exif_transpose(source).size
        record = {'id': query_id, 'directory': directory, 'path': path,
                  'retrieval': None, 'generations': []}
        with self.state_lock:
            self.queries[query_id] = record
        save_json(directory / 'query.json', {'id': query_id, 'width': width, 'height': height,
                  'created_at_utc': datetime.now(timezone.utc).isoformat()})
        return {'id': query_id, 'image_url': f'/api/image/{query_id}', 'width': width, 'height': height}

    def query(self, query_id):
        with self.state_lock:
            if query_id not in self.queries:
                raise ValueError('Load an image first. Sessions reset when the local server restarts.')
            return self.queries[query_id]

    def retrieve(self, query_id):
        record = self.query(query_id)
        with self.retrieval_lock:
            if record['retrieval'] is None:
                output = record['directory'] / 'retrieval.json'
                command = [sys.executable, str(ROOT / 'scripts/retrieve_image.py'), str(record['path']), '--output', str(output)]
                completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)
                (record['directory'] / 'retrieval.log').write_text(completed.stdout + completed.stderr)
                if completed.returncode:
                    raise RuntimeError('Retrieval could not finish. Check the local dataset, model cache and Qdrant availability. Details are saved in the session retrieval.log.')
                record['retrieval'] = read_json(output)
            result = record['retrieval']
        return {'top_k': result['top_k'], 'exact_training_overlap': result['exact_training_overlap'],
                'model': result['model'], 'hits': [{**{key: hit[key] for key in
                    ['rank', 'image_id', 'score', 'global_score', 'local_score', 'qa_pairs']},
                    'image_url': f"/api/reference/{query_id}/{hit['rank']}"} for hit in result['hits']]}

    def generate(self, query_id, mode):
        if mode not in ['rag', 'image_only']:
            raise ValueError('Unknown generation condition.')
        record = self.query(query_id)
        if mode == 'rag' and record['retrieval'] is None:
            raise ValueError('Retrieve references before generating with retrieval.')
        if not self.generation_lock.acquire(blocking=False):
            raise RuntimeError('A generation is already running. Wait for it to finish.')
        try:
            remaining = self.next_generation - time.time()
            if remaining > 0:
                raise RuntimeError(f'Please wait {int(remaining) + 1} seconds before another generation request.')
            folder = record['directory'] / f'{mode}_{uuid4().hex[:10]}'
            command = [sys.executable, str(ROOT / 'scripts/describe_image.py'), str(record['path']), '--output-dir', str(folder)]
            command.extend(['--retrieval-json', str(record['directory'] / 'retrieval.json')] if mode == 'rag' else ['--without-retrieval'])
            self.next_generation = time.time() + 6
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90)
            if folder.exists():
                (folder / 'cli.log').write_text(completed.stdout + completed.stderr)
            if completed.returncode:
                error = read_json(folder / 'error.json') if (folder / 'error.json').exists() else {}
                status = error.get('http_status')
                if status in [500, 503]:
                    self.next_generation = time.time() + 60
                    raise RuntimeError(f'Gemini returned HTTP {status}: temporarily busy. Wait at least 60 seconds before retrying. No automatic retry was made.')
                if status == 429:
                    raise RuntimeError('Gemini reported a quota limit. No automatic retry or key switching was made. Check your project allowance before trying again.')
                raise RuntimeError('Generation did not finish. The saved request/error is available under data/demo_web. Check your local API key and network access. No automatic retry was made.')
            result = read_json(folder / 'result.json')
            response = {'mode': mode, 'description': result['description'],
                        'model': result['response_model_version'], 'seconds': result['seconds'],
                        'reference_count': result['reference_count'], 'usage': result['usage'],
                        'saved_run': str(folder.relative_to(ROOT)), 'cached_example': False}
            record['generations'].append(response)
            return response
        finally:
            self.generation_lock.release()


class Handler(BaseHTTPRequestHandler):
    demo = Demo()

    def reply(self, status, content, content_type='application/json'):
        body = json.dumps(content).encode() if content_type == 'application/json' else content
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def valid_host(self):
        return urlparse('http://' + self.headers.get('Host', '')).hostname in ['127.0.0.1', 'localhost']

    def image(self, path):
        if not path.exists():
            raise ValueError('This local image is unavailable.')
        self.reply(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or 'image/jpeg')

    def do_GET(self):
        try:
            if not self.valid_host():
                return self.reply(403, {'error': 'Use the local server address.'})
            path = urlparse(self.path).path
            static = {'/': 'index.html', '/app.css': 'app.css', '/app.js': 'app.js'}
            if path in static:
                file = STATIC / static[path]
                return self.reply(200, file.read_bytes(), mimetypes.guess_type(file.name)[0])
            if path == '/api/meta':
                return self.reply(200, metadata())
            parts = path.strip('/').split('/')
            if len(parts) == 4 and parts[:2] == ['api', 'example'] and parts[3] == 'image':
                return self.image(example_path(int(parts[2])))
            if len(parts) == 3 and parts[:2] == ['api', 'image']:
                return self.image(self.demo.query(parts[2])['path'])
            if len(parts) == 4 and parts[:2] == ['api', 'reference']:
                record = self.demo.query(parts[2]); rank = int(parts[3])
                if record['retrieval'] is None or not 1 <= rank <= 5:
                    raise ValueError('Reference unavailable.')
                file = (ROOT / record['retrieval']['hits'][rank - 1]['image_path']).resolve()
                if not file.is_relative_to(ROOT / 'data'):
                    raise ValueError('Invalid reference path.')
                return self.image(file)
            if len(parts) == 3 and parts[:2] == ['api', 'saved']:
                case = int(parts[2]); example_path(case)
                base = ROOT / f'data/generation_evaluation_50/image_{case:02d}'
                return self.reply(200, {'case': case, 'cached_example': True,
                    'label': 'Saved validation output from the earlier 50-image study. No new API request.',
                    'image_only': (base / 'image_only/description.txt').read_text(),
                    'rag': (base / 'rag/description.txt').read_text()})
            return self.reply(404, {'error': 'Not found.'})
        except (ValueError, FileNotFoundError, KeyError):
            self.reply(400, {'error': 'The requested local artifact is unavailable or the request is invalid.'})

    def do_POST(self):
        try:
            if not self.valid_host():
                return self.reply(403, {'error': 'Use the local server address.'})
            origin = self.headers.get('Origin')
            if origin and urlparse(origin).netloc != self.headers.get('Host'):
                return self.reply(403, {'error': 'Cross-origin requests are not accepted.'})
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= MAX_UPLOAD:
                return self.reply(400, {'error': 'Choose an image smaller than 10 MB.'})
            body = self.rfile.read(length)
            path = urlparse(self.path).path
            if path == '/api/query' and self.headers.get('Content-Type', '').startswith('image/'):
                return self.reply(200, self.demo.upload(body))
            values = json.loads(body)
            if not isinstance(values, dict):
                raise ValueError('Expected a JSON object.')
            if path == '/api/query' and set(values) == {'example'}:
                return self.reply(200, self.demo.upload(example_path(int(values['example'])).read_bytes()))
            if path == '/api/retrieve' and set(values) == {'query_id'}:
                return self.reply(200, self.demo.retrieve(values['query_id']))
            if path == '/api/generate' and set(values) == {'query_id', 'mode'}:
                return self.reply(200, self.demo.generate(values['query_id'], values['mode']))
            self.reply(400, {'error': 'Invalid request fields.'})
        except (ValueError, KeyError, OSError, Image.DecompressionBombError):
            self.reply(400, {'error': 'Check the image or request. Only JPEG/PNG inputs are supported.'})
        except subprocess.TimeoutExpired:
            self.reply(504, {'error': 'The operation timed out. Check saved files before making another request; no automatic retry was made.'})
        except RuntimeError as error:
            self.reply(502, {'error': str(error)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('Use a port between 1024 and 65535.')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'PathoRAG walkthrough: http://127.0.0.1:{args.port}', flush=True)
    print('Local files only. Gemini runs only when a generation button is clicked. Stop with Ctrl+C.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
