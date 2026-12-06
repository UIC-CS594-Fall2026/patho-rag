# Setup and execution

Run these commands from the repository root. Sections 1-4 prepare a fresh
checkout. If the data, model cache and selected collection already exist,
skip to section 5. The experiment scripts protect completed output directories
and collections, so rebuild in a separate checkout rather than deleting an
existing run.

## 1. Install the environment

Use Python 3.11 and Git on macOS or Linux. The pipeline runs on CPU and uses
four PyTorch threads. A GPU, Docker and a Qdrant account are not required.
Allow several GB of disk space for the dataset, weights, database and saved
embeddings. Initial downloads need internet access to Hugging Face. Gemini
access is needed only when generating new descriptions.

```bash
git clone https://github.com/UIC-CS594-Fall2026/patho-rag.git
cd patho-rag
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

All subsequent commands use this environment explicitly; activation is optional.

## 2. Download the pinned dataset

This downloads the original Parquet files from the revision recorded in
`configs/dataset_source.json`, verifies their sizes and SHA-256 hashes, and
writes the source manifest expected by the cleaner. It does not clean or
change the original records.

```bash
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

manifest = Path('configs/dataset_source.json')
source = json.loads(manifest.read_text())
destination = Path('data/pathvqa')
snapshot_download(
    repo_id=source['dataset'],
    repo_type='dataset',
    revision=source['revision'],
    local_dir=destination,
    allow_patterns=['README.md', 'data/*.parquet'],
)
shards = [item for item in source['files'] if item['path'].endswith('.parquet')]
assert len(shards) == 13
for item in shards:
    path = destination / item['path']
    assert path.stat().st_size == item['size'], path
    with path.open('rb') as handle:
        assert hashlib.file_digest(handle, 'sha256').hexdigest() == item['lfs']['oid'], path
target = destination / 'source.json'
if target.exists():
    assert json.loads(target.read_text()) == source, 'Existing source manifest differs.'
else:
    target.write_bytes(manifest.read_bytes())
print('Verified all 13 original dataset shards.')
PY
```

## 3. Download the pinned encoders

The build sequence preserves all six retrieval approaches, so it needs both
PLIP and BiomedCLIP. This command downloads only their required configurations
and weights into the cache layout used by the existing scripts. The revisions
and weight checksums come from `results/manifest.json`.

```bash
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

models = json.loads(Path('results/manifest.json').read_text())['model_revisions']
files = {
    'plip': ['config.json', 'preprocessor_config.json', 'pytorch_model.bin'],
    'biomedclip': ['open_clip_config.json', 'open_clip_pytorch_model.bin'],
}
for name, filenames in files.items():
    expected = models[name]
    directory = Path(snapshot_download(
        repo_id=expected['model'],
        revision=expected['revision'],
        cache_dir=Path('data/models/huggingface'),
        allow_patterns=filenames,
    ))
    for filename in filenames:
        assert (directory / filename).is_file(), filename
    with (directory / filenames[-1]).open('rb') as handle:
        assert hashlib.file_digest(handle, 'sha256').hexdigest() == expected['weights_sha256']
    print(f'Verified {name}: {directory}')
PY
```

The sample script also calls Hugging Face for the same pinned PLIP snapshot.
After downloading, set `HF_HUB_OFFLINE=1` in your shell if the rest of the build
must use only cached files.

## 4. Clean the data and build the indexes

Run each command in this order and continue only if it succeeds:

```bash
.venv/bin/python scripts/data_audit/clean_dataset.py
.venv/bin/python scripts/prepare_training_records.py
.venv/bin/python scripts/setup_qdrant.py
.venv/bin/python scripts/sample_retrieval.py
.venv/bin/python scripts/embed_and_retrieve.py
mkdir -p data/retrieval_comparison
.venv/bin/python scripts/compare_retrieval.py
.venv/bin/python scripts/compare_multiview.py
```

The cleaner creates `data/pathvqa_clean/` with the cleaned Parquet files,
manifest and row map. Training preparation saves 2,599 original images and
17,971 linked Q/A pairs under `data/prepared/train/`. The remaining commands
build the PLIP baseline, other retrieval variants and the selected BiomedCLIP
global/local collection. They also extract the 832 validation images under
`data/plip_full/validation_images/`.

The final command saves the selected model's summary under
`data/multiview_comparison/biomedclip_global_local/summary.json` and its
collection under `data/qdrant/`. The selected collection contains 2,599 points
and 10,396 vectors. Building embeddings and checking every validation search
can take several minutes, depending on the machine. These steps make no
Gemini calls and do not create relevance judgments or score descriptions.

No historical overlap-review artifacts are needed for these build commands.
Do not run multiple build or retrieval processes against the same local
Qdrant directory at once.

## 5. Configure generation and start the website

For new descriptions, copy `.env.example` to `.env` if you do not already
have a `.env` file. Set `GEMINI_API_KEY` to your own Google project key.
The optional second key is for historical batch-evaluation scripts; the
website uses only the first key. Never commit the populated `.env` file.

Start the server from the repository root:

```bash
.venv/bin/python scripts/demo_web.py
```

Open http://127.0.0.1:8765. To use another port:

```bash
.venv/bin/python scripts/demo_web.py --port 8766
```

The website has six pages. On **Live demonstration**:

1. Load the built-in validation example or upload a JPEG/PNG smaller than 10 MB.
2. Click **Retrieve references** to search the training collection.
3. Inspect the five distinct images, similarity scores and original Q/A.
4. Click **Generate with retrieval** or **Generate image only**. Each click
   attempts one Gemini request and saves its output under `data/demo_web/`.

Page navigation, retrieval and viewing saved examples make no Gemini calls.
The saved examples come from `results/demo_examples.json`; their original
image bytes are extracted during section 4. They do not require the original
50-image run directory. The experiments and results pages show the committed
study summaries, not scores for a newly uploaded image.

Stop the server with Ctrl+C. Restart it after changing Python code or moving
the website folder. If Gemini reports a quota or temporary availability error,
the request/error stays saved; the website does not automatically retry it.

## 6. Run the same pipeline from the CLI

Use your own image path and a new output name for each run:

```bash
.venv/bin/python scripts/retrieve_image.py /path/to/image.jpg --output data/retrieval_queries/example.json
.venv/bin/python scripts/describe_image.py /path/to/image.jpg --retrieval-json data/retrieval_queries/example.json --output-dir data/generation_queries/example_rag
.venv/bin/python scripts/describe_image.py /path/to/image.jpg --without-retrieval --output-dir data/generation_queries/example_image_only
```

Add `--dry-run` to either description command to prepare its request without
calling Gemini or requiring an API key. Similarity is an embedding match,
not a diagnostic probability. New Gemini descriptions can differ from the
saved examples even with temperature zero.

## Historical evaluation artifacts

The live pipeline and the published result tables can be used after the steps
above. Replaying an old evaluation is a separate operation: the tracked
summaries do not contain every raw judgment or API response.

| Operation | Additional original local inputs |
| --- | --- |
| Recreate overlap-based sample screening | `data/inspection/image_comparison/catalog.json`, `final_review/visual_group_members.csv` and the original reviewed overlap decisions. |
| Prepare/score the 40-query development review | `data/retrieval_comparison/analysis/` review pool and judgments, plus `data/multiview_comparison/analysis/` judgments. |
| Prepare full-validation relevance evaluation | `data/plip_full/analysis/validation_annotations_offline.jsonl`, `query_review_manifest.jsonl` and the previous 40-query judgments. Scoring needs explicit judgments for the complete required pool. |
| Reproduce the 50-image generation comparison | `data/generation_comparison/`, `data/full_validation_evaluation/queries.jsonl`, and the original `data/generation_evaluation_50/` plans, payloads and responses. |
| Reproduce the stopped 410-response reader scores | `data/final_test_collection_300/` and `data/test_reader_evaluation_300/`, including prepared inputs, raw reader responses and their recorded source snapshots. |

These directories remain in the original ignored local workspace and are
identified by the reports and checksums in `results/manifest.json`. They are
not downloaded by the setup commands or recreated by installing dependencies.
Do not substitute empty judgments or unreviewed overlap groups for them.
Historical plans can also verify exact code hashes; use their recorded source
revision or snapshots when replaying them, rather than changing the old plans.

The inspection source and its extra optional dependencies are described in
[`scripts/data_audit/README.md`](../scripts/data_audit/README.md). Viewing the
website's recorded result tables does not run those historical evaluations.
