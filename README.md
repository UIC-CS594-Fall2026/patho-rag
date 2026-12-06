# CS 594: Vector Databases Programming Project

**University of Illinois Chicago | Fall 2026**
**Instructor:** A. Asudeh
**Course website:** https://asudeh.github.io/teaching/archive/cs594fall26

## Pathology Image RAG

This project investigates whether retrieving similar pathology images and their
annotations can help a system describe a new image. The input is an image;
retrieval returns distinct training images with their original Q/A pairs.
Embedding models use frozen pretrained weights, without fine-tuning.

All six retrieval runs are complete; relevance judging remains partial.
**BiomedCLIP global + local** is the frozen working retriever. Single-image
retrieval and Gemini description generation are implemented. A 50-image
validation comparison completed and verified all
100 descriptions before scoring. Retrieval increased literal annotation overlap,
but a ten-case AI review found both useful additions and misleading reference
diagnoses. See the [50-image study](docs/generation_evaluation_50.md) and the
earlier [five-image pilot](docs/generation_pilot.md).

A fixed 300-image test sample has also produced all 600 paired descriptions.
The first AI evaluation is provisional because a review found judge errors.
The user stopped a separate answer-extraction evaluation and authorized scoring
its 410 completed responses. All 410 are scored; the matched 144-image subset
scores 5.79% versus 10.18% yes/no accuracy, 0.22% versus 0.67% open exact match,
and 2.75% versus 3.76% open-answer F1 (image only versus RAG). These are strict
AI-extracted annotation proxies with known evaluator errors. See the
[410-response report](docs/test_reader_evaluation_410.md) and
[test evaluation status](docs/test_evaluation_status.md).

## Video demo link: 
https://drive.google.com/drive/folders/1-47wILsTgyAH-aUDCa2MAj-DOD5D5YSg?usp=sharing 

## Team

This is a solo project by **Neeraj Vijayakumar Pattanashetti**, UIN **676501525**.
Responsibilities include project decisions, dataset-cleaning scope, experiment
selection, evaluation decisions, interpretation and final submission. Code,
documentation and reviews were developed with substantial AI assistance,
described in [AI_USAGE.md](AI_USAGE.md).

## Architecture

```mermaid
flowchart TD
    T[Training images and original Q/A] --> E[Frozen BiomedCLIP encoder]
    E -->|Training vectors| V[Local Qdrant]
    Q[New query image] --> E
    E -->|Query vectors| S[Global and local similarity search]
    V --> S
    S -->|Top five distinct references and Q/A| G[Gemini description generator]
    Q -->|Complete query image| G
    G --> D[Generated description]
```

The encoder makes one padded whole-image view and three geometric detail
crops. Each produces a normalized 512-dimensional vector. Qdrant stores
10,396 vectors across 2,599 original training-image points, with the original
Q/A in each point's payload. There is no separate relational annotation
database in the implemented system.

Retrieval scores each reference using equal weights for whole-image cosine
and the mean best reference-crop cosine for each query crop. Local matches
can reuse the same reference crop. Gemini receives the complete query image
and retrieved Q/A text; it receives no reference images. The comparison
baseline uses the same generator and query image with no retrieved Q/A.
The exact model revisions, preprocessing, prompts and checksums are in the
[frozen configuration](configs/frozen_system_v1.json).

## Data and Storage

The cleaned PathVQA copy contains 4,288 distinct images and 29,803 Q/A rows.

| Split | Images | Q/A rows |
| --- | ---: | ---: |
| Training | 2,599 | 17,971 |
| Validation | 832 | 5,727 |
| Test | 858 | 6,105 |

One identical image appears in both training and validation, so the image
counts do not sum to the global unique count. See the [data notes](data/README.md)
for inspection, cleaning and overlap details.

Qdrant runs locally under `data/qdrant/`. Each point represents one training
image and keeps its image ID, local path, original Q/A pairs and provenance.
The selected collection, `pathvqa_train_biomedclip_global_local_v1`, has one
512-dimensional global vector and three 512-dimensional local vectors per
image. Retrieved results are grouped by the original image, not by crop.

Datasets, downloaded weights, database files, arrays, raw judgments and backups
remain local and are ignored by Git. Small results summaries are tracked in
[results](results/manifest.json).

## Setup and Retrieval

Use Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/setup_qdrant.py
```

The following is the original run sequence, with the cleaned data available
under `data/pathvqa_clean/`, including its manifest and row map:

```bash
.venv/bin/python scripts/prepare_training_records.py
.venv/bin/python scripts/sample_retrieval.py
.venv/bin/python scripts/embed_and_retrieve.py
.venv/bin/python scripts/compare_retrieval.py
.venv/bin/python scripts/compare_multiview.py
```

The sample script downloads the pinned PLIP checkpoint. The comparison scripts
also require the pinned BiomedCLIP checkpoint cached under `data/models/`.
See [experiment settings and prerequisites](docs/retrieval_experiments.md).
Completed outputs and experimental collections are protected against overwrite;
do not rerun this sequence over the existing completed runs.

The existing cleaning and audit source is now under
[`scripts/data_audit/`](scripts/data_audit/README.md), with the pinned upstream
file manifest in [`configs/dataset_source.json`](configs/dataset_source.json).
A fresh checkout still needs the original dataset, model checkpoints and
reviewed overlap artifacts. A complete clean-machine replay has not yet been
verified; the commands above describe the existing local workflow.

## Retrieve References for One Image

With the cached model and selected Qdrant collection available, run:

```bash
.venv/bin/python scripts/retrieve_image.py /path/to/image.jpg --output data/retrieval_queries/query_001.json
```

This embeds the input image's whole-image view and three local crops, then
returns five distinct training images using the saved global/local scoring
rule. Each result includes its image path, combined and component scores, and
original Q/A pairs with provenance. Reference image paths are relative to the
repository root. The JSON also flags exact image-byte overlap with training.

Use `--top-k` to change the number of references. Omit `--output` to print JSON
instead. Existing output files are never overwritten. The tool reuses local
weights and queries the existing index; it does not generate a description.
Similarity scores measure embedding matches, not diagnostic confidence.

The `ImageRetriever` class can be reused for multiple queries in one process,
keeping the model loaded. Call `close()` when finished to release Qdrant.

## Generate a Description with Gemini

Set `GEMINI_API_KEY` in your environment or the repository's ignored `.env`
file. Keep the key out of source code and Git. The generator uses the Gemini
REST API, so no additional SDK is required.
Use [.env.example](.env.example) for the variable names. Two-project evaluation
also uses `GEMINI_API_KEY_2`; single-image generation only needs the first key.

```bash
.venv/bin/python scripts/describe_image.py /path/to/image.jpg --output-dir data/generation_queries/query_001_rag
```

The default model is `gemini-3.5-flash-lite`, with temperature 0, minimal
thinking and a 768-token output limit. One command attempts one generation
request. There are no automatic retries or model fallbacks. API availability,
quotas and billing depend on the selected model and your Google project.

Gemini receives the complete EXIF-oriented RGB query image and the original
Q/A text for five retrieved training references. Reference images, local
file paths and similarity scores are not sent. Validation answers are not
loaded or supplied. The prompt treats reference annotations as fallible
context about other images and asks for a cautious, concise description.

To reuse a retrieval result, add `--retrieval-json` with the JSON file saved
by `retrieve_image.py`. The generator checks the query image hash, selected
model metadata, distinct reference IDs and original training Q/A before use.

For the image-only baseline, use the same image and a separate output folder:

```bash
.venv/bin/python scripts/describe_image.py /path/to/image.jpg --without-retrieval --output-dir data/generation_queries/query_001_image_only
```

Both modes use the same description instructions and generation settings;
only the reference context changes. Temperature 0 does not guarantee identical
responses across requests. `--dry-run` prepares the request without calling
Gemini or requiring a key. `--model` and `--max-output-tokens` allow explicit
changes; an alternative model must support the configured thinking level.

Each new output directory preserves the request, settings, script snapshot,
retrieval evidence when present, raw response, description and token usage.
Errors are saved without the key. Existing output directories are never
overwritten. A completed response must have a normal stop reason; blocked or
truncated responses remain available for inspection and are not retried.

The five-image pilot and the larger 50-image study are saved separately.
The latter used the unchanged generator and retriever on 50 newly sampled
validation images. All 100 responses passed completion and input-integrity
checks before comparison. These studies do not establish clinical accuracy.
The later test study reused this frozen system; see the status below.

## Results and Evaluation

All six approaches indexed 2,599 training images and retrieved references for
all 832 validation images. Retrieval did not use validation answers. This
six-method comparison was a validation experiment; it did not compare all six
retrievers on the test split.

Two reviews are saved separately:

- A completed **40-query development review**, based on Q/A annotations.
- A stopped **3,008-pair image-aware AI review**, drawn from a required pool
  of 13,397 pairs. Its percentages describe reviewed results only, not complete
  validation Precision@5 or nDCG.

Read the [comparison and decision](docs/retrieval_experiments.md) and the
[preliminary results CSV](results/retrieval_review_3008.csv).
BiomedCLIP global + local had the highest related-or-strong share in the partial
review, but the evidence does not establish a definitive winning method.
Both reviews use AI judgments; expert clinical validation remains pending.

The retrieval review tools prepare pools and calculate metrics from explicit
saved labels. Full-validation scoring refuses incomplete judgment sets.
The separate generation-evaluation tools can call Gemini when their explicit
`run` action is used. They save requests, raw responses, errors and provenance.
Do not start a second runner against an existing live experiment directory.

The fixed test study covers 300 images from the 858-image test split, with
one image-only and one RAG description per image. All 600 descriptions were
verified before evaluation. The original semantic-judge results and the
twelve-pair [evaluation triage](docs/evaluation_triage.md) are preserved.
The later AI reader extracts answers from each description without seeing
the gold-answer fields. Python calculates normalized yes/no accuracy,
open-answer exact match, word-overlap F1 and unknown-answer rates. The original
runner requires all 600 reader responses. The separate user-approved offline
scorer includes the 410 completed responses and compares the 144 images with
both conditions. The remaining 190 requests were cancelled. These are
annotation-based proxies with known AI extraction errors, rather than clinical
accuracy.

Read the [test evaluation status](docs/test_evaluation_status.md),
[semantic-judge protocol](docs/test_description_evaluation_protocol.md),
[reader pilot](docs/description_reader_pilot.md) and
[reader protocol](docs/test_reader_evaluation_protocol.md). The later scope
amendment and scores are in the [410-response report](docs/test_reader_evaluation_410.md).

Run the metric tests with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Project Documentation

The [repository inventory](docs/repository_inventory.md) explains the code,
documentation and local-only artifacts. The
[submission checklist](docs/submission_checklist.md) separates completed work
from the remaining setup verification, evaluation and video work.

The recorded video demonstration is not yet available. Its accessible link
must be added here before submission. The demonstration must show the actual
implementation running, together with results and limitations.

## Academic Integrity and LLM Usage

All submitted work must be original.

Students must explicitly document how they used LLMs. LLMs may be used to understand concepts, locate and understand papers, and assist with syntax-level issues. LLM-generated algorithm designs and vibe coding are not permitted.

Refer to the course syllabus and slides for the complete academic integrity and late-submission policies.
The project-specific disclosure is in [AI_USAGE.md](AI_USAGE.md). Disclosure
does not by itself establish compliance with the course's restrictions.
