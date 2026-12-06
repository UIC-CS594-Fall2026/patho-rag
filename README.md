# CS 594: Vector Databases — Programming Project

**University of Illinois Chicago | Fall 2026**

**Instructor:** A. Asudeh

**Course website:** https://asudeh.github.io/teaching/archive/cs594fall26

## Project: VectorDB + RAG for Pathology

Pathology images contain rich visual information but often have limited descriptive metadata.

The goal of this programming project is to investigate whether existing image descriptions, combined with vector similarity search and retrieval-augmented generation (RAG), can provide useful descriptive information about pathology images.

Students will develop a system that integrates vector embeddings, vector database retrieval, and RAG to explore this question.

## Suggested Resources

**Dataset: PathVQA**

Our cleaned copy contains 4,288 distinct images and 29,803 question-answer rows.
The training split contains 2,599 images and 17,971 Q/A rows.
See [the data inspection and cleaning notes](data/README.md) for the counts and limitations.

Dataset: https://huggingface.co/datasets/flaviagiammarino/path-vqa

**Embedding model: PLIP**

Pathology Language-Image Pretraining (PLIP) is a candidate model for generating pathology image embeddings.

Repository: https://github.com/pathologyfoundation/plip

These resources are recommended starting points. The implementation design and evaluation methodology should be documented by each team.

## Local Qdrant Setup

Use Python 3.11 to create the project environment:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/setup_qdrant.py
```

This creates a persistent local Qdrant collection named `pathvqa_train_plip`
under `data/qdrant/`, with 512-dimensional vectors and cosine similarity.
It runs inside Python without a separate database server.
See the [Qdrant local-mode documentation](https://github.com/qdrant/qdrant-client#local-mode).

The collection starts empty. Re-running the setup preserves existing records
and checks that the vector configuration is compatible.
The database files and Python environment are ignored by Git.

The planned record contains one training-image vector plus metadata for its
image ID, local image path, original Q/A pairs, and source information.

## Prepare Training Records

With the cleaned data available under `data/pathvqa_clean/`, run:

```bash
.venv/bin/python scripts/prepare_training_records.py
```

This groups the 17,971 cleaned training Q/A rows into 2,599 image records.
It saves each original JPEG once in `data/prepared/train/images/` and writes
one JSON record per image to `data/prepared/train/records.jsonl`.

Each record contains an image ID based on its original byte checksum, a stable
UUID for Qdrant, a repository-relative image path, and the original Q/A pairs.
Each Q/A retains its cleaned row number and original file, row, and filename.
Source row numbers are zero based. `summary.json` records counts and checksums.

The script processes training data only and refuses to overwrite an existing
prepared output or unfinished build directory. Images retain their original
bytes and color modes; RGB conversion belongs to the later embedding step.
These generated files remain ignored by Git.

## Sample PLIP Retrieval Check

After preparing the training records, run:

```bash
.venv/bin/python scripts/sample_retrieval.py
```

This uses the pretrained `vinid/plip` vision encoder at revision
`67ade53ddd32195868f422585f72698ef5d15094`, with unchanged weights on CPU.
Images are converted to RGB, then processed with the model's published resizing,
center crop, and normalization. Each embedding is a normalized 512-number vector.

The sample contains 128 training images, including RGB, CMYK, and grayscale
originals, selected with seed 42. Their vectors and original Q/A metadata are
saved in the separate `pathvqa_train_plip_sample` collection. The main collection
is left unchanged.

Eight distinct validation images are used as image-only queries. Exact image
bytes shared with training are skipped when choosing these sample queries;
validation answers are not read or indexed. Each query returns three distinct
training images. This does not change the dataset or establish visually
independent evaluation splits.

The script checks embedding dimensions and norms, persisted vectors and Q/A
metadata, self-search, and agreement with direct NumPy cosine rankings.
Arrays, selected records, query images, results, and a summary are saved under
`data/plip_sample/`. Model files are cached under `data/models/`. Both directories
are ignored by Git. Existing sample outputs or collections are not overwritten.

This is a functional check, not a retrieval-quality or medical-accuracy benchmark.

## Full Training Index and Validation Retrieval

After the sample check, run:

```bash
.venv/bin/python scripts/embed_and_retrieve.py
```

This completes the `pathvqa_train_plip` collection with all 2,599 training
images and their 17,971 original Q/A pairs. It checks compatibility before
reusing the 128 sample embeddings, then embeds the remaining 2,471 images
with the same pinned PLIP model and official preprocessing.

All 832 unique validation images are used as image-only queries. The eight
existing query embeddings are reused. Validation answers are not read or
indexed by this script. Each query returns five distinct training images,
with IDs and cosine scores saved for later analysis. Exact image overlap
with training is flagged in the query manifest and results rather than
removed from the dataset. Overlapping cases should be reported separately.

The script verifies every persisted training vector and Q/A payload after
reopening Qdrant and checks every validation query's scores against direct
NumPy cosine search. It saves embeddings, image ID mappings, validation
query images, rankings, checksums, and a run summary under `data/plip_full/`.
Result image IDs resolve to the original annotations in
`data/prepared/train/records.jsonl` and the Qdrant payloads.

Existing full-run output, an unfinished build directory, or a nonempty main
collection stops the script before insertion. The original sample is preserved,
and all generated data remains ignored by Git. Retrieval relevance and the
effect on generated descriptions require a separate evaluation.

## Embedding Comparisons

`scripts/compare_retrieval.py` compares the saved PLIP crop baseline, whole-image
PLIP padding, BiomedCLIP with its standard crop, and BiomedCLIP reranking of the
first 20 PLIP candidates. It uses frozen, pinned models and separate collections.
The downloaded model files must already be available under `data/models/`.
Its arrays, top-20 rankings, settings and annotation-based review are saved in
`data/retrieval_comparison/`.

To compare global and local views with both encoders, run:

```bash
.venv/bin/python scripts/compare_multiview.py
```

This uses the same 2,599 training images and 832 validation queries. Each image
has one padded full-image view and three square crops, each covering 75% of its
shorter side. Crops run along the longer axis at the start, middle and end.
Square images use the horizontal axis. These are geometric windows, not
detected panels. Every view is resized to 224 x 224 and normalized for its model.

Each experimental Qdrant collection contains one point per original image,
with one global vector, three local vectors and one original Q/A payload.
The global score is full-view cosine. The local score averages each query
crop's best match among all three reference crops, allowing different positions
to match. The final score weights global and local equally. Both models use
the same fixed geometry and scoring rule; their vector spaces remain separate.

The script saves embeddings, image order, crop coordinates, top-20 distinct-image
rankings and all training-candidate component scores under
`data/multiview_comparison/`. It verifies persisted vectors, payloads and every
query's Qdrant scores against NumPy. Expensive embeddings are saved before
search begins. Existing outputs and collection names are never overwritten.
A backup of prior result files and code, with checksums, is recorded in
`data/multiview_comparison/preservation.json` and stored in
`data/experiment_archive/`.

## Retrieval Evaluation

`scripts/review_multiview.py prepare` combines the six methods' top-five
references for the existing 40-query development review. It preserves earlier
annotations and prepares unreviewed pairs for explicit assessment.
`scripts/review_multiview.py evaluate` requires a label for every pooled pair
before reporting development metrics. These labels are annotation-based AI
proxies, not expert clinical ground truth.

For a separate review covering all 832 validation queries, use:

```bash
.venv/bin/python scripts/evaluate_full_validation.py prepare
```

Preparation requires the saved rankings, offline validation annotations and
known-overlap manifests under `data/`. It checks image hashes, Q/A links and
query coverage, then prepares 13,397 distinct query/reference pairs, a shared
rubric, blinded pair records, and human-audit and order-swap templates.
It does not call a model or automatically assign labels.

The original 659 development judgments remain separate from image-aware
assessments. Validation Q/A are used only for evaluation, never for retrieval.
The test split is not evaluated.

After every required pair has a valid image-aware assessment, scoring is:

```bash
.venv/bin/python scripts/evaluate_full_validation.py evaluate
```

Scoring refuses incomplete judgments. It supports strong and partial-or-strong
precision and success rates, uncertain and potentially misleading rates, and
pool-relative nDCG@5 with explicit unknown-label completion bounds. These bounds
are not confidence intervals or measures of assessor accuracy. Model judgments
remain provisional until a genuine human audit is completed.

The later conversational review was stopped at 3,008 of 13,397 pairs. It is
stored separately under `data/full_validation_evaluation/conversation_review/`.
It does not supply complete full-validation metrics. No model judge starts as
part of the scripts above.

Run the metric tests with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Project Documentation

Each team should update this README with:

- Team members and responsibilities
- System architecture and implementation choices
- Installation instructions and dependencies
- Instructions for running the system
- Evaluation methodology and experimental results
- Known limitations

## Academic Integrity and LLM Usage

All submitted work must be original.

Students must explicitly document how they used LLMs. LLMs may be used to understand concepts, locate and understand papers, and assist with syntax-level issues. LLM-generated algorithm designs and vibe coding are not permitted.

Refer to the course syllabus and slides for the complete academic integrity and late-submission policies.
