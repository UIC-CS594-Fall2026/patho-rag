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
