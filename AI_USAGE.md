# AI usage disclosure

This project used substantial AI assistance. Neeraj Vijayakumar Pattanashetti
directed the work and made project decisions. This document does not claim
that all code or evaluation judgments were independently produced by the
student. It covers the work saved at this repository checkpoint.

## ChatGPT / Codex assistant

The assistant helped explain the assignment and PathVQA, interpret research
reports, propose storage and retrieval designs, write and revise Python code,
run experiments, inspect outputs, write tests and prepare documentation. The
exact deployed assistant model revision is not recorded in the project files.

| Assistance | Affected code or artifacts | Verification and changes |
| --- | --- | --- |
| Dataset inspection and cleaning | `scripts/data_audit/`, `data/README.md`, pinned dataset manifest | Compared original bytes and decoded pixels, rechecked exact duplicate/conflict cases, preserved raw files and source-row maps, checked retained counts and checksums. |
| Retrieval design and implementation | Training preparation, Qdrant setup, sample/full embedding, comparison and single-image retrieval scripts | Checked vector shapes, finite values and normalization; compared stored Qdrant vectors/payloads and similarity scores against saved source arrays and NumPy calculations. |
| Embedding and preprocessing research | Model selection discussion, six retrieval approaches, `docs/retrieval_experiments.md` | Recorded pinned model revisions and actual view geometry. Retained all baselines. Partial relevance judgments were not presented as complete validation metrics. |
| Generation implementation | `scripts/describe_image.py`, generation pilots and study runners | Preserved prepared payloads, full query-image hashes, original training-reference Q/A, model/settings and raw responses. Checked paired conditions and normal completion before scoring. |
| Evaluation implementation | Retrieval metric tools, `score_generation.py`, `collect_test_responses.py`, `judge_test_descriptions.py`, both reader scripts | Added offline tests, completeness checks, evidence/provenance checks, quota controls and error preservation. Judge changes and failures are documented rather than erased. |
| AI-assisted review and adjudication | Development review, partial image-aware review, qualitative generation reviews, `docs/evaluation_triage.md`, reader pilot report | Reviews are labeled AI-assisted. They are not independent human or pathology-expert ground truth. Disagreements and uncertainty were preserved; proposed triage corrections were not silently applied to original scores. |
| Repository and writing assistance | README, protocol/report files, frozen configuration, tests and submission documentation | Compared reported figures with saved summaries, reviewed file inclusion, checked source integrity and ran offline tests. A full fresh-machine reproduction and final submission review remain outstanding. |

The assistance included algorithm-design suggestions and generated
implementation code, beyond concept explanations or syntax-only help. The
assignment prohibits LLM-generated algorithm design and vibe coding, and
states that disclosure does not make prohibited use permissible. This record
must not be interpreted as instructor approval or as resolving that policy
issue. The student needs to clarify acceptability with the instructor.

## Gemini as a system component

`gemini-3.5-flash-lite` generated descriptions from the complete query image,
optionally with the original Q/A text of five retrieved training references.
It was used for the five-image validation pilot, the 50-image validation
comparison and the fixed 300-image test collection. It did not fine-tune the
embedding model. Query gold answers were not supplied to the generator.

The same model also reads saved descriptions to extract question answers in
the reader pilot and later test-reader evaluation. Gold-answer fields are
kept local for Python scoring, although question strings themselves can name
conditions. This is a same-model evaluation proxy with known extraction
errors; it is not independent clinical validation.

## Gemini as a semantic evaluator

`gemini-3-flash-preview` judged the saved paired test descriptions against
held-out Q/A annotations. Earlier lightweight-model and `gemini-3.8-flash`
attempts and probes were preserved separately. The committed protocol records
the model/validator changes, accepted provenance rules and resulting
limitations. Invalid or incomplete earlier runs were not mixed into the final
semantic-judge aggregate.

A twelve-pair AI-assisted triage identified over-crediting, uncertainty errors,
fact-grouping problems and missing claim extraction. The original semantic
scores remain provisional. No independent human/pathologist review is claimed.

## Cooperative review agents and research assistance

Six assistant agents participated in the stopped image-aware retrieval review.
They reviewed 3,003 pairs after five initial parent-assistant reviews, for a
total of 3,008 saved judgments. Their precise model revisions are not exposed
in the retained artifacts. The review stopped because of credit cost, leaving
the full 13,397-pair pool incomplete. Later triage and the description-reader
experiments did not use review agents.

AI-assisted research summaries were also supplied during storage, encoder and
evaluation discussions. They informed comparisons; they were not treated as
measured project results. Actual dataset counts, preprocessing, model choices
and experimental scores are documented from the local artifacts.

## Verification limits and remaining updates

At this checkpoint the offline suite passes 79 tests. Automated checks do not
establish medical correctness, eliminate evaluator error or prove academic
policy compliance. The latest test-reader evaluation is incomplete, so no final
reader metrics are disclosed as completed results. Update this document if
additional AI tools are used for the final evaluation, video or submission.
API keys and private environment files are excluded from Git.
