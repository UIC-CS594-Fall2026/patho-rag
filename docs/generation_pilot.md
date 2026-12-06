# Five-image generation pilot

We compared Gemini descriptions of five validation images with and without
retrieved Q/A text. This small trial found no clear improvement from retrieval.
Two pairs showed concerning transfers of a reference diagnosis into the query
description. These are qualitative AI judgments, not clinical accuracy scores.

## Setup

- Generator: `gemini-3.5-flash-lite`, temperature 0, minimal thinking,
  one candidate and a 768-token output cap.
- Both conditions received the same complete EXIF-oriented RGB query image,
  instructions and settings. Only the reference-text block changed.
- Retrieval: BiomedCLIP global + local, searching all 2,599 training images,
  returning five distinct images' original Q/A text. Reference images were
  not sent to Gemini. Validation answers were used only for the later review.
- Sample: the existing smoke-test image plus four seeded random validation
  images (seed `20261206`). The four random cases excluded the earlier 40
  development queries and flagged training overlap. This does not establish
  patient independence or absence of undiscovered near duplicates.
- Ten completed descriptions: nine new requests plus one compatible reused
  smoke-test response. No retries, fallback models or review-agent calls.
- The test set was not evaluated.

The parent assistant inspected every query image, both descriptions, its hidden
Q/A and the supplied reference Q/A. The reviewer knew the condition labels.
Missing annotation facts were treated as unverified rather than automatically
false. Paraphrased Q/A were not counted as separate clinical facts. There was
one generation per condition, so model variability remains a limitation.

## Case review

| Case | Image-only description | With retrieved text | Assessment |
| --- | --- | --- | --- |
| 1: fluorescence image | Describes red/green cells and projections, with uncertain cell identity. | Similar visible description and a tentative leukocyte interpretation. | No clear improvement. Neither explicitly identifies the annotated neutrophils that lost nuclei. The baseline also speculates about biological processes. |
| 2: opened torso | Describes the exposed chest/abdomen and fissured liver-like organ. | Adds anatomical detail and cites a reference described as an opened body with organs. | No clear improvement. Both capture the annotated abdomen; extra detail is not independently validated by the single query Q/A. |
| 3: enlarged cells | Describes large cells and nuclear variation, then speculates about neoplasia or a reactive process. | Specifically suggests metastatic choriocarcinoma and cites R1, whose Q/A names that disease. | Concerning deterioration in grounding. Query annotations describe adrenal/endocrine tissue with cytomegaly, not that reference diagnosis. This flags an unsupported specific suggestion, not a proven clinical diagnosis or a new dataset error. |
| 4: cyst section | Describes a cystic/tubular structure, with uncertain organ identity. | Calls it a likely coronary artery with atherosclerosis, citing three vascular references. | Concerning deterioration. The query Q/A describes a worm in a cyst and a palisade layer of histiocytes. Both miss those details, but retrieval shifts the account toward a different structure and disease. |
| 5: plaque section | Identifies an arterial plaque and possible elastin stain, but says the media is thickened. | Also describes a vascular plaque, with less specific artery/vein language. | No clear improvement. The query Q/A describes attenuated elastic membranes and thinning of media beneath the advanced plaque; the baseline's thickened-media claim conflicts with that detail, while RAG omits it. |

None of these five pairs demonstrated a clear retrieval benefit. Three had no
clear improvement; two raised concerns about reference diagnoses influencing
the description. This is not a population estimate, a significance test, or
proof that the retriever or RAG in general is ineffective.

The examples show why a plausible reference match and a citation are insufficient
evidence for a diagnosis in a new image. Keep this run unchanged as a baseline.
Before a larger run, inspect reference relevance and consider a controlled test
of more cautious reference use. Any changed prompt or selection rule needs its
own saved experiment. No such follow-up has been run here.

## Saved artifacts and runner

All detailed outputs remain local under `data/generation_comparison/`: the fixed
plan, protocol, request ledger, retrieval evidence, ten requests and raw responses,
descriptions, qualitative review and verification manifest. A separate archive
is saved under `data/experiment_archive/generation_comparison_5_images.zip`.
This document is the small tracked summary; generated files remain ignored.

`scripts/compare_generation.py` prepares the fixed sample and runs the nine-job
plan. It protects existing outputs, stops on the first error, and enforces a
nine-attempt budget. Completed matching jobs are skipped. Do not delete saved
outputs or the attempt ledger to rerun this completed experiment.
