# Generation comparison on 50 validation images

The unchanged retrieval-augmented system produced more literal matches with the
images' PathVQA annotations than image-only generation. This is evidence of
better annotation coverage, not a clinical accuracy result. A separate ten-case
AI review found useful additions alongside misleading reference diagnoses.

## Setup

We sampled 50 new validation images uniformly from 726 eligible image IDs with
seed `20261207`. The sample excluded the previous 40-query development set, the
five generation pilot images, exact training overlap and previously flagged
visual overlap. Unknown near duplicates and patient independence remain
unresolved. No query answers or generation outcomes were used for selection.

Each image received two descriptions from `gemini-3.5-flash-lite`: image only,
and image plus original Q/A text from five distinct training references.
BiomedCLIP global + local retrieved those references from all 2,599 training
images. We reused the already verified full-validation rankings without changing
their order. No new encoder, prompt, reference-selection rule or fine-tuning was
introduced. Reference images and hidden query answers were not sent to Gemini.

Both conditions used the same complete EXIF-oriented RGB image, description
instructions, temperature 0, minimal thinking and a 768-token output cap.
All 100 payloads were saved before generation and job order was shuffled with
seed `20261208`. There was one successful response per condition per image.

## Completion and rate checks

All 100 descriptions completed and passed verification before any comparison:

- Every response had a normal `STOP` finish reason and nonempty description.
- Saved descriptions matched their raw responses.
- Requests matched the frozen inputs, image hashes, reference Q/A and settings.
- All 50 pairs shared the same image, instructions and generation settings.
- Every response reported model version `gemini-3.5-flash-lite`.
- Description lengths ranged from 57 to 113 whitespace-separated words.
- Request starts were at least 10.000 seconds apart; the maximum was six
  attempts in any rolling 60 seconds. The maximum observed successful-response
  input usage in a rolling minute was 11,383 tokens.

There were 103 attempts: 100 successful responses and three explicit HTTP 503
high-demand errors. No HTTP 429 rate-limit error occurred. The first failure
stopped the initial runner. Recovery then allowed only explicit HTTP 500/503
errors, with cooldowns and strict retry limits. All three rejected attempts
were preserved intact, and their identical requests succeeded on retry.
Quota errors, ambiguous timeouts, blocked or truncated responses were not
automatically retried. The original run controls and the recovery amendment
are saved. No model fallback was used.

Successful responses reported 166,321 input tokens and 11,396 output tokens,
177,717 total. Rejected HTTP 503 responses supplied no token usage. No additional
model judge or review agents were used. The test set was not evaluated.

## Automatic annotation-overlap comparison

Only after the verification gate passed did we load the hidden query Q/A.
All 50 images had at least one open answer and were included in these scores.

| Lexical measure | Image only | With retrieval |
| --- | ---: | ---: |
| Mean open-answer phrase coverage | 0.1487 | 0.2649 |
| Mean unique-answer token precision | 0.0271 | 0.0400 |
| Mean unique-answer token recall | 0.2733 | 0.4079 |
| Mean unique-answer token F1 | 0.0464 | 0.0684 |

Phrase coverage is the fraction of an image's distinct open-answer strings
that appears as a complete normalized token sequence in its description,
averaged over images. It increased on 12 images, tied on 37 and decreased on one.
The mean paired increase was 0.1162, with an image-bootstrap 95% interval of
[0.0490, 0.1924]. Token F1 increased on 29 images, tied on seven and decreased
on 14; its mean paired increase was 0.0221 [0.0115, 0.0329]. Intervals used
2,000 image resamples with seed `20261210`.

The scorer normalizes Unicode, case and punctuation, deduplicates open-answer
strings and excludes yes/no answers. Token scores compare unique word sets.
There is no stemming, stopword removal, synonym expansion or negation handling.

These are lexical measures. A matched phrase may be negated or used incorrectly.
An unmatched phrase may be expressed with a valid synonym. The Q/A reference is
incomplete, so token precision is not factual precision. Conditions stated only
inside yes/no questions are absent from these lexical targets. Sampling intervals
do not resolve these validity limits or generation randomness.

## Ten-case qualitative check

Before generation, seed `20261209` selected cases 18, 19, 22, 24, 27, 35, 40, 41,
44 and 46. The parent assistant viewed each original query image and compared
both descriptions with the hidden Q/A and supplied reference text. This was an
unblinded AI review, not independent human or clinical evaluation.

| Case | Assessment | Evidence |
| --- | --- | --- |
| 18 | Uncertain | Both describe the bone specimen. RAG adds possible metastases/myeloma from references, but the query Q/A gives only joints and a vague exposure comment, so those additions cannot be adjudicated. |
| 19 | No clear improvement | Both describe a granuloma and giant cell. RAG mentions sarcoidosis specifically as reference context while withholding a definitive cause; neither recovers the annotated tuberculosis. |
| 22 | No clear improvement | Both describe inflammatory exudate in lung airspaces. RAG adds reference-linked red cells but does not clearly improve the core annotated findings. |
| 24 | Concerning deterioration | Query Q/A names bacterial bronchopneumonia. RAG shifts toward emphysema, chronic obstructive disease and smoking history from R1. The image-only description stays closer to the acute airway inflammation. |
| 27 | Concerning deterioration | Query Q/A names vasculitis/polyarteritis nodosa. RAG adds myocardial infarction or gastrointestinal injury from R1/R2 rather than recovering that finding. Both descriptions remain imperfect. |
| 35 | Helpful annotation alignment | Image only suggests a salivary-gland lesion. RAG names pancreas/cystic fibrosis, matching the query Q/A and relevant references. |
| 40 | Mixed | RAG recognizes the visible pointers but omits the baseline's pale/vacuolated-cell detail. Neither identifies the annotated foamy macrophages. |
| 41 | Helpful annotation alignment, with ambiguity | RAG adds abdominal aorta and fusiform aneurysm, supported by positive query Q/A. The query annotations contain differing statements about atherosclerosis, so the plaque claim is not cleanly adjudicated. |
| 44 | Helpful annotation alignment | RAG adds cartilage loss and possible fibrotic change in a joint, matching the query Q/A. A close gross-joint reference was also viewed; this does not establish independent patient/specimen provenance. |
| 46 | Helpful annotation alignment | Both identify liver inflammation. RAG additionally suggests the annotated primary biliary cirrhosis, with uncertainty, using relevant references. |

Four reviewed cases gained annotation-aligned specificity, two raised concerns,
two showed no clear improvement, one was mixed and one was uncertain. These
counts describe ten selected cases only; they are not accuracy rates for all
50 images or the dataset. Unsupported claims are not automatically false.

## Interpretation and saved outputs

The larger sample provides a more balanced result than the five-image pilot:
retrieval can supply useful information, while reference-driven errors still
occur. We have not established that the final descriptions are more clinically
correct overall. No prompt or retrieval changes were made in response to these
results. Keep this study as the baseline for a later controlled change.

Local outputs are under `data/generation_evaluation_50/`: the sample and protocol,
100 prepared payloads, per-image retrieval records, all requests and raw responses,
three preserved failures, verification, usage, per-case scores and qualitative
notes. `comparison/report.html` displays all 50 images and both descriptions.
The backup is `data/experiment_archive/generation_evaluation_50.zip`.

`scripts/evaluate_generation.py` implements preparation, rate control, bounded
recovery and the verification gate. `scripts/score_generation.py` refuses to score
until all 100 outputs pass. Their offline tests cover request integrity, incomplete
responses, budget limits, cooldowns and lexical-score boundaries. Completed
experiment outputs must not be overwritten or deleted to rerun the study.
