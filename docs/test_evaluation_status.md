# Test evaluation status

The frozen system has generated all 600 descriptions for the fixed 300-image
test sample. The first semantic evaluation is provisional. The later AI
answer-extraction run was stopped by the user, who authorized scoring all 410
completed responses and cancelled the remaining 190. Its
[separate stopped-study report](test_reader_evaluation_410.md) scores every
completed response and gives a matched comparison on 144 images.

## Collection

The sample uses 300 images from the cleaned test split's 858 images, selected
with seed 20261211 after excluding known training/validation-related visual
groups. Unknown source/patient relationships remain possible. Test images and
their Q/A are never indexed as training references. Retrieval always searches
the 2,599 training images.

Each image has two descriptions from `gemini-3.5-flash-lite`, one with its full
query image alone and one with the same image plus retrieved original Q/A.
The retriever, prompts, model and generation settings were fixed beforehand.
Both conditions for an image use the same Google project. All 600 descriptions
passed completion, input-integrity, paired-setting and raw-response checks
before evaluation. Their output hashes are preserved.

The small collection-verification export is
[`results/test_generation_300.json`](../results/test_generation_300.json).
It records response counts and source checksums without embedding images,
API keys or complete request payloads in Git.

## Provisional semantic-judge study

Gemini `gemini-3-flash-preview` evaluated paired descriptions against the
original held-out Q/A text. It did not inspect image pixels or retrieved
training notes. The full
[protocol](test_description_evaluation_protocol.md) records earlier failed
judge attempts, model changes and validator amendments. The frozen generation
system and saved descriptions were not changed during those repairs.

| Original aggregate measure | Image only | With retrieval |
| --- | ---: | ---: |
| Correct annotation-fact coverage | 25.81% | 30.54% |
| Contradicted annotation-fact share | 3.73% | 3.77% |
| Omitted annotation-fact share | 49.71% | 46.60% |
| Uncertain annotation-fact share | 20.75% | 19.09% |

These are the original provisional macro averages over images, not final
clinical accuracy. They use judge-defined assessable fact groups. A 3.77%
contradicted-fact share does not mean only 3.77% of descriptions are wrong.
Incomplete Q/A cannot verify every generated statement.

The twelve-pair [triage](evaluation_triage.md) found eleven clear textual
scoring errors among 114 reviewed fact-side judgments, plus unresolved target
and claim-extraction problems. This is an AI-assisted audit, not independent
human ground truth or a measured full-evaluator error rate. The repeat/order
check agreed on 106/146 Q/A-side labels, about 72.6%, and changed grouping in
some pairs. Original judgments and scores were preserved; proposed corrections
were not applied selectively.

The original metrics, intervals, scope and source checksum are tracked in
[`results/test_description_evaluation_300_provisional.json`](../results/test_description_evaluation_300_provisional.json).
The numeric direction suggests possible annotation-coverage benefit, but judge
errors prevent treating it as a conclusive clinical improvement.

## Later answer-extraction evaluation

The reader is `gemini-3.5-flash-lite`, using the fixed prompt tested in the
[validation pilot](description_reader_pilot.md). It sees one saved description
and all of that image's original question strings. Gold-answer fields, query
images, original retrieved notes and the paired description are not supplied.
It returns answers or unknown, with source quotes.

The pilot completed 27/30 requests and exposed lost uncertainty, an irrelevant
cause answer, binary-answer-form errors and a missed explicit finding. Its
saved counts are in
[`results/description_reader_pilot_10.json`](../results/description_reader_pilot_10.json).
The user subsequently accepted these limitations and authorized the separate
test reader. Passing literal evidence checks is not semantic validation.

Python scores normalized yes/no accuracy, open-answer exact match, multiset
word-overlap F1 and unknown-answer rates. Unknown scores zero. A malformed
binary answer is retained and scores incorrectly rather than being silently
converted into yes/no. A copied long answer or a valid synonym can lose lexical
credit. Repeated generic questions can have different gold targets for an
image, which also limits interpretation.

The original scorer requires all 600 main reader responses to be present and
verified. The user subsequently authorized a separate stopped-study scorer
for the existing 410 responses. Those are now scored, with matched comparisons
on 144 complete image pairs and descriptive scores for all 410 responses.
The raw 2,863 answer records remain local; a small summary is tracked in
`results/test_reader_evaluation_410.json`. No result is claimed for the unrun
190 responses or as the originally planned full 300-image reader comparison.
See the [reader protocol](test_reader_evaluation_protocol.md) for allocation,
resume, retry and quota behavior. API availability and environment network
restrictions have interrupted execution; do not assume a live worker solely
because a saved status still says running.

## Preserved artifacts

- `data/final_test_collection_300/`: all original descriptions and generation evidence.
- `data/test_description_evaluation_300/`: semantic judgments, scores and triage.
- `data/description_reader_pilot_10/`: failed pilot, review and snapshots.
- `data/test_reader_evaluation_300/`: later reader payloads, responses, ledgers and resume evidence.
- `data/test_reader_evaluation_300/comparison_410/`: all 410 offline scores, the matched comparison and verification.
- `data/experiment_archive/`: verified backups and integrity receipts.

These are ignored local artifacts. The tracked summaries provide provenance
for reported numbers; a complete replay also needs the underlying local data,
model and experiment inputs. No independent clinical or human validation is
claimed for any of these evaluations.
