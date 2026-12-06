# Ten-pair validation description-reader pilot

Use ten uniformly seeded image pairs from the completed 50-image validation
generation study. Seed: 20261224. Do not select using scores, diagnoses or reader
outcomes. Reuse the saved image-only and RAG descriptions without modification.
The existing 300-image test outputs and their evaluation remain unchanged.

For each image, run three isolated requests: image-only description, RAG
description and blank description. Each request has only one description and
the image's original question strings with deterministic IDs. No gold answers,
query images, retrieved notes, paired-condition descriptions or condition labels
are sent to the reader. Gold answers stay local for scoring.

Use the existing Gemini 3.5 Flash-Lite model, temperature zero, minimal thinking,
a 6,144-token output cap and a JSON schema. Open answers must copy a short span
from description evidence. Binary answers may be yes or no only with evidence.
The reader must return unknown for missing information or a merely tentative
alternative. A missing feature is not automatically absent. Open answers are
extractive to limit invented specificity, so synonym/paraphrase equivalence can
still be missed by exact-match and token scoring. The fixed reader is the same
model/provider used for generation, another limitation.

Before main requests on each project, check three synthetic descriptions:
explicit positive/negative findings, blank evidence, and tentative alternatives.
These include a partly unsupported compound yes/no question. Failure stops that
project before the real descriptions. Do not tune the prompt after seeing the
pilot results or automatically try another model.

There are 30 main requests and six calibration requests. Assign five image
triplets to each of the two previously authorized independent projects. A
project handles all three conditions for an image. Keep at least 10.1 seconds
between starts. A 15,000-token input reservation per request and no more than
six starts per minute remain below the previously supplied project input limit.
Cap each project's total attempts at 20. Only explicit HTTP 500/503 responses
may be archived and retried on the same project, with a 30-second cooldown.
Quota errors, ambiguous timeouts, model changes and invalid outputs stop that
worker; do not switch keys to work around them. Remaining provider quota is not
exposed to this runner.

Require normal completion, every question exactly once, status/answer agreement,
and quoted evidence present in the supplied description. An answered open span
must also occur in its quoted evidence. Literal evidence checks do not prove
that the quote entails the answer; direct text review is still needed. Preserve
every request, raw response, result, error, ledger and source snapshot. Do not
repair invalid model outputs or silently exclude failures.

Score yes/no questions by normalized exact-match accuracy. Score open questions
by normalized exact match and multiset token F1. Normalize Unicode, case,
punctuation and English articles. Unknown answers score zero, with abstention
counts and answer coverage shown separately. Keep the original Q/A rows as the
benchmark units; these are not counts of independent clinical facts. The pilot
summary uses question-level averages and makes no statistical improvement claim.

Pilot acceptance requires all synthetic checks, all 30 complete valid main
responses, every blank-control answer unknown, and a review of the supported
answers for guessing, partial-predicate credit and lost negation/uncertainty.
AI-assisted inspection is not human or pathology-expert validation. Passing
structural checks alone does not authorize a 300-image test expansion. Stop and
report the pilot findings first. No new generation, retrieval experiment,
agents, commits or pushes are part of this pilot.

## Synthetic-check wording clarification

Before any validation-description request, both projects returned lung tissue
for the synthetic organ question where the initial check accepted only lung.
This is a valid extractive answer, so the synthetic fixture now explicitly
accepts either form. The initial plans, checks and code snapshots are preserved.
The reader prompt and all prepared validation requests are unchanged. Benchmark
exact-match scoring is unchanged: lung tissue versus lung still has EM 0 and
token F1 2/3. No acceptable-answer table is sent to the reader. The cached six
calibration responses are reused rather than requested again.
