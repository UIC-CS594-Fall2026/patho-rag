# Fixed test description evaluation protocol

The user authorized semantic scoring after collecting all 600 descriptions.
The frozen retriever, generator, test selection and generated descriptions remain
unchanged. Results live separately in `data/test_description_evaluation_300/`.
No commit or push is authorized by this evaluation request.

## Evidence and judgments

Use the cleaned original test Q/A, joined through the existing row map's raw
image SHA-256. Verify the cleaned Parquet checksum and all collection artifacts
before loading held-out text. Neither training references nor query images are
given to the judge. This measures agreement with incomplete annotations, not
image-grounded clinical correctness.

Use Gemini `gemini-3-flash-preview`, temperature zero, low thinking and a
JSON response schema. Supported/contradicted claim schemas require nonempty Q/A
provenance. The judge is from the same model family as the generator.
The generator remains `gemini-3.5-flash-lite`. This is a limitation; it is not
an independent expert assessment. The schema,
prompt, source code, input hashes and anonymous A/B mappings are saved before
test judging. Balance which condition is A within each project. Do not ask the
judge which description wins. Calculate outcomes from its factual labels.

Each image pair shares a fact inventory. Group only equivalent Q/A restatements
so the same fact is not counted twice. Every original Q/A must occur in exactly
one group. Preserve distinct positive and negative facts. Exclude conflicting
or uninterpretable annotation groups identically for both descriptions, with
reasons. Partial compound-answer coverage and ambiguous assertions are uncertain.
Read negative answers in the context of their questions. A no answer does not
automatically mean an anatomical finding is absent.

Each assessable fact receives correct, contradicted, omitted or uncertain for
each description. Correct and contradicted require quoted evidence. When
locating that quote, ignore only R-number citation markers, whitespace and case;
never normalize clinical words, negation, punctuation or qualifiers.
Explicitly asserting both a finding and its opposite counts as contradicted.
Do not mistake an omission for a contradiction. List the distinct generated
query-image claims, preserving uncertainty, and classify them as supported,
contradicted, unverified or uncertain against the Q/A. Unverified does not mean
false or hallucinated. The annotations do not exhaustively describe the images.

## Metrics fixed before judging

For each description, correct fact coverage, contradiction rate, omission rate
and uncertain fact rate divide their fact counts by all assessable fact groups.
The four rates sum to one. Report excluded groups. Unverified claim rate divides
unverified generated claims by all judge-extracted distinct query-image claims;
it is undefined if there are no claims. This denominator depends on the judge's
claim extraction, another limitation.

Report macro averages over images, paired RAG-minus-image-only differences and
95% intervals from 2,000 paired image-bootstrap samples. Use seed 20261223.
Report yes and no annotation subgroups separately. Equivalent groups linked to
different question forms can appear in multiple subgroups. Also retain the old
open-answer phrase coverage and unique-token precision, recall and F1 as
secondary measures with their existing yes/no exclusions and limitations.

A paired RAG win requires better coverage without more contradictions, or fewer
contradictions without worse coverage. A loss is the reverse. Equal coverage
and contradiction rates form a tie. Improvements in one accompanied by worsening
of the other are mixed tradeoffs. Undefined factual scores are unassessable.
Do not turn these categories into a weighted accuracy score.

The bootstrap reflects sampling variation over the selected, overlap-screened
300 image pairs. It does not capture judge error, generation variation, unknown
patient dependence, or performance on all 858 test images.

## Calibration, consistency and audit

Before test calls on each project, check five synthetic cases with known
negation, synonym, omission, unsupported-detail and duplicate-fact behavior.
Stop that project if these fail; do not tune the system using test results.
Validate every JSON response's provenance, coverage and exact evidence quotes.
Save raw requests, responses, usage and errors. Never silently discard a case.

Preselect ten image pairs for an order-reversal repeat, and twelve for a blinded
audit using seed 20261221. The repeat is model consistency, not human agreement.
An assistant's spot check is also AI review and must be identified accordingly.
A separately supplied human-review template remains pending until a person
actually reviews it. Do not label AI review as clinical or independent human
validation. Preserve original judgments if any audit disagreements are found.

## Quota and preservation

Two independent project workers are ordinary Python threads, not agents. Each
request judges ten images and their twenty descriptions. Use 15 main requests per
project, one synthetic calibration request per project and two repeat requests
on project 2 (five image pairs each). Keep a minimum 15.1 seconds between starts, reserve 100,000 input
tokens per request under a rolling 200,000-token budget, and cap all attempts at
19 for project 1 and 20 for project 2. One earlier synthetic probe on this model
used project 1, so that project's total is capped at 20. Existing project-wide usage outside this
runner is not exposed. Stop on quota errors rather than switch credentials.
Only explicit HTTP 500/503 failures may be archived and retried, within the same
fixed project budget. Never retry an ambiguous timeout automatically.

Preserve collection artifacts, raw judgments, scores, scripts and protocol with
checksums and a verified backup. Exclude credentials and keep generated data out
of Git. No new generations, model changes, test-driven retrieval tuning, agents,
commits or pushes are part of this work.

## Judge validation revision

The initial judge passed three synthetic checks but stopped after six and four
image pairs respectively: subsequent batches labeled visual details supported
with empty Q/A evidence. Five project-1 and four project-2 requests were made.
No aggregate test comparison was calculated. That initial run, raw responses,
source snapshots and protocol are preserved separately and in a verified ZIP.

Version 2 adds explicit no-image/incomplete-annotation examples, constrains
supported/contradicted claim schemas to require provenance, and expands
calibration to five cases. The generator, descriptions, Q/A, sample, metric
formulas and A/B order are unchanged. All 300 image pairs are rejudged under
version 2; initial judgments are not mixed into the final scores. This is a
post-exposure repair of judge validity checks and must be disclosed. Project
budgets include headroom for the already-used initial requests; unknown external
usage remains subject to server-enforced quota. Do not describe this as a judge
protocol that was never revised after seeing any test descriptions.

Version 2 still failed: one calibration legitimately returned uncertain for a
partially supported compound claim, and the other project's first batch returned
an evidence quote with an intervening citation omitted. Its output also attached
some unrelated Q/A to claims. No complete pair set or aggregate comparison was
calculated. This second unscored run is preserved separately. It used one
project-1 and two project-2 lightweight-model requests.

Version 3 changes the judge to separately calibrated Gemini 3 Flash, uses low
thinking, accepts uncertain for partially supported calibration claims, and
normalizes citation markers only for locating evidence. It batches ten pairs
per main request to respect the 20-request daily allowance shown in the user's
free-tier dashboard. A prior five-case Gemini 3 Flash synthetic probe passed
the semantic and provenance checks. All 300 pairs are scored under version 3;
no earlier lightweight judgments are reused. This is still same-vendor AI
evaluation, not independent human validation. Two Gemini 3.8 Flash calibration
attempts were also preserved; they are not used as judgments.

Validator amendment 3.1 was made after the first three Flash batches and before
aggregate scoring. A quote absent from the description cannot justify a correct
or contradicted fact. Such judgments become uncertain, with the original label,
quote and reason preserved in the raw response and a validation-issue record.
An unlocatable generated claim is excluded from the claim-rate denominator and
reported separately because it cannot be established as a generated claim.
No missing evidence is invented. Case differences, whitespace and R-number
citations are ignored for locating spans; clinical words and negation are not
normalized. Ellipsis-joined or paraphrased quotes still cause abstention.
The prompt, model, requests, annotations and metric formulas are unchanged.
The original validator, plan and this amendment are preserved. All valid raw
Flash responses are processed uniformly, with no extra model call needed to
recover the stopped batches. The count of abstentions and excluded unlocated
claims must accompany the scores. These rules reduce unsupported certainty but
do not prove that the remaining judge labels are semantically correct.
If an already-uncertain judgment contains unlocatable evidence, its label stays
uncertain and that quote is cleared with the same audit trail. This clarification
does not promote any label or modify model requests.

Validator amendment 3.2, still before aggregate scoring, restores the fixed
one-unit-per-Q/A counting rule when the judge assigns a Q/A to multiple entries.
Take connected components of overlapping Q/A IDs. A compound component is
correct only if all its components are correct, contradicted if any component
has a supported contradiction, omitted only if all components are omitted,
and uncertain otherwise. Component judgments are retained. An unassessable
component excludes its shared compound unit identically in both descriptions.
An annotation the judge omitted is included as an uncertain unit for both
descriptions. Foreign annotation IDs are removed with an issue record, and
claims with foreign IDs become uncertain. No missing semantic judgment is
invented. These repairs and counts are disclosed, do not change prompts or
requests, and are applied to every saved raw response before scoring.
Exact repeated claim strings are deduplicated; inconsistent duplicate labels
become uncertain. Definite labels attached to unassessable facts and quoted
omissions also abstain. Previously derived judgments are preserved before
applying the amended validator. Raw response checksums are retained. These
structural repairs never turn an uncertain label into a confirmed fact.
Empty explanation strings receive an explicit missing-explanation marker in
derived records, with original labels/evidence unchanged and an issue record.
No reasoning is invented to fill the missing explanation.

Official API references checked for this implementation:

- https://ai.google.dev/gemini-api/docs/rate-limits
- https://firebase.google.com/docs/ai-logic/generate-structured-output
- https://ai.google.dev/gemini-api/docs/structured-output
