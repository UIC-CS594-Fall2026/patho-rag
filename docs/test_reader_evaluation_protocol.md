# AI answer extraction on the fixed 300-image test sample

The user accepts the documented reader limitations and authorizes this run.
Reuse the 600 saved descriptions without generating new descriptions or
changing the frozen retrieval system. Use Gemini 3.5 Flash-Lite and the exact
reader prompt, schema and settings from the validation pilot. No prompt tuning
or score-based sample selection is performed.

Send one description and all its original questions per request. Keep gold
answers, images and original reference notes local. Questions may themselves
contain diagnostic terms; the prompt forbids using their wording as evidence.
Both descriptions for an image use the same project. Assign 226 image pairs
to GEMINI_API_KEY and 74 to GEMINI_API_KEY_2 using a fixed shuffle independent
of outcomes. Four synthetic requests on the first project and two on the second
bring the totals to exactly 456 and 150. The first project checks explicit,
blank and tentative descriptions and repeats the explicit check. The second
checks explicit and tentative descriptions. Calibration results are diagnostic,
not a new gate, because the user expressly accepts AI evaluation limitations.

Use at least 5.1 seconds between request starts on each project: at most 12
starts per rolling minute. Reject inputs larger than 15,000 encoded JSON bytes
and reserve 15,000 input tokens per call, at most 180,000 per rolling minute.
These are conservative scheduling settings relative to the supplied 15 RPM
and 250,000 input TPM limits; actual remaining provider quota is not exposed.
The request allocations are hard caps, including failed attempts. Do not switch
projects after errors or retry ambiguous calls. Explicit HTTP 500/503 errors
are archived and retried on the same project, with waits of 60, 120, 240 and
480 seconds and at most five total attempts for an individual request. Each
retry still consumes the project's original allocation. Stop on quota,
connection, model-version or incomplete-answer errors; preserve completed work
and let the other project finish. If retries exhaust a project's allocation,
pause without exceeding it or scoring an incomplete test sample.

Require STOP completion, the expected model, and exactly one structurally valid
answer per question. Preserve raw answers and literal quote-check warnings.
Do not repair a tissue name into a yes/no answer, silently drop a result or
upgrade a tentative claim. Known semantic errors are accepted limitations,
not proof of accuracy. Malformed binary answers score zero and are counted.

Only after all 600 main responses are complete, calculate normalized yes/no
accuracy, open-answer exact match, multiset word-overlap F1, overall exact
match/F1 and the unknown rate. Unknown answers score zero. Aggregate over
questions; repeated annotations remain separate benchmark rows. Normalize
Unicode, case, punctuation and English articles as in the fixed pilot scorer.
Generic questions, answer length, synonyms, tentative statements, annotation
noise and shared generator/reader model can affect results. These scores measure
AI-extracted question-answer usefulness, not clinical accuracy.

Save requests, responses, provenance, diagnostic warnings, source snapshots and
per-project attempt ledgers. Verify source hashes before preparing and after
completion. Create a verified backup whether the run completes or stops.
No agents, commits, pushes or changes to earlier results are included.

## Initial connection failure

The first diagnostic request on each project failed locally with connection
refused and no saved Gemini response. No test description requests started.
Keep these two attempts in the ledger and mark these diagnostic checks failed;
do not retry them. On resume, run the remaining four diagnostic checks and
600 main requests within the original 456/150 attempt caps. A failed diagnostic
does not authorize ignoring an incomplete main response. The initial code,
plan and error records are preserved before this operational clarification.

## Resume after temporary server errors

The user authorized restarting after each project stopped on HTTP 503. Before
changing recovery logic, preserve the original code, protocol, plan, errors and
hashes of all saved calls. Reuse every valid completed response without an API
call. Recover a saved complete raw response locally if its parsed result was
not written before interruption. Retry only explicitly rejected server requests
with their identical prepared payloads; retain their failures and cooldowns.
No generated descriptions, questions, model settings, assignments or scoring
rules change. The 456/150 attempt caps remain in effect, so retries can leave
the sample incomplete until additional request capacity is authorized.
