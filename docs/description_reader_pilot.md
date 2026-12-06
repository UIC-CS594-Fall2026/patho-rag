# Validation description-reader pilot

This report preserves the pilot's findings and original stop decision. The
user later accepted the documented AI-extraction limitations and authorized
the separate test-reader study. See [test evaluation status](test_evaluation_status.md)
for that later decision and its incomplete status.

The reader did not pass this pilot. Do not expand it to the 300-image test
sample or treat its answers as a replacement for the earlier provisional
evaluation. No formal image-only versus RAG comparison was calculated.

## Scope and completion

Ten seeded images from the existing 50-image validation study were selected.
The plan reused their 20 saved descriptions and added ten blank-description
controls. Gemini 3.5 Flash-Lite received one description and its original
questions per request, without gold-answer fields or images. It was asked to
quote evidence, preserve uncertainty and abstain when information was missing.

Both projects passed the three synthetic calibration descriptions. The first
synthetic fixture was clarified to accept both `lung` and `lung tissue` before
any real validation descriptions were read. The initial fixture and results
are preserved. This did not change the prompt or benchmark scoring.

Only 27 of 30 main requests completed. Five explicit HTTP 503 high-demand
responses, plus two earlier interrupted attempts without saved responses,
consumed the retry allowance. Both projects reached the fixed 20-attempt cap.
All failures and completed responses were retained. Missing requests are
case 32 blank, case 8 blank and case 34 image-only. No requests were transferred
to another project to complete the run.

| Saved condition | Responses | Q/A records | Answered | Unknown |
| --- | ---: | ---: | ---: | ---: |
| Image-only descriptions | 9 | 68 | 21 | 47 |
| RAG descriptions | 10 | 75 | 28 | 47 |
| Blank controls | 8 | 60 | 0 | 60 |

The denominators differ because the pilot is incomplete. These counts do not
show that one description method is better. All saved main responses passed
the literal JSON, ID and quoted-span checks, which do not establish entailment.
Every completed blank-control answer was unknown.

## Direct text inspection

AI-assisted inspection covered all 49 non-unknown main answers and their full
source descriptions. It is not independent human or pathology-expert review.
Five answers had clear reader problems, two required further interpretation of
tentative organ statements, and 42 had no additional clear local evidence
problem identified. This does not establish those 42 answers as medically
correct. Abstentions were not exhaustively audited; one clear omission was
also found.

| Case and condition | Reader behavior | Problem |
| --- | --- | --- |
| 8, RAG, Q1 | Answers a cause question with `skeletal muscle atrophy` | The description offers atrophy only as a possibility and gives no cause. |
| 26, RAG, Q8 | Copies `granulomatous lesion` | Drops the alternative in `a small vascular structure or granulomatous lesion`. |
| 11, image-only, Q8 | Returns `hepatic tissue` to a yes/no question | Wrong answer form; the quoted tissue identity is also tentative. |
| 46, image-only, Q8 | Returns `liver` to a yes/no question | Wrong answer form despite an explicit liver statement. |
| 11, RAG, Q2 | Answers `yes` for primary biliary cirrhosis | Turns a tentative differential into a confirmed diagnosis. This answer would match the gold label and receive undeserved credit. |
| 21, RAG, Q4 | Returns unknown for cardiovascular presence | The full description explicitly mentions cardiovascular system features. |

Case 11 RAG Q5 and Q8 also return yes from a statement that the architecture
"suggests a hepatobiliary or liver biopsy." These are marked for uncertainty
review rather than assigned corrected labels.

The local validator checks whether an answer and quote occur in the source.
It did not enforce binary answer form from question wording, and literal span
matching cannot catch lost uncertainty or an irrelevant answer to a cause
question. No outputs were repaired and the prompt was not retuned.

There is a separate measurement limitation: repeated generic questions such as
`what is present?` can have several different gold targets for the same image.
A reader cannot know which target an unqualified question intends. Copying a
supported structure may score zero against a different target. Conversely,
copying a long correct span can reduce exact match or token F1. This protocol
therefore cannot directly measure complete description correctness, even with
a reliable reader.

## Decision and preservation

Stop here and discuss the evaluation scope. Completing the three missing calls
would not resolve the observed reader failures. No new image descriptions,
retrieval runs, test-reader calls or agents were used. The frozen system, all
100 source validation outputs, all 600 source test outputs and the prior test
score summary were verified unchanged.

Requests, responses, errors, ledgers, initial and revised synthetic fixtures,
code snapshots and the detailed inspection are saved under
`data/description_reader_pilot_10/`. The inspection is in
`reader_review/answers_review.json` and its counts in `reader_review/summary.json`.
The existing formal summary command deliberately remains blocked by missing
responses; there is no partial-results workaround or new model ranking.
