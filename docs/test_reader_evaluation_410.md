# Stopped test-reader evaluation: 410 responses

The user explicitly authorized scoring all 410 saved reader responses and cancelled the remaining 190. This is a separate stopped-study analysis, replacing the original 600-response requirement for this scope. No new API, generation or retrieval requests were made. The ten responses beyond the earlier cutoff of 400 are included under the later explicit 410-response instruction.

## Scope

All 410 responses are scored: 217 image-only descriptions and 193 RAG descriptions, covering 266 test images and 2,863 question-answer records. Both descriptions have completed reader responses for 144 images. Those 288 descriptions form the matched comparison. The other 122 images have only one completed condition; their scores are retained separately.

The matched subset has the same 1,017 question targets per condition: 570 binary and 447 open answers. The stopped sample is not a new uniform test sample. Assignment, ordering, server failures and stopping affect availability. It does not represent the full 300-image collection or all 858 test images without qualification.

## Metrics on the same 144 images

The reader is `gemini-3.5-flash-lite`. Python uses the unchanged pilot normalization: Unicode, case, punctuation and English articles. Binary accuracy uses exact match. Open-answer exact match requires identical normalized strings. Word-overlap F1 uses multiset tokens. Unknown answers score zero and remain in denominators. Means are over questions, not images.

| Metric | Image only | With retrieval |
| --- | ---: | ---: |
| Yes/no accuracy | 5.79% | 10.18% |
| Open-answer exact match | 0.22% | 0.67% |
| Open-answer word-overlap F1 | 2.75% | 3.76% |
| Overall exact match | 3.34% | 6.00% |
| Overall word-overlap F1 | 4.45% | 7.35% |
| Unknown-answer rate | 67.45% | 65.19% |

Image-only descriptions yield 33 correct binary answers and one exact open answer. RAG yields 58 correct binary answers and three exact open answers. RAG scores higher on the three requested measures in this matched subset. No statistical significance or clinical improvement is established by these point estimates.

The low absolute scores reflect frequent unknown answers and strict extraction/matching. A description need not answer every PathVQA question. An omitted finding is unknown, not automatically no. Long copied answers and synonyms can lose lexical credit. These figures do not mean the complementary percentage of descriptions is medically wrong.

## Descriptive metrics for all 410 completed responses

Image-only totals are 217 descriptions and 1,500 question rows. RAG totals are 193 descriptions and 1,363 question rows. These use different image cohorts, so this table is descriptive; the matched table above is the direct comparison.

| Metric | Image only | With retrieval |
| --- | ---: | ---: |
| Yes/no accuracy | 5.80% | 10.86% |
| Open-answer exact match | 0.15% | 0.66% |
| Open-answer word-overlap F1 | 2.85% | 3.69% |
| Overall exact match | 3.33% | 6.31% |
| Overall word-overlap F1 | 4.51% | 7.66% |
| Unknown-answer rate | 67.93% | 65.37% |

## Verification and limitations

Every selected response was checked for STOP completion, expected model, unique complete question IDs, prepared payload integrity and equality to the saved raw answers. Gold targets were independently rejoined from the cleaned test Parquet through the original-image row map. Reader inputs contain only one description and original question strings. All 600 original descriptions and the frozen system were verified unchanged.

Across all 410 responses, 19 binary outputs used non-binary answer forms. They are retained unchanged and receive no exact-match credit. Nine responses trigger literal evidence-validation warnings. Those raw answers are retained and scored under the accepted AI-output protocol; warnings are recorded rather than silently repaired or excluded. The warning count is not a semantic error rate.

The reader and generator share a model ID and provider. The pilot found lost uncertainty and semantic errors. These remain accepted limitations; source-quote matching does not establish entailment. Q/A is an incomplete reference for free descriptions, and repeated generic questions can have different intended targets. No independent human or pathology-expert validation is claimed. These metrics measure AI-extracted annotation agreement, not clinical accuracy.

## Reproduction and saved outputs

```bash
.venv/bin/python scripts/score_completed_reader.py
```

This offline command requires existing artifacts and exactly 410 completed main responses. It refuses active worker locks and existing scoring outputs. It never invokes a model API. The original 600-response runner and scorer are unchanged.

Local outputs are in `data/test_reader_evaluation_300/comparison_410/`: `scoring_plan.json`, per-question `answers.json` and `answers.csv`, `summary.json` and `verification.json`. Each score row marks its matched-comparison membership. The small export is [results/test_reader_evaluation_410.json](../results/test_reader_evaluation_410.json).

The offline suite passes 84 tests. New tests verify cohort separation, unknown denominators, duplicate rejection and paired target consistency. All 410 cached answers remain unchanged. The remaining 190 requests are cancelled.
