# Retrieval experiments and working decision

This report describes the validation retrieval-selection stage. Later frozen
generation and test studies are documented in
[test evaluation status](test_evaluation_status.md); historical references to
the untouched test split below describe this earlier experiment only.

## Scope

All six approaches used the same cleaned training index: 2,599 unique images with 17,971 original Q/A pairs. Retrieval ran for all 832 validation images, using images only. Validation answers were not supplied to the retrievers. Test images and answers were not evaluated. All encoder weights stayed frozen.

Each experiment saved its top 20 distinct original image IDs. The reviews considered the top five. All baselines, arrays, rankings and raw review records are preserved locally.

## Approaches

| Method | Representation and search |
| --- | --- |
| PLIP crop | Official resize and center crop, then image cosine search |
| PLIP padding | Whole image fitted into a padded square, then image cosine search |
| BiomedCLIP crop | Published evaluation crop, then image cosine search |
| PLIP + BiomedCLIP reranking | Retrieve 20 PLIP candidates, then reorder those same candidates by BiomedCLIP image cosine |
| PLIP global + local | One padded whole-image view and three local views |
| BiomedCLIP global + local | The same four-view geometry with BiomedCLIP |

Global/local variants search the full training index. They are not restricted to the PLIP top-20 candidate pool. The reranking variant is restricted to that pool.

## Models and view settings

| Encoder | Frozen model | Revision |
| --- | --- | --- |
| plip | `vinid/plip` | `67ade53ddd32195868f422585f72698ef5d15094` |
| biomedclip | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | `9f341de24bfb00180f1b847274256e9b65a3a32e` |

Each view produces a normalized 512-dimensional vector. Images are EXIF-oriented and converted to RGB before the global/local transforms. The original image files and Q/A text stay unchanged.

For global/local retrieval, the whole image is fitted inside 224 x 224 pixels with channel-mean padding. Each local crop is square, with side length equal to 75% of the shorter image dimension, rounded to an integer. The three crops sit at the start, middle and end of the longer axis, centered across the shorter axis. Square images use the horizontal axis. These windows are not detected figure panels. Each crop is resized to 224 x 224 pixels.

Qdrant keeps one point per original image, with named global and local vectors and one Q/A payload. The score combines global cosine and the average of three query-local scores. Each query-local score is its highest cosine against any of the reference image's three local vectors:

```text
score = 0.5 * global_cosine + 0.5 * mean(best_reference_local_cosine_for_each_query_crop)
```

There are 10,396 stored training vectors per global/local variant: four for each of 2,599 images. The two models use separate collections and vector spaces. Saved verification checks compare persisted vectors and payloads with the source arrays, and each query's Qdrant scores with NumPy calculations.

## Completed 40-query development review

This earlier review assessed the same 40 queries across all six approaches, with 200 top-five result positions per method and 659 unique pooled pairs. Labels came from one ChatGPT assessor using Q/A annotations. They are development proxies, not expert clinical ground truth or the later image-aware judgments.

| Approach | Strong matches / 200 | Partial or strong / 200 | Queries with a strong match / 40 |
| --- | ---: | ---: | ---: |
| PLIP crop | 15 | 60 | 11 |
| PLIP padding | 15 | 47 | 11 |
| BiomedCLIP crop | 20 | 69 | 15 |
| PLIP + BiomedCLIP reranking | 19 | 71 | 14 |
| PLIP global + local | 18 | 66 | 13 |
| BiomedCLIP global + local | 22 | 76 | 14 |

The [development CSV](../results/development_review_40.csv) includes explicit unknown-label completion bounds. These bounds are not confidence intervals. They address uncertain labels within the reviewed results, not assessor mistakes or clinical generalization.

## Stopped 3,008-pair image-aware review

The top-five union across all six approaches and 832 queries contains 13,397 distinct query/reference pairs, representing 24,960 result positions. The later review inspected both original images and their complete original Q/A. Five pairs were initially reviewed by the parent assistant; six cooperating agents reviewed another 3,003 pairs before the work was stopped because of credit usage.

Each pair was graded 2 (strong), 1 (partial), 0 (no supported useful relationship), or U (uncertain). A separate potentially misleading flag and brief visual/Q/A evidence were saved. U marks uncertainty in the assessment, not a confirmed dataset error.

The 3,008 saved pairs involve 810 validation images. No query has its entire top five assessed across all six approaches. Methods therefore have different reviewed result slots. The table below reports only the proportions among those reviewed slots; uncertain slots remain in the denominator.

| Approach | Reviewed slots / 4,160 | Strong share | Partial or strong share | Uncertain share |
| --- | ---: | ---: | ---: | ---: |
| PLIP crop | 962 | 12.6% | 39.1% | 3.0% |
| PLIP padding | 905 | 12.7% | 35.8% | 2.5% |
| BiomedCLIP crop | 946 | 13.2% | 48.8% | 2.1% |
| PLIP + BiomedCLIP reranking | 936 | 13.0% | 46.5% | 2.7% |
| PLIP global + local | 946 | 14.5% | 43.0% | 3.1% |
| BiomedCLIP global + local | 945 | 13.7% | 50.6% | 3.1% |

A shared pair can occur in several methods' results, so its saved judgment contributes to each method without requiring another review. This explains why the reviewed-slot counts add to more than 3,008. The [partial-review CSV](../results/retrieval_review_3008.csv) retains exact counts and fractions.

These proportions are not complete Precision@5, Success@5, recall, mAP or nDCG scores. The review stopped partway through unequal agent assignments, so the observed proportions should not be assumed to be unbiased full-validation estimates. Do not treat the 10,389 unreviewed pairs as irrelevant or uncertain labels.

All reviewers are AI assistants from the same model family; exact model revisions and inference settings are not exposed. No independent expert or human audit was completed. Eleven small blinded AI rechecks agreed on relevance labels, with three disagreements on the separate misleading flag. Three targeted uncertain cases were also rechecked. These are consistency checks, not clinical validation.

The two reviews use different query coverage and assessment procedures. Do not interpret changes between their percentages as improvements by a retriever. One exact image and other known visual overlaps exist between training and validation; absence of a known match does not establish patient independence.

## Working decision

Use **BiomedCLIP global + local** for the next stage, returning five distinct training images and their original Q/A pairs. Its related-or-strong share was 50.6% in the partial review, compared with 48.8% for BiomedCLIP crop. PLIP global + local had the highest strong share, 14.5%, compared with 13.7% for the selected approach. These small descriptive differences do not establish a definitive winner.

The choice preserves whole-image context and local views, uses embeddings that are already saved, and lets the project move on while retaining all six baselines. It does not prove that retrieval improves generated descriptions. The next stage is a small generation demonstration followed by a comparison with the same generator without retrieval, using a model and execution budget chosen before any batch generation.

## Running and inspecting the saved workflow

The [main README](../README.md) lists the original run sequence. The cleaned dataset, row map and manifest must already be available. Model cache directories expected by the comparisons are:

```text
data/models/huggingface/models--vinid--plip/snapshots/67ade53ddd32195868f422585f72698ef5d15094
data/models/huggingface/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/snapshots/9f341de24bfb00180f1b847274256e9b65a3a32e
```

The PLIP cache needs its processor configuration and pytorch_model.bin; the BiomedCLIP cache needs open_clip_config.json and open_clip_pytorch_model.bin. Use the exact revisions above. The sample script downloads PLIP; BiomedCLIP must be cached before running the comparisons. Completed output directories and collections are protected against overwrite.

The evaluation tools also depend on the saved offline annotation and overlap manifests from the local analysis. Those artifacts are not recreated by installing requirements or cloning the repository. The tracked CSVs and [source manifest](../results/manifest.json) allow the results summary to be read without those large local artifacts.

For the existing 40-query review, the retained commands are:

```bash
.venv/bin/python scripts/review_multiview.py prepare
.venv/bin/python scripts/review_multiview.py evaluate
```

For the separate full-validation protocol:

```bash
.venv/bin/python scripts/evaluate_full_validation.py prepare
.venv/bin/python scripts/evaluate_full_validation.py evaluate
```

Preparation creates a review pool, not relevance labels. Scoring requires every required pair to have an explicit valid assessment and refuses partial sets. The conversational review remains separate and stopped. None of these commands automatically invokes a model judge or launches review agents. The unused API-judge prototype was preserved locally outside the committed workflow.

Local artifacts remain under these paths; they are not included in Git:

- `data/plip_sample/`: the 128-image functional sample and eight validation queries.
- `data/plip_full/`: full PLIP training index arrays and validation rankings.
- `data/retrieval_comparison/`: the four baseline comparisons.
- `data/multiview_comparison/`: global/local arrays, rankings, settings and the 40-query review.
- `data/full_validation_evaluation/conversation_review/`: all 3,008 image-aware reviews, stopped progress and partial-review summary.
- `data/experiment_archive/`: verified backups and the unused API-judge prototype.
