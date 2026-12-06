# Data preparation and historical audit source

These files were used during the original dataset inspection. They are copied
from the local `data/inspection/` workspace so the project source is included
in Git. Only source/output path definitions and creation of output directories
have been adjusted. The original scripts and all completed artifacts are kept
unchanged locally. Outputs still go under the ignored `data/inspection/` tree.

| Source | Purpose |
| --- | --- |
| `audit.py` | Inspect schemas, image modes, row counts and annotation patterns. |
| `verification/verify.py` | Recheck duplicates, binary conflicts and split overlap against original bytes. |
| `clean_dataset.py` | Keep first exact records and quarantine the 16 binary conflicts. |
| `image_comparison/compare_images.py` | Decode image pixels, calculate hashes/SSIM and extract original images. |
| `image_comparison/compare_embeddings.py` | Generate frozen CLIP features for additional similarity candidates. |
| `image_comparison/review_candidates.py` | Prepare comparison metrics and review sheets. |
| `image_comparison/make_report.py` | Produce historical comparison reports. |
| `image_comparison/finish_review.py` | Check local feature correspondence for overlap candidates. |
| `image_comparison/review_landmarks.py` | Render aligned landmark review materials. |
| `image_comparison/finalize_review.py` | Save the historical overlap decisions and related-image groups. |

## Cleaned dataset

The pinned upstream dataset is `flaviagiammarino/path-vqa`, revision
`1685832883334b5bb5beaf4e4b333fdeecaa4ad9`. Its original file list, sizes and
Parquet checksums are tracked in `configs/dataset_source.json`.

Place that revision's original Parquet shards under `data/pathvqa/data/` and
copy `configs/dataset_source.json` to `data/pathvqa/source.json`. On a fresh
workspace, the row-cleaning command is:

```bash
.venv/bin/python scripts/data_audit/clean_dataset.py
.venv/bin/python scripts/prepare_training_records.py
```

The cleaner verifies the 13 original shards, writes a separate cleaned copy,
and refuses to overwrite existing cleaned/build directories. It preserves
image bytes, retained Q/A wording, split membership and cross-split overlap.
It creates the manifest and source-row map used by the training pipeline.

## Historical image audit

The image-audit scripts reproduce a staged analysis and expect outputs from
earlier stages. They are not a one-command bootstrap or part of single-image
inference. Besides the main requirements, they import ImageHash, scikit-image
and OpenCV. Recorded image-audit versions include ImageHash 4.3.2 and
scikit-image 0.26.0. Review-sheet code uses the macOS Helvetica font path.
The CLIP comparison expects its original checkpoint under
`data/inspection/image_comparison/model/`.

Some final decisions are explicit reviewed case lists. Re-running feature
matching alone does not independently validate those judgments or establish
patient identity. Several report scripts overwrite their historical reports;
run them only in a separate fresh workspace, not over the preserved study.

The new source locations were syntax-checked and their path relocation checked
against the originals. The complete audit has not been rerun as part of
repository preparation. Installing the main dependencies alone does not
recreate the reviewed overlap manifests or cached model artifacts.
