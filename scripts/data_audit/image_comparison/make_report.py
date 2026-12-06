"""Create a readable report and a local gallery from the audit results."""

from collections import Counter
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path
import base64
import csv
import json

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[3] / "data/inspection/image_comparison"


def read_csv(name):
    with (ROOT / name).open() as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=None)
def thumbnail(key):
    with Image.open(ROOT / 'images' / f'{key}.jpg') as original:
        image = ImageOps.exif_transpose(original).convert('RGB')
        image.thumbnail((600, 400), Image.Resampling.LANCZOS)
        content = BytesIO()
        image.save(content, format='JPEG', quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(content.getvalue()).decode()


def main():
    candidates = read_csv('combined_candidates.csv')
    orientation = {tuple(sorted((r['left_sha256'], r['right_sha256']))): r
                   for r in read_csv('orientation_candidates.csv')}
    clip_apparent = {'E001', 'E002', 'E003', 'E008', 'E009', 'E011', 'E012', 'E014'}
    clip_review = []
    for row in candidates:
        review_id = row['review_id']
        if review_id.startswith('E') and int(review_id[1:]) <= 24:
            row['visual_assessment'] = ('visually_consistent_with_altered_copy'
                                        if review_id in clip_apparent else 'visually_reviewed_unresolved')
            clip_review.append(row)
    with (ROOT / 'clip_sample_visual_review.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(clip_review)
    with (ROOT / 'combined_candidates.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)
    summary = json.loads((ROOT / 'candidate_summary.json').read_text())
    summary.update({
        'additional_clip_candidates_visually_examined': len(clip_review),
        'additional_clip_apparent_copies': len(clip_apparent),
        'additional_clip_unresolved': len(clip_review) - len(clip_apparent),
        'total_pairs_visually_examined': 56 + len(clip_review),
    })
    (ROOT / 'candidate_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    controls = json.loads((ROOT / 'controls_all_methods.json').read_text())
    embedding = json.loads((ROOT / 'embedding_summary.json').read_text())
    controls_table = '\n'.join(
        f"| {r['control']} | {r['byte_equal']} | {r['rgb_pixels_equal']} | {r['phash_distance']} / {r['dhash_distance']} | {r['ssim_rgb_256']:.4f} | {r['clip_cosine']:.4f} |"
        for r in controls)
    report = f'''# PathVQA image-comparison verification

## Main conclusion

The earlier exact-match findings are confirmed by all five requested methods. There are 2,797 redundant image/question/answer rows within the official splits, 16 image/question pairs with opposite yes/no answers (32 rows), and one exact image shared between training and validation (six rows in each split). These counts describe different things and should not be added as a number of bad images.

The broader search also finds apparent cross-split copies whose file bytes differ. Of 56 perceptual candidates examined side by side, 51 are visually consistent with altered copies of the same picture and five are clearly different pictures. This is visual evidence, separate from proof of exact file identity. The 51 pairs include 24 train/test, 19 train/validation, and eight validation/test pairs. They are pairs, not a newly established count of independent patients, specimens, or source photographs.

Therefore, the previous exact train/test-overlap result must not be interpreted as proof that test pictures are visually independent of training pictures. Removing only the one byte-identical train/validation image would not establish visual independence either.

## What was checked

- All 32,632 source rows across 13 original Parquet shards were read.
- All 4,288 distinct encoded JPEGs were decoded. There are also 4,288 distinct decoded RGB pixel arrays. No additional exact pixel duplicates with different file bytes were found.
- Every previously flagged pair was checked: 2,797 repeated rows, 16 label-conflict pairs, and one shared-image pair, totaling 2,814 pair checks.
- Pixel and embedding checks used separate original row inputs. CLIP independently encoded 5,628 original source-row locations involved in those pairs, as well as the 4,288-image catalog.
- Every distinct cross-split file pair was screened with perceptual hashes, 5,105,307 unordered pairs after deduplication. Near-copy screening was directed at split overlap; it was not an exhaustive within-split near-copy audit.
- The final SHA-256 and size checks still match all 13 downloaded source shards to their pinned upstream values. No source rows, answers, images, or splits were changed.

## Results for the 2,814 previously flagged pairs

| Method | Result | Meaning |
| --- | --- | --- |
| SHA-256 and direct original-byte comparison | All equal | The paired files really are identical; this is not a hash-only assumption. |
| Native-resolution RGB pixel comparison | All equal, zero differing RGB values | Decoding independently produces exactly the same picture. |
| 64-bit pHash and dHash | Both distances zero in every pair | The structural fingerprints agree. |
| RGB SSIM at 256 x 256 | 1.000000 for every pair | Structures agree under the stated common-size comparison. |
| Native-resolution RGB SSIM | 1.000000 for all 16 conflicts and the exact split overlap | Their equality does not depend on resizing. |
| Pretrained CLIP cosine similarity | {embedding['minimum_flagged_cosine']:.9f} to {embedding['maximum_flagged_cosine']:.9f} | Approximately 1.0 throughout. Tiny deviations, including values slightly above 1, are float32 numerical error. |

The largest difference in normalized CLIP feature components was {embedding['maximum_flagged_feature_difference']:.9g}. Exact native-pixel equality is the decisive check; embeddings are corroborating evidence, not a stronger identity test.

The label finding means exactly the same available input has both `yes` and `no` as target labels. This audit cannot determine which answer is medically correct. It does not treat ordinary multiple questions for one image, or all alternative open answers, as annotation errors.

## Controls: checking that the methods distinguish different meanings of same

These are deliberate transformations of one source image, saved separately from the original data. They test the comparison procedures; one example per transformation is not a general accuracy benchmark.

| Control | Same bytes | Same native RGB pixels | pHash / dHash distance | SSIM at 256 x 256 | CLIP cosine |
| --- | --- | --- | --- | --- | --- |
{controls_table}

Changing metadata or the lossless file format changes bytes while preserving pixels. Resizing or JPEG recompression changes pixels while preserving recognizable picture content. Cropping and rotation can defeat the initial perceptual threshold. This is why unequal bytes do not prove that two pictures look different.

## Broader cross-split search and visual review

The perceptual screen used pHash distance <= 4 OR dHash distance <= 4, with 64-bit hashes. This is a candidate-selection rule, not a validated medical-image duplicate threshold. All 56 selected pairs were examined side by side in the review sheets. P13, P21, P39, P47, and P56 are clearly different pictures. The other 51 have corresponding visual content consistent with altered copies, including changes in dimensions, color, contrast, borders, and compression. The exact editing history is unknown.

CLIP cosine was computed across the cross-split comparisons. The review list includes every pair with cosine >= 0.98, plus each validation/test query's nearest distinct training image and each test query's nearest distinct validation image. There are 2,585 selected embedding candidates, including 183 above 0.98. Of those 183, 33 overlap the perceptual screen and 150 are additional candidates. The union of both full candidate lists has 2,591 pairs. These are screening counts, not duplicate counts.

The highest-scoring 24 CLIP-only candidates, E001 to E024, were additionally examined. Eight are visually consistent with altered copies; 16 remain unresolved. This sample is not a random sample and must not be used to estimate a duplicate rate for the remaining candidates. For example, E002 shows corresponding picture content with a horizontal mirror; RGB SSIM improves from 0.2509 to 0.7433 after that flip at 256 x 256. E015 has cosine about 0.9863 but does not establish a copy on visual inspection. High semantic similarity alone does not prove shared photograph, patient, or specimen identity.

All 206 pairs in the union of the perceptual screen and CLIP >= 0.98 screen were also compared under eight rotations/reflections. Those SSIM results are retained as additional screening evidence. This limited transform search does not align arbitrary crops, translations, or different fields of view.

SSIM resizing can inflate scores for shared blank borders and can reduce scores for shifted or differently colored copies. Low SSIM therefore does not prove a different source picture. Neither a perceptual hash distance of zero nor CLIP similarity near one is proof of identity. The additional visual-copy assessments should be reviewed before building a conservative image-independent evaluation split.

## Model, parameters, and limitations

- Model: `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Pretrained weights were used unchanged with the published processor, no fine-tuning, evaluation mode, CPU float32, batch size 32, normalized projected vision features.
- This is a general vision-language encoder, not a pathology identity oracle. Its use here does not select the project's eventual embedding model or database design.
- Pixel comparison used EXIF orientation followed by RGB conversion at native resolution. All 4,288 images had orientation 1 or the default 1 when absent.
- SSIM used `skimage.metrics.structural_similarity`, RGB channels, `channel_axis=2`, `data_range=255`, default window settings. Standardized comparisons use Lanczos resizing to 256 x 256. Native SSIM was separately checked for all exact label conflicts and the exact overlap.
- Four JPEGs emitted `Truncated File Read` warnings while parsing EXIF/TIFF metadata. Their image pixels decoded successfully. These are metadata warnings, not demonstrated pixel corruption, and no images were excluded.
- Similarity screening is not an exhaustive guarantee against every crop, rotation, stain change, or another photograph of the same specimen. No patient identifiers are available to establish patient-independent splits.
- No cleaning was applied. Exact duplicate removal and ambiguous-label quarantine remain supported by the exact evidence. A visually independent split needs a separate review of near-copy groups before changing the official evaluation data.

## Evidence files

- [Interactive review gallery](review.html): all 206 high-priority pairs, per-pair source locations and visual-review status; also all 16 original yes/no conflicts.
- [All original flagged pairs and all five methods](flagged_all_methods.csv).
- [Perceptual visual review](perceptual_visual_review.csv) and [additional CLIP visual sample](clip_sample_visual_review.csv).
- [Combined candidate metrics](combined_candidates.csv) and [rotation/reflection checks](orientation_candidates.csv).
- [Controls](controls_all_methods.json), [model summary](embedding_summary.json), [package versions](versions.json), and [final source integrity checks](source_integrity_final.json).
- Audit utilities are local ignored files. Tracked repository files and the data README were not edited. No commit or push was made.

## Primary method documentation

- [ImageHash package documentation](https://pypi.org/project/ImageHash/): hashing algorithms and luminance-based fingerprints.
- [scikit-image structural similarity](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity): SSIM parameters and interpretation.
- [Official CLIP model card](https://huggingface.co/openai/clip-vit-base-patch32): model and limitations.
'''
    (ROOT / 'report.md').write_text(report)
    catalog = json.loads((ROOT / 'catalog.json').read_text())
    flags = read_csv('flagged_all_methods.csv')
    conflict_flags = {(r['left_file'], int(r['left_row'])): r for r in flags if r['kind'] == 'label_conflict'}
    conflicts = json.loads((ROOT.parent / 'verification' / 'conflicts.json').read_text())
    cards = []
    for conflict in conflicts:
        first = conflict['rows'][0]
        flag = conflict_flags[(first['file'], first['shard_row'])]
        key = flag['left_sha256']
        sources = ''.join(f"<li>{escape(r['split'])}, row {r['split_row']} (zero based): <b>{escape(r['answer'])}</b>; {escape(r['file'])}, shard row {r['shard_row']}</li>" for r in conflict['rows'])
        cards.append(f"<article class='conflict'><h3>{escape(conflict['question'])}</h3><img src='{thumbnail(key)}' alt='Image shared by opposite labels'><p>All five methods agree on image identity. Opposite yes/no answers; correct medical label not determined.</p><ul>{sources}</ul></article>")
    candidates_html = []
    priority = [r for r in candidates if r['perceptual_screen'] == 'True' or r['clip_ge_0_98'] == 'True']
    priority.sort(key=lambda r: (0 if r['review_id'].startswith('P') else 1, r['review_id']))
    for row in priority:
        key = tuple(sorted((row['left_sha256'], row['right_sha256'])))
        transform = orientation[key]
        review = row['visual_assessment'].replace('_', ' ')
        figures = []
        for side in ('left', 'right'):
            sha = row[f'{side}_sha256']
            source = f"{row[f'{side}_source_file']}, row {row[f'{side}_source_row']} (zero based)"
            figures.append(f"<figure><img loading='lazy' src='{thumbnail(sha)}' alt='{side} picture'><figcaption><b>{escape(row[f'{side}_splits'])}</b><br>{escape(source)}<br><code>{sha}</code></figcaption></figure>")
        search = escape(f"{row['review_id']} {review} {row['left_splits']} {row['right_splits']}")
        candidates_html.append(f"<article class='pair' data-search='{search}'><h3>{row['review_id']}: {escape(review)}</h3><p>pHash {row['phash_distance']}; dHash {row['dhash_distance']}; SSIM {float(row['ssim_rgb_256']):.4f}; CLIP {float(row['clip_cosine']):.4f}. All candidates here have different original bytes and pixels.</p><div class='pictures'>{''.join(figures)}</div><details><summary>Rotation/reflection screen</summary><p>Best transform of right: {escape(transform['best_dihedral_transform_of_right'])}; SSIM {float(transform['best_dihedral_ssim_rgb_256']):.4f}. This does not establish identity.</p></details></article>")
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PathVQA image verification</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#172033;background:#f6f8fc}}h1,h2,h3{{line-height:1.25}}article{{background:white;border:1px solid #cad3e2;border-radius:10px;padding:20px;margin:20px 0}}.pictures{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}figure{{margin:0;min-width:0}}img{{width:100%;height:340px;object-fit:contain;background:#f1f3f7}}figcaption{{font-size:13px;overflow-wrap:anywhere}}code{{font-size:11px}}.conflict img{{width:450px;max-width:100%;height:280px}}input{{padding:12px;width:90%;font:inherit}}.notice{{border-left:4px solid #d29216;padding:12px;background:#fff5d9}}@media(max-width:700px){{.pictures{{grid-template-columns:1fr}}img{{height:260px}}}}</style>
<h1>PathVQA image verification</h1><p>All 2,814 original flagged pairs agree under direct-byte, pixel, perceptual, SSIM and CLIP checks. No source data was changed.</p>
<p class="notice">Exact identity and visual similarity are separate findings. Of 56 perceptual candidates, 51 appear to be altered copies and 5 are clearly different. An additional 24 CLIP-only pairs were visually examined, with 8 apparent copies and 16 unresolved. The other CLIP-only candidates are unreviewed. Similarity thresholds never authorize automatic deletion.</p>
<p>This gallery contains all 206 high-priority cross-split pairs. Labels describe picture correspondence, not patient or specimen identity. Full metrics and limitations are in <a href="report.md">report.md</a>.</p>
<h2>Exact yes/no conflicts: 16 pairs</h2><details><summary>Show the 16 original conflicts and source rows</summary>{''.join(cards)}</details>
<h2>Cross-split visual candidates</h2><label>Filter by ID, split or review status <input id="filter" placeholder="Examples: P03, train, clearly different, unresolved"></label><p id="count"></p>{''.join(candidates_html)}
<script>const q=document.getElementById('filter'),cards=[...document.querySelectorAll('.pair')];function filter(){{let n=0;for(const c of cards){{const show=c.dataset.search.toLowerCase().includes(q.value.toLowerCase());c.hidden=!show;if(show)n++;}}document.getElementById('count').textContent=n+' candidate pairs shown';}}q.addEventListener('input',filter);filter();</script></html>'''
    (ROOT / 'review.html').write_text(html)
    print(f'Wrote report and gallery with {len(priority)} high-priority pairs and {len(conflicts)} exact label conflicts.')


if __name__ == '__main__':
    main()
