"""Add comparison metrics and review materials for cross-split candidates."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import csv
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from skimage.metrics import structural_similarity


ROOT = Path(__file__).resolve().parents[3] / "data/inspection/image_comparison"


def pair_key(row):
    return tuple(sorted((row['left_sha256'], row['right_sha256'])))


@lru_cache(maxsize=512)
def pixels(key):
    with Image.open(ROOT / 'images' / f'{key}.jpg') as image:
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB').resize(
            (256, 256), Image.Resampling.LANCZOS))


def save_csv(filename, rows):
    with (ROOT / filename).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sheets(rows, prefix):
    font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 15)
    small = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 13)
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        page = Image.new('RGB', (1100, 50 + 240 * len(batch)), 'white')
        draw = ImageDraw.Draw(page)
        draw.text((20, 10), 'CLIP-only candidates. Similarity does not establish identity.', fill='black', font=font)
        for j, row in enumerate(batch):
            y = 50 + 240 * j
            draw.rectangle((8, y, 1090, y + 232), outline='#bcc8da')
            draw.text((20, y + 6), f"{row['review_id']} CLIP {row['clip_cosine']:.4f}  pHash {row['phash_distance']} dHash {row['dhash_distance']} SSIM {row['ssim_rgb_256']:.4f}", fill='black', font=font)
            for side, x in [('left', 20), ('right', 565)]:
                key = row[f'{side}_sha256']
                with Image.open(ROOT / 'images' / f'{key}.jpg') as original:
                    image = ImageOps.exif_transpose(original).convert('RGB')
                    image.thumbnail((510, 180), Image.Resampling.LANCZOS)
                    page.paste(image, (x + (510 - image.width) // 2, y + 30))
                draw.text((x, y + 213), f"{row[f'{side}_splits']} {key[:12]}", fill='black', font=small)
        page.save(ROOT / 'review_sheets' / f'{prefix}_{start // 8 + 1:02d}.png')


def main():
    catalog = json.loads((ROOT / 'catalog.json').read_text())
    by_hash = {row['sha256']: row for row in catalog}
    index = {row['sha256']: i for i, row in enumerate(catalog)}
    features = np.load(ROOT / 'catalog_embeddings.npy')
    perceptual = json.loads((ROOT / 'perceptual_review_order.json').read_text())
    perceptual_ids = {pair_key(row): row['review_id'] for row in perceptual}
    rejected = {'P13', 'P21', 'P39', 'P47', 'P56'}
    with (ROOT / 'embedding_candidates.csv').open() as handle:
        selected = {pair_key(row): row for row in csv.DictReader(handle)}
    for row in perceptual:
        selected.setdefault(pair_key(row), row)
    rows = []
    for n, (key, item) in enumerate(selected.items(), 1):
        left, right = (by_hash[sha] for sha in key)
        phash = (int(left['phash'], 16) ^ int(right['phash'], 16)).bit_count()
        dhash = (int(left['dhash'], 16) ^ int(right['dhash'], 16)).bit_count()
        similarity = float(features[index[key[0]]] @ features[index[key[1]]])
        review_id = perceptual_ids.get(key, '')
        assessment = 'not_visually_reviewed'
        if review_id:
            assessment = 'clearly_different_pictures' if review_id in rejected else 'visually_consistent_with_altered_copy'
        rows.append({
            'left_sha256': key[0], 'right_sha256': key[1],
            'left_splits': ','.join(left['splits']), 'right_splits': ','.join(right['splits']),
            'left_source_file': left['source_file'], 'left_source_row': left['source_row'],
            'right_source_file': right['source_file'], 'right_source_row': right['source_row'],
            'phash_distance': phash, 'dhash_distance': dhash,
            'ssim_rgb_256': float(structural_similarity(pixels(key[0]), pixels(key[1]), channel_axis=2, data_range=255)),
            'clip_cosine': similarity, 'perceptual_screen': bool(review_id),
            'clip_ge_0_98': similarity >= .98, 'review_id': review_id,
            'visual_assessment': assessment,
        })
        if n % 500 == 0:
            print(f'Combined candidate metrics: {n}/{len(selected)}', flush=True)
    rows.sort(key=lambda row: row['clip_cosine'], reverse=True)
    extra = [row for row in rows if row['clip_ge_0_98'] and not row['perceptual_screen']]
    for i, row in enumerate(extra, 1):
        row['review_id'] = f'E{i:03d}'
    save_csv('combined_candidates.csv', rows)
    save_csv('perceptual_visual_review.csv', [row for row in rows if row['perceptual_screen']])
    (ROOT / 'clip_additional_review_order.json').write_text(json.dumps(extra, indent=2) + '\n')
    sheets(extra[:24], 'clip_additional')
    counts = Counter()
    for row in rows:
        if row['visual_assessment'] == 'visually_consistent_with_altered_copy':
            counts['/'.join(sorted((row['left_splits'], row['right_splits'])))] += 1
    summary = {
        'combined_candidates': len(rows),
        'perceptual_candidates_visually_reviewed': 56,
        'visually_consistent_with_altered_copy': 51,
        'clearly_different_perceptual_candidates': 5,
        'apparent_altered_copies_by_split_pair': dict(counts),
        'clip_candidates_ge_0_98': sum(row['clip_ge_0_98'] for row in rows),
        'clip_ge_0_98_not_in_perceptual_screen': len(extra),
        'scope': 'Near-copy screening covers cross-split pairs, not an exhaustive within-split near-copy audit.',
        'interpretation': 'Visual assessments describe corresponding picture content, not patient or specimen identity. No removal or relabeling is authorized by these similarity scores.',
    }
    (ROOT / 'candidate_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
