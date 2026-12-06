"""Prepare side-by-side review sheets for landmark-supported and borderline pairs."""

from pathlib import Path
import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from finish_review import ROOT, OUTPUT, gray_image


def make_sheets(rows, prefix):
    folder = OUTPUT / 'sheets'
    folder.mkdir(exist_ok=True)
    font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 15)
    small = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 12)
    for start in range(0, len(rows), 6):
        batch = rows[start:start + 6]
        page = Image.new('RGB', (1440, 40 + 260 * len(batch)), 'white')
        draw = ImageDraw.Draw(page)
        draw.text((15, 10), 'Left original | Right original | Right aligned over left. Geometry is supporting evidence, not automatic removal.', font=font, fill='black')
        for i, row in enumerate(batch):
            y = 40 + i * 260
            draw.rectangle((5, y, 1434, y + 254), outline='#bfcbdd')
            corr = float(row['aligned_gray_correlation']) if row['aligned_gray_correlation'] else 0
            text = f"{row['review_id']} | inliers {row['inliers']} | cover L/R {float(row['left_inlier_coverage']):.2f}/{float(row['right_inlier_coverage']):.2f} | aligned correlation {corr:.3f}"
            draw.text((15, y + 6), text, font=font, fill='black')
            for side, x in [('left', 15), ('right', 495)]:
                with Image.open(ROOT / 'images' / f"{row[f'{side}_sha256']}.jpg") as original:
                    image = ImageOps.exif_transpose(original).convert('RGB')
                    image.thumbnail((450, 190), Image.Resampling.LANCZOS)
                    page.paste(image, (x + (450 - image.width) // 2, y + 30))
                draw.text((x, y + 226), f"{row[f'{side}_splits']} {row[f'{side}_sha256'][:12]}", font=small, fill='black')
            if row['homography']:
                a = gray_image(row['left_sha256'])
                b = gray_image(row['right_sha256'], row['mirrored_right'] == 'True')
                matrix = np.array(json.loads(row['homography']))
                height, width = a.shape
                warped = cv2.warpPerspective(b, matrix, (width, height))
                overlay = np.stack([a, warped, a], axis=-1)
                image = Image.fromarray(overlay)
                image.thumbnail((450, 190), Image.Resampling.LANCZOS)
                page.paste(image, (975 + (450 - image.width) // 2, y + 30))
                draw.text((975, y + 226), 'Aligned tissue is gray; mismatch is green/magenta', font=small, fill='black')
        page.save(folder / f'{prefix}_{start // 6 + 1:02d}.png')


def main():
    with (OUTPUT / 'landmark_checks.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    extra = [r for r in rows if r['strong_geometric_support'] == 'True' and r['review_id'].startswith('L')]
    borderline = [r for r in rows if r['strong_geometric_support'] != 'True' and int(r['inliers']) >= 12]
    make_sheets(extra, 'supported_extra')
    make_sheets(borderline, 'borderline')
    (OUTPUT / 'review_orders.json').write_text(json.dumps({'supported_extra': [r['review_id'] for r in extra], 'borderline': [r['review_id'] for r in borderline]}, indent=2) + '\n')
    print(f'Prepared {len(extra)} additional supported pairs and {len(borderline)} borderline pairs.')


if __name__ == '__main__':
    main()
