"""Check local landmark correspondence in the existing overlap candidates."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import csv
import json
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity


ROOT = Path(__file__).resolve().parents[3] / "data/inspection/image_comparison"
OUTPUT = ROOT / 'final_review'
FEATURES = OUTPUT / 'features'


def gray_image(key, mirror=False):
    with Image.open(ROOT / 'images' / f'{key}.jpg') as original:
        image = ImageOps.exif_transpose(original).convert('RGB')
        image.thumbnail((640, 640), Image.Resampling.LANCZOS)
        array = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    return cv2.flip(array, 1) if mirror else array


def prepare_features(key):
    path = FEATURES / f'{key}.npz'
    if path.exists():
        return
    sift = cv2.SIFT_create(nfeatures=1000, contrastThreshold=0.025)
    contents = {}
    for mirror in (False, True):
        gray = gray_image(key, mirror)
        points, descriptors = sift.detectAndCompute(gray, None)
        suffix = 'mirrored' if mirror else 'original'
        contents[f'{suffix}_points'] = np.array([p.pt for p in points], dtype=np.float32).reshape(-1, 2)
        contents[f'{suffix}_descriptors'] = descriptors if descriptors is not None else np.empty((0, 128), dtype=np.float32)
        contents[f'{suffix}_shape'] = np.array(gray.shape)
    np.savez_compressed(path, **contents)


@lru_cache(maxsize=256)
def features(key):
    with np.load(FEATURES / f'{key}.npz') as data:
        return {name: data[name] for name in data.files}


def coverage(points, shape):
    if len(points) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(points)) / (shape[0] * shape[1]))


def compare(left_key, right_key, mirror):
    left, right = features(left_key), features(right_key)
    suffix = 'mirrored' if mirror else 'original'
    a, b = left['original_descriptors'], right[f'{suffix}_descriptors']
    result = {'mirrored_right': mirror, 'ratio_matches': 0, 'inliers': 0,
              'inlier_fraction': 0.0, 'left_inlier_coverage': 0.0,
              'right_inlier_coverage': 0.0, 'overlap_fraction_of_left': 0.0,
              'aligned_gray_ssim': None, 'aligned_gray_correlation': None,
              'median_reprojection_error': None, 'homography': None}
    if len(a) < 2 or len(b) < 2:
        return result
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(b, a, k=2)
    good = [m for m, n in matches if m.distance < 0.70 * n.distance]
    # Each landmark may contribute once to avoid inflating support at repeated structures.
    used_left, used_right, unique = set(), set(), []
    for match in sorted(good, key=lambda m: m.distance):
        if match.trainIdx not in used_left and match.queryIdx not in used_right:
            used_left.add(match.trainIdx)
            used_right.add(match.queryIdx)
            unique.append(match)
    good = unique
    result['ratio_matches'] = len(good)
    if len(good) < 6:
        return result
    src = np.float32([right[f'{suffix}_points'][m.queryIdx] for m in good])
    dst = np.float32([left['original_points'][m.trainIdx] for m in good])
    cv2.setRNGSeed(0)
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, maxIters=3000, confidence=0.999)
    if matrix is None or mask is None or not np.all(np.isfinite(matrix)):
        return result
    keep = mask.ravel().astype(bool)
    count = int(keep.sum())
    result.update({'inliers': count, 'inlier_fraction': count / len(good),
                   'left_inlier_coverage': coverage(dst[keep], left['original_shape']),
                   'right_inlier_coverage': coverage(src[keep], right[f'{suffix}_shape'])})
    if count < 8:
        return result
    projected = cv2.perspectiveTransform(src[keep, None, :], matrix)[:, 0, :]
    error = np.linalg.norm(projected - dst[keep], axis=1)
    result['median_reprojection_error'] = float(np.median(error))
    result['homography'] = matrix.tolist()
    # Very small landmark regions and degenerate models are not reliable image-wide alignments.
    if min(result['left_inlier_coverage'], result['right_inlier_coverage']) < .015:
        return result
    a_gray, b_gray = gray_image(left_key), gray_image(right_key, mirror)
    height, width = a_gray.shape
    warped = cv2.warpPerspective(b_gray, matrix, (width, height))
    mask = cv2.warpPerspective(np.full(b_gray.shape, 255, dtype=np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((9, 9), dtype=np.uint8)) > 0
    result['overlap_fraction_of_left'] = float(mask.mean())
    if mask.sum() < 100:
        return result
    _, ssim_map = structural_similarity(a_gray, warped, data_range=255, full=True)
    result['aligned_gray_ssim'] = float(ssim_map[mask].mean())
    av, bv = a_gray[mask].astype(float), warped[mask].astype(float)
    if av.std() > 0 and bv.std() > 0:
        result['aligned_gray_correlation'] = float(np.corrcoef(av, bv)[0, 1])
    return result


def save_csv(name, rows):
    with (OUTPUT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    started = time.perf_counter()
    FEATURES.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with (ROOT / 'combined_candidates.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    keys = sorted({row[side] for row in rows for side in ('left_sha256', 'right_sha256')})
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(prepare_features, keys), 1):
            if i % 250 == 0 or i == len(keys):
                print(f'Local features: {i}/{len(keys)} images', flush=True)
    output = []
    for i, row in enumerate(rows, 1):
        choices = [compare(row['left_sha256'], row['right_sha256'], mirror) for mirror in (False, True)]
        best = max(choices, key=lambda r: (r['inliers'], r['left_inlier_coverage'], r['aligned_gray_correlation'] or -1))
        strong = (best['inliers'] >= 15 and best['inlier_fraction'] >= .30
                  and min(best['left_inlier_coverage'], best['right_inlier_coverage']) >= .06
                  and (best['aligned_gray_correlation'] or -1) >= .70
                  and best['overlap_fraction_of_left'] >= .15)
        review_id = row['review_id'] or f'L{i:04d}'
        output.append({**row, 'review_id': review_id, **best,
                       'strong_geometric_support': strong,
                       'geometric_status': 'candidate_with_corresponding_landmarks' if strong else 'no_strong_correspondence_established'})
        if i % 100 == 0 or i == len(rows):
            save_csv('landmark_checks.csv', output)
            print(f'Landmark checks: {i}/{len(rows)} pairs; strong support: {sum(r["strong_geometric_support"] for r in output)}', flush=True)
    summary = {'candidate_pairs_checked': len(output), 'unique_images': len(keys),
               'opencv_version': cv2.__version__, 'max_image_side': 640,
               'sift_max_features': 1000, 'lowe_ratio': .70,
               'homography_ransac_threshold_pixels': 3.0,
               'strong_support_count': sum(r['strong_geometric_support'] for r in output),
               'elapsed_seconds': round(time.perf_counter() - started, 2),
               'interpretation': 'Geometric checks add local correspondence evidence. A failed match does not prove different source pictures. No automatic deletion or split changes.'}
    (OUTPUT / 'landmark_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
