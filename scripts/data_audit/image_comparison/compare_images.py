"""Compare dataset images without changing the original Parquet files."""

from collections import Counter
from io import BytesIO
from pathlib import Path
import csv
import hashlib
import json

import imagehash
import numpy as np
from PIL import Image, ImageOps, PngImagePlugin
import pyarrow.parquet as pq
from skimage.metrics import structural_similarity


OUTPUT = Path(__file__).resolve().parents[3] / "data/inspection/image_comparison"
DATA = OUTPUT.parents[1] / 'pathvqa'
VERIFICATION = OUTPUT.parent / 'verification'
IMAGE_DIR = OUTPUT / 'images'


def open_rgb(content):
    with Image.open(BytesIO(content)) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def fingerprints(image):
    return str(imagehash.phash(image)), str(imagehash.dhash(image))


def distance(left, right):
    return (int(left, 16) ^ int(right, 16)).bit_count()


def scaled_ssim(left, right):
    size = (256, 256)
    a = np.asarray(left.resize(size, Image.Resampling.LANCZOS))
    b = np.asarray(right.resize(size, Image.Resampling.LANCZOS))
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def metrics(left_bytes, right_bytes, native_ssim=False):
    left = open_rgb(left_bytes)
    right = open_rgb(right_bytes)
    a, b = np.asarray(left), np.asarray(right)
    same_size = a.shape == b.shape
    pixel_equal = same_size and bool(np.array_equal(a, b))
    phash_a, dhash_a = fingerprints(left)
    phash_b, dhash_b = fingerprints(right)
    result = {
        'byte_equal': left_bytes == right_bytes,
        'sha256_equal': hashlib.sha256(left_bytes).digest() == hashlib.sha256(right_bytes).digest(),
        'left_size': list(left.size), 'right_size': list(right.size),
        'rgb_pixels_equal': pixel_equal,
        'different_rgb_values': int(np.count_nonzero(a != b)) if same_size else None,
        'maximum_rgb_difference': int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)))) if same_size else None,
        'phash_distance': distance(phash_a, phash_b),
        'dhash_distance': distance(dhash_a, dhash_b),
        'ssim_rgb_256': scaled_ssim(left, right),
    }
    if native_ssim:
        result['ssim_rgb_native'] = float(structural_similarity(a, b, channel_axis=2, data_range=255)) if same_size else None
    return result


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_controls(catalog):
    directory = OUTPUT / 'controls'
    directory.mkdir(exist_ok=True)
    source = catalog[0]
    original = (IMAGE_DIR / source['filename']).read_bytes()
    image = open_rgb(original)
    image.save(directory / 'same_pixels.png')
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text('audit_note', 'Metadata-only control; pixels unchanged.')
    image.save(directory / 'metadata_only.png', pnginfo=metadata)
    image.resize((image.width // 2, image.height // 2), Image.Resampling.LANCZOS).save(directory / 'half_size.png')
    image.save(directory / 'compressed.jpg', quality=40)
    x, y = max(1, image.width // 10), max(1, image.height // 10)
    image.crop((x, y, image.width - x, image.height - y)).save(directory / 'cropped.png')
    image.transpose(Image.Transpose.ROTATE_90).save(directory / 'rotated.png')
    different = catalog[next(i for i, item in enumerate(catalog) if item['first_split'] == 'test')]
    specs = [
        ('same_file', IMAGE_DIR / source['filename'], IMAGE_DIR / source['filename']),
        ('same_pixels_different_format', IMAGE_DIR / source['filename'], directory / 'same_pixels.png'),
        ('metadata_only_change', directory / 'same_pixels.png', directory / 'metadata_only.png'),
        ('resized_copy', IMAGE_DIR / source['filename'], directory / 'half_size.png'),
        ('jpeg_recompression', IMAGE_DIR / source['filename'], directory / 'compressed.jpg'),
        ('center_crop', IMAGE_DIR / source['filename'], directory / 'cropped.png'),
        ('rotation_90', IMAGE_DIR / source['filename'], directory / 'rotated.png'),
        ('different_real_image', IMAGE_DIR / source['filename'], IMAGE_DIR / different['filename']),
    ]
    results = []
    for name, left, right in specs:
        results.append({'control': name, 'left_file': str(left.relative_to(OUTPUT)),
                        'right_file': str(right.relative_to(OUTPUT)),
                        **metrics(left.read_bytes(), right.read_bytes(), native_ssim=True)})
    (OUTPUT / 'controls.json').write_text(json.dumps(results, indent=2) + '\n')
    return results


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with (VERIFICATION / 'duplicate_pairs.csv').open() as handle:
        duplicates = list(csv.DictReader(handle))
    conflicts = json.loads((VERIFICATION / 'conflicts.json').read_text())
    overlap = json.loads((VERIFICATION / 'overlap.json').read_text())
    pairs = []
    for item in duplicates:
        pairs.append({'kind': 'duplicate', 'question': item['question'],
                      'left': (item['first_file'], int(item['first_shard_row'])),
                      'right': (item['repeat_file'], int(item['repeat_shard_row']))})
    for item in conflicts:
        a, b = item['rows'][:2]
        pairs.append({'kind': 'label_conflict', 'question': item['question'],
                      'left': (a['file'], a['shard_row']), 'right': (b['file'], b['shard_row'])})
    for item in overlap:
        a = next(row for row in item['rows'] if row['split'] == 'train')
        b = next(row for row in item['rows'] if row['split'] == 'validation')
        pairs.append({'kind': 'split_overlap', 'question': 'Shared image across splits',
                      'left': (a['file'], a['shard_row']), 'right': (b['file'], b['shard_row'])})
    needed = {tuple(pair[side]) for pair in pairs for side in ('left', 'right')}
    row_bytes = {}
    catalog = {}
    pixel_identities = set()
    rows_seen = 0
    for split in ('train', 'validation', 'test'):
        offset = 0
        for path in sorted((DATA / 'data').glob(f'{split}-*.parquet')):
            parquet = pq.ParquetFile(path)
            row_number = 0
            for batch in parquet.iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    content = row['image']['bytes']
                    key = hashlib.sha256(content).hexdigest()
                    if key not in catalog:
                        image = open_rgb(content)
                        phash, dhash = fingerprints(image)
                        pixel_digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                        pixel_identities.add(pixel_digest)
                        filename = key + '.jpg'
                        (IMAGE_DIR / filename).write_bytes(content)
                        catalog[key] = {'sha256': key, 'filename': filename,
                                        'width': image.width, 'height': image.height,
                                        'phash': phash, 'dhash': dhash,
                                        'pixel_sha256': pixel_digest,
                                        'first_split': split, 'splits': [],
                                        'source_file': path.name, 'source_row': row_number,
                                        'first_split_row': offset + row_number}
                    if split not in catalog[key]['splits']:
                        catalog[key]['splits'].append(split)
                    if (path.name, row_number) in needed:
                        row_bytes[(path.name, row_number)] = content
                    row_number += 1
                    rows_seen += 1
            offset += row_number
        print(f'Fingerprinted {split}; {len(catalog):,} distinct files so far.', flush=True)
    items = list(catalog.values())
    (OUTPUT / 'catalog.json').write_text(json.dumps(items, indent=2) + '\n')

    pair_results = []
    ssim_cache = {}
    for number, pair in enumerate(pairs, start=1):
        left_bytes, right_bytes = row_bytes[pair['left']], row_bytes[pair['right']]
        a, b = open_rgb(left_bytes), open_rgb(right_bytes)
        array_a, array_b = np.asarray(a), np.asarray(b)
        same_shape = array_a.shape == array_b.shape
        hash_a = hashlib.sha256(left_bytes).hexdigest()
        hash_b = hashlib.sha256(right_bytes).hexdigest()
        image_pair = (hash_a, hash_b)
        if image_pair not in ssim_cache:
            ssim_cache[image_pair] = scaled_ssim(a, b)
        result = {
            'kind': pair['kind'], 'question': pair['question'],
            'left_file': pair['left'][0], 'left_row': pair['left'][1],
            'right_file': pair['right'][0], 'right_row': pair['right'][1],
            'left_sha256': hash_a, 'right_sha256': hash_b,
            'byte_equal': left_bytes == right_bytes,
            'rgb_pixels_equal': same_shape and bool(np.array_equal(array_a, array_b)),
            'different_rgb_values': int(np.count_nonzero(array_a != array_b)) if same_shape else None,
            'phash_distance': distance(catalog[hash_a]['phash'], catalog[hash_b]['phash']),
            'dhash_distance': distance(catalog[hash_a]['dhash'], catalog[hash_b]['dhash']),
            'ssim_rgb_256': ssim_cache[image_pair],
            'ssim_rgb_native': float(structural_similarity(array_a, array_b, channel_axis=2, data_range=255)) if pair['kind'] != 'duplicate' else None,
        }
        pair_results.append(result)
        if number % 500 == 0:
            print(f'Compared {number:,}/{len(pairs):,} flagged pairs.', flush=True)
    save_csv(OUTPUT / 'flagged_pairs.csv', pair_results)
    del row_bytes

    candidates = []
    cross_pairs = 0
    for i, left in enumerate(items):
        for right in items[i + 1:]:
            if not any(a != b for a in left['splits'] for b in right['splits']):
                continue
            cross_pairs += 1
            p = distance(left['phash'], right['phash'])
            d = distance(left['dhash'], right['dhash'])
            if p <= 4 or d <= 4:
                a = open_rgb((IMAGE_DIR / left['filename']).read_bytes())
                b = open_rgb((IMAGE_DIR / right['filename']).read_bytes())
                candidates.append({'left_sha256': left['sha256'], 'right_sha256': right['sha256'],
                                   'left_splits': ','.join(left['splits']), 'right_splits': ','.join(right['splits']),
                                   'phash_distance': p, 'dhash_distance': d,
                                   'ssim_rgb_256': scaled_ssim(a, b),
                                   'rgb_pixels_equal': a.size == b.size and bool(np.array_equal(np.asarray(a), np.asarray(b))),
                                   'same_dimensions': a.size == b.size,
                                   'status': 'candidate_only'})
    if candidates:
        save_csv(OUTPUT / 'perceptual_candidates.csv', candidates)
    controls = prepare_controls(items)
    summary = {
        'rows_read': rows_seen, 'distinct_jpeg_files': len(items),
        'distinct_decoded_rgb_images': len(pixel_identities),
        'flagged_pair_counts': dict(Counter(r['kind'] for r in pair_results)),
        'all_flagged_pairs_byte_equal': all(r['byte_equal'] for r in pair_results),
        'all_flagged_pairs_rgb_equal': all(r['rgb_pixels_equal'] for r in pair_results),
        'maximum_flagged_phash_distance': max(r['phash_distance'] for r in pair_results),
        'maximum_flagged_dhash_distance': max(r['dhash_distance'] for r in pair_results),
        'minimum_flagged_ssim_rgb_256': min(r['ssim_rgb_256'] for r in pair_results),
        'native_ssim_conflicts_and_overlap': [r['ssim_rgb_native'] for r in pair_results if r['ssim_rgb_native'] is not None],
        'distinct_image_pair_ssim_calculations': len(ssim_cache),
        'cross_split_distinct_file_pairs_screened': cross_pairs,
        'perceptual_candidates': len(candidates),
        'control_count': len(controls),
        'notes': ['Pixel comparisons use native dimensions after EXIF orientation and RGB conversion.',
                  'SSIM RGB 256 uses identical Lanczos resizing to 256 by 256; native RGB SSIM is also computed for every label conflict and the overlap.',
                  'Perceptual candidates use 64-bit pHash or dHash distance at most 4. This is a screening rule, not an identity threshold.',
                  'Exact-byte duplicate rows retain separate original byte inputs for pixel comparison. SSIM is cached only when the underlying file pair repeats.',
                  'No rows were removed or relabeled.'],
    }
    (OUTPUT / 'pixel_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
