"""Use pretrained CLIP for an image-comparison audit, without training it."""

from collections import defaultdict
from io import BytesIO
from pathlib import Path
import csv
import json
import time

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq
import torch
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection


OUTPUT = Path(__file__).resolve().parents[3] / "data/inspection/image_comparison"
DATA = OUTPUT.parents[1] / 'pathvqa' / 'data'
BATCH_SIZE = 32


def rgb(content):
    with Image.open(BytesIO(content)) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def encode(images, model, processor):
    inputs = processor(images=images, return_tensors='pt')
    with torch.inference_mode():
        features = model(**inputs).image_embeds
        features = torch.nn.functional.normalize(features, dim=-1)
    return features.cpu().numpy().astype(np.float32)


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    started = time.perf_counter()
    torch.set_num_threads(4)
    model = CLIPVisionModelWithProjection.from_pretrained(OUTPUT / 'model', local_files_only=True).eval()
    processor = CLIPImageProcessor.from_pretrained(OUTPUT / 'model', local_files_only=True)
    catalog = json.loads((OUTPUT / 'catalog.json').read_text())
    features = []
    for start in range(0, len(catalog), BATCH_SIZE):
        batch = catalog[start:start + BATCH_SIZE]
        images = [rgb((OUTPUT / 'images' / item['filename']).read_bytes()) for item in batch]
        features.append(encode(images, model, processor))
        if start % 512 == 0 or start + BATCH_SIZE >= len(catalog):
            print(f'CLIP catalog: {min(start + BATCH_SIZE, len(catalog)):,}/{len(catalog):,}', flush=True)
    features = np.concatenate(features)
    np.save(OUTPUT / 'catalog_embeddings.npy', features)

    with (OUTPUT / 'flagged_pairs.csv').open() as handle:
        pairs = list(csv.DictReader(handle))
    needed = defaultdict(set)
    for pair in pairs:
        needed[pair['left_file']].add(int(pair['left_row']))
        needed[pair['right_file']].add(int(pair['right_row']))
    row_features = {}
    total_rows = sum(len(rows) for rows in needed.values())
    for filename, wanted in sorted(needed.items()):
        parquet = pq.ParquetFile(DATA / filename)
        row_index = 0
        pending_images, pending_locations = [], []
        for batch in parquet.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                if row_index in wanted:
                    pending_images.append(rgb(row['image']['bytes']))
                    pending_locations.append((filename, row_index))
                    if len(pending_images) == BATCH_SIZE:
                        batch_features = encode(pending_images, model, processor)
                        row_features.update(zip(pending_locations, batch_features))
                        pending_images, pending_locations = [], []
                row_index += 1
        if pending_images:
            row_features.update(zip(pending_locations, encode(pending_images, model, processor)))
        print(f'CLIP original source rows: {len(row_features):,}/{total_rows:,}', flush=True)

    flagged = []
    for pair in pairs:
        left = row_features[(pair['left_file'], int(pair['left_row']))]
        right = row_features[(pair['right_file'], int(pair['right_row']))]
        flagged.append({**pair, 'clip_cosine': float(np.dot(left, right)),
                        'clip_maximum_feature_difference': float(np.max(np.abs(left - right)))})
    save_csv(OUTPUT / 'flagged_all_methods.csv', flagged)
    controls = json.loads((OUTPUT / 'controls.json').read_text())
    control_images = []
    for item in controls:
        control_images.extend([rgb((OUTPUT / item['left_file']).read_bytes()),
                               rgb((OUTPUT / item['right_file']).read_bytes())])
    control_features = encode(control_images, model, processor)
    for i, item in enumerate(controls):
        item['clip_cosine'] = float(np.dot(control_features[2 * i], control_features[2 * i + 1]))
    (OUTPUT / 'controls_all_methods.json').write_text(json.dumps(controls, indent=2) + '\n')

    candidates = {}
    for left_split, right_split in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        left_ids = [i for i, item in enumerate(catalog) if left_split in item['splits']]
        right_ids = [i for i, item in enumerate(catalog) if right_split in item['splits']]
        scores = features[right_ids] @ features[left_ids].T
        for r, right_id in enumerate(right_ids):
            right_hash = catalog[right_id]['sha256']
            for c, left_id in enumerate(left_ids):
                if catalog[left_id]['sha256'] == right_hash:
                    scores[r, c] = -np.inf
            best = int(np.argmax(scores[r]))
            selected = set(np.flatnonzero(scores[r] >= 0.98).tolist()) | {best}
            for c in selected:
                left_id = left_ids[c]
                a, b = sorted([left_id, right_id])
                key = (a, b)
                score = float(scores[r, c])
                existing = candidates.get(key)
                if existing is None:
                    candidates[key] = {'left_sha256': catalog[a]['sha256'],
                                       'right_sha256': catalog[b]['sha256'],
                                       'left_splits': ','.join(catalog[a]['splits']),
                                       'right_splits': ','.join(catalog[b]['splits']),
                                       'clip_cosine': score,
                                       'selected_as': 'cosine_ge_0.98' if score >= 0.98 else 'nearest_cross_split_neighbor',
                                       'status': 'candidate_only'}
        print(f'CLIP cross-split screening complete: {left_split}/{right_split}', flush=True)
    save_csv(OUTPUT / 'embedding_candidates.csv', list(candidates.values()))
    meta = {'model': 'openai/clip-vit-base-patch32',
            'revision': json.loads((OUTPUT / 'model/source.json').read_text())['revision'],
            'device': 'cpu', 'dtype': 'float32', 'batch_size': BATCH_SIZE,
            'distinct_images_encoded': len(catalog),
            'original_flagged_rows_independently_encoded': len(row_features),
            'flagged_pairs': len(flagged),
            'minimum_flagged_cosine': min(row['clip_cosine'] for row in flagged),
            'maximum_flagged_cosine': max(row['clip_cosine'] for row in flagged),
            'maximum_flagged_feature_difference': max(row['clip_maximum_feature_difference'] for row in flagged),
            'cross_split_candidate_pairs': len(candidates),
            'elapsed_seconds': round(time.perf_counter() - started, 2),
            'weights_changed': False,
            'interpretation': 'Embedding similarity is a screening signal, not evidence of image identity by itself.'}
    (OUTPUT / 'embedding_summary.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
