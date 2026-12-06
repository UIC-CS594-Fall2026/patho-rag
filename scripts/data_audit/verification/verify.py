"""Verify data-quality flags directly against the original Parquet records."""

from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import base64
import csv
import hashlib
import html
import json

from PIL import Image
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / 'data/pathvqa'
OUTPUT = REPO / 'data/inspection/verification'
SPLITS = ('train', 'validation', 'test')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = json.loads((DATA / 'source.json').read_text())
    source_checks = []
    for entry in source['files']:
        path = DATA / entry['path']
        assert path.stat().st_size == entry['size'], path
        expected = entry.get('lfs', {}).get('oid')
        if expected:
            with path.open('rb') as handle:
                actual = hashlib.file_digest(handle, 'sha256').hexdigest()
            assert actual == expected, path
        source_checks.append({'file': entry['path'], 'size_verified': True,
                              'sha256_verified': bool(expected)})

    image_bytes = {}
    records = []
    duplicates = []
    first_record = {}
    question_rows = defaultdict(list)
    image_rows = defaultdict(list)
    split_images = {split: set() for split in SPLITS}
    schemas = []
    for split in SPLITS:
        offset = 0
        for path in sorted((DATA / 'data').glob(f'{split}-*.parquet')):
            parquet = pq.ParquetFile(path)
            schemas.append({'file': path.name, 'schema': str(parquet.schema_arrow)})
            assert parquet.schema_arrow.names == ['image', 'question', 'answer']
            row_number = 0
            for batch in parquet.iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    content = row['image']['bytes']
                    image_key = hashlib.sha512(content).hexdigest()
                    if image_key in image_bytes:
                        assert image_bytes[image_key] == content
                    else:
                        image_bytes[image_key] = content
                    ref = {'split': split, 'file': path.name, 'shard_row': row_number,
                           'split_row': offset + row_number,
                           'image_path': row['image']['path'],
                           'question': row['question'], 'answer': row['answer'],
                           'image_key': image_key}
                    records.append(ref)
                    image_rows[image_key].append(ref)
                    question_rows[(image_key, row['question'])].append(ref)
                    split_images[split].add(image_key)
                    duplicate_key = (split, image_key, row['question'], row['answer'])
                    if duplicate_key in first_record:
                        original = first_record[duplicate_key]
                        duplicates.append({'split': split, 'question': row['question'],
                            'answer': row['answer'], 'first_file': original['file'],
                            'first_shard_row': original['shard_row'],
                            'first_split_row': original['split_row'],
                            'repeat_file': path.name, 'repeat_shard_row': row_number,
                            'repeat_split_row': ref['split_row'],
                            'first_image_path': original['image_path'],
                            'repeat_image_path': row['image']['path'],
                            'same_original_image_bytes': True})
                    else:
                        first_record[duplicate_key] = ref
                    row_number += 1
            assert row_number == parquet.metadata.num_rows
            offset += row_number
        print(f'Verified {split}: {offset:,} rows', flush=True)

    conflicts = []
    conflict_keys = set()
    for key, refs in question_rows.items():
        answers = {ref['answer'] for ref in refs}
        if {'yes', 'no'} <= answers:
            conflict_keys.add(key)
            conflicts.append({'question': key[1], 'image_key': key[0],
                              'answers': sorted(answers), 'rows': refs,
                              'same_original_image_bytes': True,
                              'same_exact_question': True,
                              'extra_region_or_context_columns': []})

    overlap = []
    for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        for image_key in sorted(split_images[left] & split_images[right]):
            overlap.append({'splits': [left, right], 'same_original_image_bytes': True,
                            'image_key': image_key, 'rows': image_rows[image_key]})

    repeated_locations = {(d['split'], d['repeat_file'], d['repeat_shard_row']) for d in duplicates}
    train_images = split_images['train']
    dry_run = {}
    for split in SPLITS:
        refs = [ref for ref in records if ref['split'] == split]
        deduped = [ref for ref in refs if (split, ref['file'], ref['shard_row']) not in repeated_locations]
        unambiguous = [ref for ref in deduped if (ref['image_key'], ref['question']) not in conflict_keys]
        separated = [ref for ref in unambiguous if not (split == 'validation' and ref['image_key'] in train_images)]
        dry_run[split] = {'original_rows': len(refs), 'after_exact_duplicate_removal': len(deduped),
                         'after_excluding_both_sides_of_conflicts': len(unambiguous),
                         'after_excluding_validation_images_shared_with_train': len(separated),
                         'remaining_distinct_images': len({ref['image_key'] for ref in separated})}

    summary = {
        'revision': source['revision'], 'rows_read': len(records),
        'source_integrity': source_checks, 'schemas': schemas,
        'distinct_original_image_bytes': len(image_bytes),
        'duplicate_counts_within_splits': dict(Counter(d['split'] for d in duplicates)),
        'duplicate_pairs_verified': len(duplicates),
        'binary_conflict_pairs': len(conflicts),
        'binary_conflict_rows': sum(len(c['rows']) for c in conflicts),
        'conflict_counts_by_split': dict(Counter(c['rows'][0]['split'] for c in conflicts)),
        'shared_image_counts': {f'{a}_{b}': len(split_images[a] & split_images[b])
                               for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]},
        'hypothetical_cleaning_counts_only': dry_run,
        'interpretation': 'Exact byte equality and exact text checks. No clinical relabeling or semantic quality judgments.',
        'changes_to_source_data': False,
    }
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUTPUT / 'conflicts.json').write_text(json.dumps(conflicts, indent=2) + '\n')
    (OUTPUT / 'overlap.json').write_text(json.dumps(overlap, indent=2) + '\n')
    with (OUTPUT / 'duplicate_pairs.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(duplicates[0]))
        writer.writeheader()
        writer.writerows(duplicates)

    cards = []
    for number, case in enumerate(conflicts, start=1):
        content = image_bytes[case['image_key']]
        with Image.open(BytesIO(content)) as image:
            width, height = image.size
        rows_html = ''.join(f"<tr><td>{html.escape(ref['split'])}</td><td>{ref['split_row']}</td><td>{html.escape(ref['image_path'])}</td><td><strong>{html.escape(ref['answer'])}</strong></td></tr>" for ref in case['rows'])
        context = ''.join(f"<li>{html.escape(ref['question'])} <strong>{html.escape(ref['answer'])}</strong></li>" for ref in image_rows[case['image_key']])
        cards.append(f"<section><h2>{number}. {html.escape(case['question'])}</h2><p>Original JPEG bytes and question text are identical. Source image: {width} x {height} pixels.</p><img alt='Flagged source image {number}' src='data:image/jpeg;base64,{base64.b64encode(content).decode()}'><table><tr><th>Split</th><th>Split row</th><th>Source path</th><th>Answer</th></tr>{rows_html}</table><details><summary>All annotations for this picture</summary><ul>{context}</ul></details></section>")
    page = "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>PathVQA label conflict verification</title><style>body{font-family:system-ui,sans-serif;max-width:1000px;margin:32px auto;padding:0 20px;color:#182331;line-height:1.5}section{border:1px solid #d5dce4;border-radius:10px;padding:24px;margin:24px 0}img{display:block;max-width:min(100%,650px);max-height:500px;object-fit:contain;margin:20px 0}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{text-align:left;border-bottom:1px solid #d5dce4;padding:8px}summary{cursor:pointer;font-weight:600}li{margin:8px 0}</style><h1>PathVQA label conflict verification</h1><p>These 16 cases have the same original image bytes and exact question with both yes and no answers. No region or context column distinguishes the records in the source schema. This page does not determine which answer is medically correct. Nothing has been removed or relabeled. Source row numbers are zero-based within each complete split.</p>" + ''.join(cards) + '</html>'
    (OUTPUT / 'review.html').write_text(page)
    print(json.dumps({key: summary[key] for key in ['rows_read', 'distinct_original_image_bytes',
        'duplicate_counts_within_splits', 'duplicate_pairs_verified', 'binary_conflict_pairs',
        'binary_conflict_rows', 'conflict_counts_by_split', 'shared_image_counts',
        'hypothetical_cleaning_counts_only', 'changes_to_source_data']}, indent=2))


if __name__ == '__main__':
    main()
