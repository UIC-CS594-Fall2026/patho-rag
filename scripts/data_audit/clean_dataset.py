"""Create a separate PathVQA copy with exact row repeats and binary conflicts set aside."""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq


DATA = Path(__file__).resolve().parents[2] / "data"
SOURCE = DATA / 'pathvqa'
OUTPUT = DATA / 'pathvqa_clean'
STAGING = DATA / 'pathvqa_clean_build'
SPLITS = ('train', 'validation', 'test')


def source_batches(split):
    for path in sorted((SOURCE / 'data').glob(f'{split}-*.parquet')):
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield path.name, offset, batch
            offset += batch.num_rows


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError('A clean output or build directory already exists; refusing to overwrite it.')
    source_info = json.loads((SOURCE / 'source.json').read_text())
    integrity = []
    for item in source_info['files']:
        if item['path'].endswith('.parquet'):
            path = SOURCE / item['path']
            valid = path.stat().st_size == item['size'] and sha256(path.read_bytes()) == item['lfs']['oid']
            if not valid:
                raise ValueError(f'Source checksum mismatch: {path.name}')
            integrity.append({'file': item['path'], 'sha256': item['lfs']['oid'], 'size': item['size']})
    if len(integrity) != 13:
        raise ValueError('Expected all 13 original source shards.')

    images, answers = {}, defaultdict(set)
    raw_counts, raw_images = Counter(), defaultdict(set)
    for split in SPLITS:
        for filename, offset, batch in source_batches(split):
            for row in batch.to_pylist():
                content = row['image']['bytes']
                key = sha256(content)
                if key in images and images[key] != content:
                    raise ValueError('Image hash collision; exact records cannot safely be grouped.')
                images.setdefault(key, content)
                raw_counts[split] += 1
                raw_images[split].add(key)
                if row['answer'] in ('yes', 'no'):
                    answers[(split, key, row['question'])].add(row['answer'])
    conflicts = {key for key, labels in answers.items() if labels == {'yes', 'no'}}
    if len(conflicts) != 16:
        raise ValueError(f'Expected the 16 verified conflict cases, found {len(conflicts)}.')
    case_ids = {key: f'C{i:02d}' for i, key in enumerate(sorted(conflicts), 1)}
    print(f'Read {sum(raw_counts.values()):,} rows; independently confirmed {len(conflicts)} binary-conflict cases.', flush=True)

    (STAGING / 'data').mkdir(parents=True)
    (STAGING / 'quarantine').mkdir()
    excluded_counts, kept_counts = Counter(), Counter()
    kept_images, quarantined = defaultdict(set), []
    exclusion_fields = ('split', 'source_file', 'source_row', 'source_split_row', 'image_sha256',
                        'question', 'answer', 'reason', 'first_source_file', 'first_source_row', 'case_id')
    map_fields = ('split', 'output_row', 'source_file', 'source_row', 'source_split_row', 'image_sha256')
    with (STAGING / 'exclusions.csv').open('w', newline='') as exclusion_handle, (STAGING / 'row_map.csv').open('w', newline='') as map_handle:
        exclusions = csv.DictWriter(exclusion_handle, fieldnames=exclusion_fields)
        mapping = csv.DictWriter(map_handle, fieldnames=map_fields)
        exclusions.writeheader()
        mapping.writeheader()
        for split in SPLITS:
            first_shard = next((SOURCE / 'data').glob(f'{split}-*.parquet'))
            schema = pq.ParquetFile(first_shard).schema_arrow
            seen, split_row = {}, 0
            with pq.ParquetWriter(STAGING / 'data' / f'{split}.parquet', schema, compression='snappy') as writer:
                for filename, offset, batch in source_batches(split):
                    keep = []
                    for position, row in enumerate(batch.to_pylist()):
                        source_row = offset + position
                        key = sha256(row['image']['bytes'])
                        record = (key, row['question'], row['answer'])
                        conflict_key = (split, key, row['question'])
                        location = {'split': split, 'source_file': filename, 'source_row': source_row,
                                    'source_split_row': split_row, 'image_sha256': key}
                        reason, first, case_id = '', {}, ''
                        if record in seen:
                            reason, first = 'exact_duplicate_record', seen[record]
                        else:
                            seen[record] = location
                            if conflict_key in conflicts and row['answer'] in ('yes', 'no'):
                                reason, case_id = 'conflicting_yes_no_label', case_ids[conflict_key]
                                quarantined.append({**row, 'source_split': split, 'source_file': filename,
                                                    'source_row': source_row, 'source_split_row': split_row,
                                                    'image_sha256': key, 'case_id': case_id})
                        if reason:
                            excluded_counts[(split, reason)] += 1
                            exclusions.writerow({**location, 'question': row['question'], 'answer': row['answer'],
                                                 'reason': reason, 'first_source_file': first.get('source_file', ''),
                                                 'first_source_row': first.get('source_row', ''), 'case_id': case_id})
                        else:
                            keep.append(position)
                            mapping.writerow({**location, 'output_row': kept_counts[split]})
                            kept_counts[split] += 1
                            kept_images[split].add(key)
                        split_row += 1
                    if keep:
                        writer.write_table(pa.Table.from_batches([batch]).take(pa.array(keep, type=pa.int64())))
            print(f'{split}: kept {kept_counts[split]:,} rows; all {len(kept_images[split]):,} images retained.', flush=True)

    quarantine_schema = schema.remove_metadata()
    for field in (pa.field('source_split', pa.string()), pa.field('source_file', pa.string()),
                  pa.field('source_row', pa.int64()), pa.field('source_split_row', pa.int64()),
                  pa.field('image_sha256', pa.string()), pa.field('case_id', pa.string())):
        quarantine_schema = quarantine_schema.append(field)
    pq.write_table(pa.Table.from_pylist(quarantined, schema=quarantine_schema), STAGING / 'quarantine' / 'yes_no_conflicts.parquet', compression='snappy')
    expected = {'train': 17971, 'validation': 5727, 'test': 6105}
    if dict(kept_counts) != expected or len(quarantined) != 32:
        raise ValueError('Cleaned counts do not match the verified scope.')
    if any(kept_images[split] != raw_images[split] for split in SPLITS):
        raise ValueError('Cleaning unexpectedly removed an image from a split.')
    if sum(excluded_counts[(s, 'exact_duplicate_record')] for s in SPLITS) != 2797:
        raise ValueError('Unexpected number of duplicate records.')

    files = []
    for path in sorted(STAGING.rglob('*.parquet')):
        files.append({'path': str(path.relative_to(STAGING)), 'rows': pq.ParquetFile(path).metadata.num_rows,
                      'size': path.stat().st_size, 'sha256': sha256(path.read_bytes())})
    summary = {
        'source_dataset': source_info['dataset'], 'source_revision': source_info['revision'],
        'rules': ['Preserve valid questions, alternative open answers, and original image bytes.',
                  'Keep the first exact image-byte/question/answer record within each split.',
                  'Quarantine both yes/no labels for the 16 exact image/question conflict cases.'],
        'unchanged': ['Original downloaded data', 'Image membership in each split',
                      'Question and answer text of retained records', 'Cross-split repeats and visual overlap'],
        'splits': {split: {'original_rows': raw_counts[split],
                          'duplicate_rows_removed': excluded_counts[(split, 'exact_duplicate_record')],
                          'conflicting_rows_quarantined': excluded_counts[(split, 'conflicting_yes_no_label')],
                          'cleaned_rows': kept_counts[split], 'images': len(kept_images[split])} for split in SPLITS},
        'total_original_rows': sum(raw_counts.values()), 'total_cleaned_rows': sum(kept_counts.values()),
        'distinct_original_and_retained_images': len(images), 'source_files': integrity, 'output_files': files,
        'evaluation_note': 'This is a derived row-cleaned dataset. Known exact and visual overlap between splits remains; image-independent evaluation is not established.',
    }
    (STAGING / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    STAGING.rename(OUTPUT)
    print(f'Saved {sum(kept_counts.values()):,} retained rows and {len(quarantined)} quarantined rows to {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
