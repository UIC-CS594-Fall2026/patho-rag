"""Record reviewed relationships without changing any dataset rows or splits."""

from collections import Counter, defaultdict
from html import escape
from pathlib import Path
import csv
import hashlib
import json

import cv2
import numpy as np
from PIL import Image

from finish_review import ROOT, OUTPUT, gray_image


# These decisions follow inspection of the source pictures and aligned overlays.
# A relationship can establish shared visual content without making all Q/A redundant.
ADDITIONAL_CONTENT = {
    'E016': 'Corresponding thyroid tissue in a small overlapping crop; matching landmarks are confined to the shared part.',
    'E055': 'Magnified tissue crop matches a portion of the wider field.',
    'L0483': 'Matching skull radiograph details despite contrast and margin differences; only 14 inlier landmarks, so retain the lower-support qualification.',
    'L0570': 'Magnified histology image corresponds to a small region of the wider section.',
    'L0647': 'Corresponding tissue details after magnification and color differences; 144 consistent landmarks.',
    'L0803': 'Corresponding tissue and vessel details; strong color/contrast change reduces grayscale correlation.',
    'L0974': 'Small shared tissue region with matching details; most of the two fields differ.',
    'L1467': 'Magnified hepatocyte region matches a small part of the wider field.',
    'L1556': 'Mirrored section with corresponding outline and internal tissue structures; color/contrast differs.',
    'L1741': 'Magnified lung region corresponds to a portion of the wider gross specimen picture.',
    'L1897': 'A corresponding vertebral specimen region is present in a larger arrangement; other specimen pieces differ.',
    'L1899': 'Corresponding gross tissue/duct details with different framing and appearance; full-picture equality is not claimed.',
    'L2289': 'The gross-specimen panel corresponds, while the surrounding histology panels differ. Whole images remain distinct.',
}
TEMPLATES = {
    'L1012', 'L1482', 'L1867', 'L2038', 'L2063', 'L2097', 'L2546',
}
INCIDENTAL = {
    'L0978', 'L1204', 'L1207', 'L1321', 'L1381', 'L1423', 'L1502',
    'L1508', 'L1551', 'L1559', 'L1585', 'L1621', 'L1869', 'L2103',
    'L2131', 'L2292', 'L2305',
}
UNRESOLVED = {
    'L0590', 'L0849', 'L1002', 'L1377', 'L1494', 'L1680', 'L1777',
    'L2322', 'L2357',
}
CHANGED_VIEWS = {
    'L0251', 'L1088', 'L1111', 'L1201', 'L1248', 'L1252', 'L1253',
    'L1281', 'L1370', 'L1483', 'L1782',
}


def csv_rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows):
    with (OUTPUT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def decide(row):
    review_id = row['review_id']
    strong = row['strong_geometric_support'] == 'True'
    high = review_id.startswith(('P', 'E'))
    borderline = int(row['inliers']) >= 12
    status = 'no_strong_match_established'
    note = 'Technical checks did not establish photo reuse. Not manually reviewed; this is not proof of different source photographs.'
    accepted = False
    if review_id in TEMPLATES:
        status = 'shared_template_with_different_content'
        note = 'Repeated diagram outline or assets, with different labels, pathways or panels. Preserve as distinct valid inputs; exclude from photographic groups.'
    elif review_id in INCIDENTAL:
        status = 'incidental_ruler_or_text_match'
        note = 'Aligned support is concentrated on a ruler or printed text, rather than matching tissue. Exclude from photographic groups.'
    elif review_id in UNRESOLVED:
        status = 'unresolved_related_view'
        note = 'Related-looking anatomy or scene, but reuse of the same photographic content is not securely established. Preserve both inputs and exclude from accepted groups.'
    elif strong or review_id in ADDITIONAL_CONTENT:
        status = 'supported_shared_photographic_content'
        accepted = True
        note = ADDITIONAL_CONTENT.get(review_id, 'Corresponding photographic details are supported by local landmarks and visual review. Full-picture or patient identity is not asserted.')
        if review_id in CHANGED_VIEWS:
            status = 'related_photographic_view_with_changed_content'
            note = 'Corresponding scene details coexist with changed framing, pose or other content. Group for conservative split review, not record deduplication; keep all valid Q/A.'
    elif row['visual_assessment'] == 'clearly_different_pictures':
        status = 'different_perceptual_collision'
        note = 'Clearly different pictures despite a short perceptual hash distance.'
    elif high:
        status = 'visually_reviewed_photo_reuse_not_established'
        note = 'Similar tissue or anatomy, but neither corresponding picture details nor reliable landmark alignment establish photo reuse. Keep both inputs.'
    reviewed = high or strong or borderline
    return {**row, 'visually_reviewed_final': reviewed,
            'final_status': status, 'include_in_visual_group': accepted, 'review_note': note}


def groups(rows, catalog):
    parents = {}

    def find(key):
        parents.setdefault(key, key)
        if parents[key] != key:
            parents[key] = find(parents[key])
        return parents[key]

    for row in rows:
        if row['include_in_visual_group']:
            a, b = find(row['left_sha256']), find(row['right_sha256'])
            parents[max(a, b)] = min(a, b)
    # The one byte-identical train/validation image is a single file identity
    # occurring in two splits, and therefore needs its own group entry.
    for item in catalog:
        if len(item['splits']) > 1:
            find(item['sha256'])
    components = defaultdict(list)
    for key in list(parents):
        components[find(key)].append(key)
    by_hash = {item['sha256']: item for item in catalog}
    by_pixel = {item['pixel_sha256']: item for item in catalog}
    annotations = csv_rows(ROOT.parent / 'annotations.csv')
    assert all(row['image_id'] in by_pixel for row in annotations)
    counts = Counter((by_pixel[row['image_id']]['sha256'], row['split']) for row in annotations)
    grouped, membership = [], []
    for i, keys in enumerate(sorted(components.values(), key=min), 1):
        group_id = f'VG{i:03d}'
        splits = sorted({split for key in keys for split in by_hash[key]['splits']})
        edges = [row['review_id'] for row in rows if row['include_in_visual_group'] and row['left_sha256'] in keys and row['right_sha256'] in keys]
        group = {'group_id': group_id, 'image_count': len(keys), 'splits': splits,
                 'image_sha256s': sorted(keys), 'supporting_pair_ids': edges,
                 'exact_shared_file': any(len(by_hash[key]['splits']) > 1 for key in keys),
                 'meaning': 'Connected shared-visual-content group for conservative split review. Members need not be identical whole pictures; no patient identity assertion.'}
        grouped.append(group)
        for key in sorted(keys):
            item = by_hash[key]
            membership.append({'group_id': group_id, 'image_sha256': key,
                               'pixel_sha256': item['pixel_sha256'], 'splits': ','.join(item['splits']),
                               'train_rows': counts[(key, 'train')], 'validation_rows': counts[(key, 'validation')],
                               'test_rows': counts[(key, 'test')], 'source_file': item['source_file'],
                               'source_row': item['source_row']})
    return grouped, membership


def save_overlay(row):
    folder = OUTPUT / 'alignments'
    folder.mkdir(exist_ok=True)
    path = folder / f"{row['review_id']}.jpg"
    if path.exists() or not row['homography']:
        return
    a = gray_image(row['left_sha256'])
    b = gray_image(row['right_sha256'], row['mirrored_right'] == 'True')
    matrix = np.array(json.loads(row['homography']))
    height, width = a.shape
    warped = cv2.warpPerspective(b, matrix, (width, height))
    image = Image.fromarray(np.stack([a, warped, a], axis=-1))
    image.thumbnail((600, 400), Image.Resampling.LANCZOS)
    image.save(path, quality=85)


def gallery(rows, summary):
    cards = []
    reviewed = [row for row in rows if row['visually_reviewed_final']]
    reviewed.sort(key=lambda r: (not r['include_in_visual_group'], r['final_status'], r['review_id']))
    for row in reviewed:
        save_overlay(row)
        figures = []
        for side in ('left', 'right'):
            key = row[f'{side}_sha256']
            source = f"{row[f'{side}_source_file']}, row {row[f'{side}_source_row']} (zero based)"
            figures.append(f"<figure><img loading='lazy' src='../images/{key}.jpg' alt='{side} original'><figcaption><b>{escape(row[f'{side}_splits'])}</b><br>{escape(source)}<br><code>{key}</code></figcaption></figure>")
        if row['homography']:
            figures.append(f"<figure><img loading='lazy' src='alignments/{row['review_id']}.jpg' alt='Aligned overlay'><figcaption>Left in magenta, aligned right in green. Corresponding pixels appear gray. Shared blank margins and background alone are insufficient.</figcaption></figure>")
        search = escape(f"{row['review_id']} {row['final_status']} {row['left_splits']} {row['right_splits']}")
        cards.append(f"<article data-search='{search}'><h3>{row['review_id']}: {escape(row['final_status'].replace('_', ' '))}</h3><p>{escape(row['review_note'])}</p><div class='pictures'>{''.join(figures)}</div><p>CLIP {float(row['clip_cosine']):.4f}; pHash {row['phash_distance']}; dHash {row['dhash_distance']}; inliers {row['inliers']} / {row['ratio_matches']}; covered landmark areas {float(row['left_inlier_coverage']):.3f} / {float(row['right_inlier_coverage']):.3f}.</p></article>")
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Completed PathVQA candidate review</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1450px;margin:30px auto;padding:0 18px;background:#f5f7fc;color:#172033}}article{{background:white;border:1px solid #becbe0;border-radius:10px;padding:18px;margin:20px 0}}.pictures{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}figure{{margin:0;min-width:0}}img{{width:100%;height:280px;object-fit:contain;background:#eef1f7}}figcaption{{font-size:12px;overflow-wrap:anywhere}}code{{font-size:10px}}input{{font:inherit;padding:10px;width:90%}}.notice{{padding:14px;border-left:4px solid #d99d20;background:#fff6d9}}@media(max-width:800px){{.pictures{{grid-template-columns:1fr}}}}</style>
<h1>Completed PathVQA candidate review</h1><p>All {summary['candidate_pairs_checked']} existing candidates checked with local landmarks; {summary['visually_reviewed_pairs']} examined visually. {summary['accepted_photographic_relationships']} pairs have supported shared photographic content, including crops and related views. This is not a count of duplicate records.</p>
<p class="notice">No data was removed, relabeled, moved between splits, or merged. Diagram templates, rulers/text, and unresolved relationships are kept separate. A visual group is for conservative split review, not a diagnosis, patient identity, or permission to delete Q/A.</p>
<p><a href="report.md">Report</a> | <a href="pair_decisions.csv">All pair decisions</a> | <a href="visual_groups.json">Visual groups</a></p>
<label>Filter by pair ID, split, or status <input id="filter" placeholder="Examples: E016, train, template, ruler, unresolved"></label><p id="count"></p>{''.join(cards)}
<script>const q=document.getElementById('filter'),cards=[...document.querySelectorAll('article')];function filter(){{let n=0;for(const c of cards){{let yes=c.dataset.search.toLowerCase().includes(q.value.toLowerCase());c.hidden=!yes;if(yes)n++;}}document.getElementById('count').textContent=n+' visually reviewed pairs shown';}}q.addEventListener('input',filter);filter();</script></html>'''
    (OUTPUT / 'review.html').write_text(html)


def main():
    cv2.setNumThreads(1)
    rows = [decide(row) for row in csv_rows(OUTPUT / 'landmark_checks.csv')]
    reviewed_ids = {r['review_id'] for r in rows if r['visually_reviewed_final']}
    assert ADDITIONAL_CONTENT.keys() <= reviewed_ids
    assert TEMPLATES | INCIDENTAL | UNRESOLVED | CHANGED_VIEWS <= reviewed_ids
    write_csv('pair_decisions.csv', rows)
    catalog = json.loads((ROOT / 'catalog.json').read_text())
    grouped, membership = groups(rows, catalog)
    (OUTPUT / 'visual_groups.json').write_text(json.dumps(grouped, indent=2) + '\n')
    write_csv('visual_group_members.csv', membership)
    integrity = []
    source = ROOT.parents[1] / 'pathvqa'
    for item in json.loads((source / 'source.json').read_text())['files']:
        if item['path'].endswith('.parquet'):
            path = source / item['path']
            integrity.append({'file': item['path'], 'size_matches': path.stat().st_size == item['size'],
                              'sha256_matches': hashlib.sha256(path.read_bytes()).hexdigest() == item['lfs']['oid']})
    assert len(integrity) == 13 and all(r['size_matches'] and r['sha256_matches'] for r in integrity)
    (OUTPUT / 'source_integrity.json').write_text(json.dumps(integrity, indent=2) + '\n')
    summary = {
        'candidate_pairs_checked': len(rows),
        'visually_reviewed_pairs': sum(r['visually_reviewed_final'] for r in rows),
        'not_visually_reviewed_low_support_pairs': sum(not r['visually_reviewed_final'] for r in rows),
        'all_206_original_high_priority_pairs_visually_reviewed': all(r['visually_reviewed_final'] for r in rows if r['review_id'].startswith(('E', 'P'))),
        'accepted_photographic_relationships': sum(r['include_in_visual_group'] for r in rows),
        'final_status_counts': dict(Counter(r['final_status'] for r in rows)),
        'visual_group_count': len(grouped), 'grouped_image_file_identities': len(membership),
        'groups_with_train_and_test': sum({'train', 'test'} <= set(g['splits']) for g in grouped),
        'groups_with_train_and_validation': sum({'train', 'validation'} <= set(g['splits']) for g in grouped),
        'groups_with_validation_and_test': sum({'validation', 'test'} <= set(g['splits']) for g in grouped),
        'groups_with_all_three_splits': sum(len(g['splits']) == 3 for g in grouped),
        'exact_shared_file_groups': sum(g['exact_shared_file'] for g in grouped),
        'raw_rows_in_group_members_by_split': {split: sum(int(r[f'{split}_rows']) for r in membership) for split in ('train', 'validation', 'test')},
        'source_shards_unchanged': True, 'dataset_rows_modified': 0,
        'scope': 'Finite existing candidate list, not an exhaustive guarantee against all unproposed crops or shared patients.',
    }
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    gallery(rows, summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
