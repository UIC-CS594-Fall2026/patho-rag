"""Score the user-approved 410 cached reader responses without API requests."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

from describe_image import ROOT, digest, save_json
from evaluate_description_reader import now, normalize, score_answer
from evaluate_test_reader import OUT, DEFAULT_MODEL, load_plan, parse_answers, score_rows, verify_sources


TARGET = OUT / 'comparison_410'
EXPECTED_RESPONSES = 410
MODES = {'image_only', 'rag'}


def cohort_summary(rows):
    keys = [(r['case'], r['mode'], r['qid']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate case/condition/question score row.')
    grouped = defaultdict(dict)
    for row in rows:
        if row['mode'] not in MODES:
            raise ValueError('Unexpected description condition.')
        grouped[row['case']].setdefault(row['mode'], {})[row['qid']] = row
    paired = sorted(case for case, conditions in grouped.items() if set(conditions) == MODES)
    for case in paired:
        left, right = grouped[case]['image_only'], grouped[case]['rag']
        if set(left) != set(right):
            raise ValueError('A paired image has different question IDs across conditions.')
        for qid in left:
            if any(left[qid][field] != right[qid][field] for field in ['question', 'gold_answer', 'type']):
                raise ValueError('A paired image has different targets across conditions.')
    pair_set = set(paired)
    matched = [r for r in rows if r['case'] in pair_set]
    if not matched:
        raise ValueError('No complete image pairs available for comparison.')
    responses = {(r['case'], r['mode']) for r in rows}
    return {'response_count': len(responses), 'unique_images': len(grouped),
            'responses_by_mode': dict(Counter(mode for case, mode in responses)),
            'qa_records': len(rows), 'paired_images': len(paired), 'paired_responses': 2 * len(paired),
            'unpaired_images': len(grouped) - len(paired), 'paired_case_ids': paired,
            'all_completed_descriptive_metrics': score_rows(rows),
            'paired_comparison_metrics': score_rows(matched),
            'invalid_binary_answer_forms': sum(r['binary_answer_form_invalid'] for r in rows)}


def source_annotations(plan):
    clean = ROOT / 'data/pathvqa_clean'
    with (clean / 'row_map.csv').open() as stream:
        mapping = {int(r['output_row']): r for r in csv.DictReader(stream) if r['split'] == 'test'}
    annotations = {case['image_id']: [] for case in plan['cases']}
    for index, pair in enumerate(pq.read_table(clean / 'data/test.parquet', columns=['question', 'answer']).to_pylist()):
        image_id = mapping[index]['image_sha256']
        if image_id in annotations:
            annotations[image_id].append({'qid': f'Q{len(annotations[image_id]) + 1}', **pair})
    for case in plan['cases']:
        if annotations[case['image_id']] != case['qa']:
            raise ValueError('Saved question targets differ from original cleaned test annotations.')
    return annotations


def main():
    if TARGET.exists():
        raise FileExistsError('Existing 410-response scores were preserved.')
    if (OUT / 'run.lock').exists() or (OUT / 'supervisor.lock').exists():
        raise RuntimeError('A worker lock exists; do not score a changing response set.')
    plan = load_plan()
    verify_sources()
    source_annotations(plan)
    completed = [j for j in plan['jobs'] if j['kind'] == 'main'
                 and (OUT / 'calls' / j['name'] / 'result.json').exists()]
    if len(completed) != EXPECTED_RESPONSES:
        raise ValueError(f'Expected exactly 410 cached main responses, found {len(completed)}.')
    hashes = {str(Path(__file__).resolve().relative_to(ROOT)): digest(__file__)}
    for name in ['plan.json', 'status.json']:
        path = OUT / name
        hashes[str(path.relative_to(ROOT))] = digest(path)
    for job in completed:
        for name in ['request.json', 'raw_response.json', 'result.json']:
            path = OUT / 'calls' / job['name'] / name
            hashes[str(path.relative_to(ROOT))] = digest(path)
        path = OUT / 'prepared' / f"{job['name']}.json"
        hashes[str(path.relative_to(ROOT))] = digest(path)
    TARGET.mkdir()
    save_json(TARGET / 'scoring_plan.json', {'created_at_utc': now(),
        'authorization': 'User explicitly requested scoring the existing 410 and no remaining 190 requests.',
        'completed_requests': [j['name'] for j in completed], 'input_sha256': hashes,
        'all_completed_responses_included': True, 'extra_post_400_responses_included': True,
        'primary_comparison': 'Identical image/question targets with both cached conditions.',
        'aggregation': 'Question-level means; unknown scores zero; original pilot normalization and token F1.',
        'api_requests': 0, 'new_generation': False, 'answers_repaired': False})
    cases = {case['case']: case for case in plan['cases']}
    rows, warnings = [], []
    for job in completed:
        folder = OUT / 'calls' / job['name']
        request = json.loads((folder / 'request.json').read_text())
        if request != json.loads((OUT / 'prepared' / f"{job['name']}.json").read_text()):
            raise ValueError('Actual request differs from the fixed prepared request.')
        payload = json.loads(request['contents'][0]['parts'][0]['text'])
        qa = cases[job['case']]['qa']
        if set(payload) != {'description', 'questions'}:
            raise ValueError('Reader payload contains unexpected evidence fields.')
        if payload['questions'] != [{'qid': q['qid'], 'question': q['question']} for q in qa]:
            raise ValueError('Reader question payload differs from original question strings.')
        source = ROOT / f"data/final_test_collection_300/image_{job['case']:03d}/{job['mode']}/description.txt"
        if payload['description'] != source.read_text().strip():
            raise ValueError('Reader description differs from its original frozen output.')
        result, issues = parse_answers(json.loads((folder / 'raw_response.json').read_text()), request)
        if result != json.loads((folder / 'result.json').read_text()):
            raise ValueError('Saved answers differ from the raw model response.')
        warnings.extend({'request': job['name'], 'issue': issue} for issue in issues)
        truth = {q['qid']: q for q in qa}
        for answer in result['answers']:
            gold = truth[answer['qid']]
            kind = 'yes_no' if normalize(gold['answer']) in ['yes', 'no'] else 'open'
            rows.append({'case': job['case'], 'image_id': cases[job['case']]['image_id'],
                'mode': job['mode'], 'project': job['project'], 'qid': answer['qid'],
                'question': gold['question'], 'gold_answer': gold['answer'], **answer, 'type': kind,
                'binary_answer_form_invalid': kind == 'yes_no' and answer['status'] == 'answered'
                    and normalize(answer['answer']) not in ['yes', 'no'],
                **score_answer(answer['answer'], gold['answer'], answer['status'] == 'unknown')})
    stats = cohort_summary(rows)
    if stats['response_count'] != EXPECTED_RESPONSES:
        raise ValueError('Question rows do not cover all 410 responses.')
    paired = set(stats['paired_case_ids'])
    for row in rows:
        row['in_paired_comparison'] = row['case'] in paired
    summary = {'created_at_utc': now(), 'model': DEFAULT_MODEL, **stats,
        'literal_validation_warnings': warnings, 'requests_with_literal_warnings': len({r['request'] for r in warnings}),
        'api_requests_during_scoring': 0, 'remaining_190_run': False, 'all_410_verified': True,
        'original_600_descriptions_unchanged': True, 'answers_repaired': False, 'human_validation': False,
        'not_the_complete_300_image_test_study': True, 'scoring_plan_sha256': digest(TARGET / 'scoring_plan.json'),
        'interpretation': 'AI-extracted annotation-based description usefulness, not clinical accuracy. The stopped sample is not random; unpaired all-completed metrics have different image cohorts. Only the paired subset is a matched comparison. Known reader semantic errors are not corrected.'}
    save_json(TARGET / 'answers.json', rows)
    with (TARGET / 'answers.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    save_json(TARGET / 'summary.json', summary)
    for name, expected in hashes.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'A scoring input changed: {name}')
    save_json(TARGET / 'verification.json', {'all_410_main_responses_verified': True,
        'all_scoring_inputs_unchanged': True, 'all_original_test_descriptions_unchanged': True,
        'all_gold_targets_rechecked_from_cleaned_parquet': True, 'no_model_api_calls': True,
        'answer_records': len(rows), 'summary_sha256': digest(TARGET / 'summary.json'),
        'answers_sha256': digest(TARGET / 'answers.json')})
    print(json.dumps({key: summary[key] for key in ['response_count', 'unique_images', 'responses_by_mode',
        'qa_records', 'paired_images', 'unpaired_images', 'paired_comparison_metrics',
        'all_completed_descriptive_metrics', 'invalid_binary_answer_forms', 'requests_with_literal_warnings']}, indent=2))


if __name__ == '__main__':
    main()
