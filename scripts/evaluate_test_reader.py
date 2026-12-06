"""Read the 600 saved test descriptions and score extracted PathVQA answers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import random
import time
import zipfile

import pyarrow.parquet as pq

from collect_test_responses import PROJECTS, check_freeze, read_key
from describe_image import ROOT, DEFAULT_MODEL, call_gemini, description_text, digest, save_json
from evaluate_description_reader import calibration_cases, normalize, now, request_for, score_answer, validate_answers


OUT = ROOT / 'data/test_reader_evaluation_300'
SOURCE = ROOT / 'data/final_test_collection_300'
BUDGETS = {'project_1': 456, 'project_2': 150}
INTERVAL = 5.1
MAX_JOB_ATTEMPTS = 5


def assign_cases(cases):
    ordered = sorted(cases, key=lambda case: case['case'])
    random.Random(20261226).shuffle(ordered)
    return {case['case']: 'project_1' if index < 226 else 'project_2'
            for index, case in enumerate(ordered)}


def verify_sources():
    check_freeze()
    verification = json.loads((SOURCE / 'verification.json').read_text())
    if verification['completed_responses'] != 600 or verification['paired_images'] != 300:
        raise ValueError('Expected all 600 verified source descriptions.')
    for name, expected in verification['artifact_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Source changed: {name}')


def prepare():
    if OUT.exists():
        raise FileExistsError('Existing evaluation was preserved.')
    verify_sources()
    collection = json.loads((SOURCE / 'plan.json').read_text())
    routes = assign_cases(collection['cases'])
    clean = ROOT / 'data/pathvqa_clean'
    manifest = json.loads((clean / 'manifest.json').read_text())
    test_path = clean / 'data/test.parquet'
    expected = next(f['sha256'] for f in manifest['output_files'] if f['path'] == 'data/test.parquet')
    if digest(test_path) != expected:
        raise ValueError('Cleaned test annotations changed.')
    with (clean / 'row_map.csv').open() as stream:
        mapping = {int(row['output_row']): row for row in csv.DictReader(stream) if row['split'] == 'test'}
    annotations = {case['image_id']: [] for case in collection['cases']}
    for index, pair in enumerate(pq.read_table(test_path, columns=['question', 'answer']).to_pylist()):
        image_id = mapping[index]['image_sha256']
        if image_id in annotations:
            annotations[image_id].append({'qid': f'Q{len(annotations[image_id]) + 1}', **pair})
    OUT.mkdir()
    (OUT / 'prepared').mkdir()
    jobs, cases, hashes = [], [], {}
    examples = calibration_cases()
    # Four checks plus 452 main calls = 456; two checks plus 148 = 150.
    checks = {'project_1': examples + [{**examples[0], 'name': 'explicit_repeat'}],
              'project_2': [examples[0], examples[2]]}
    for project, examples_for_project in checks.items():
        for example in examples_for_project:
            name = f"{project}_calibration_{example['name']}"
            request = request_for(example['description'], example['questions'])
            save_json(OUT / 'prepared' / f'{name}.json', request)
            jobs.append({'name': name, 'project': project, 'kind': 'calibration', 'expected': example})
    main = []
    for case in collection['cases']:
        qa = annotations[case['image_id']]
        if not qa:
            raise ValueError('Missing source questions.')
        cases.append({'case': case['case'], 'image_id': case['image_id'], 'project': routes[case['case']], 'qa': qa})
        for mode in ['image_only', 'rag']:
            path = SOURCE / f"image_{case['case']:03d}" / mode / 'description.txt'
            request = request_for(path.read_text().strip(), qa)
            if len(json.dumps(request).encode()) > 15000:
                raise ValueError('Input exceeds conservative token reservation.')
            name = f"case_{case['case']:03d}_{mode}"
            save_json(OUT / 'prepared' / f'{name}.json', request)
            hashes[str(path.relative_to(ROOT))] = digest(path)
            main.append({'name': name, 'case': case['case'], 'mode': mode,
                         'project': routes[case['case']], 'kind': 'main'})
    random.Random(20261227).shuffle(main)
    jobs.extend(main)
    for project, budget in BUDGETS.items():
        if sum(job['project'] == project for job in jobs) != budget:
            raise ValueError('Request allocation is wrong.')
    files = list((OUT / 'prepared').glob('*.json')) + [Path(__file__),
        ROOT / 'scripts/evaluate_description_reader.py', ROOT / 'scripts/describe_image.py',
        ROOT / 'scripts/collect_test_responses.py', ROOT / 'tests/test_test_reader.py',
        ROOT / 'docs/test_reader_evaluation_protocol.md', test_path, clean / 'row_map.csv',
        SOURCE / 'plan.json', SOURCE / 'verification.json']
    hashes.update({str(path.relative_to(ROOT)): digest(path) for path in files})
    snapshots = OUT / 'source_snapshots'
    snapshots.mkdir()
    for path in files:
        if path.suffix == '.py' or path.name == 'test_reader_evaluation_protocol.md':
            (snapshots / path.name).write_bytes(path.read_bytes())
    save_json(OUT / 'plan.json', {'created_at_utc': now(), 'model': DEFAULT_MODEL, 'cases': cases,
        'jobs': jobs, 'budgets': BUDGETS, 'interval_seconds': INTERVAL, 'input_sha256': hashes,
        'authorization': 'User explicitly accepted AI extraction limitations and authorized 456/150 requests in the background.',
        'calibration_is_diagnostic': True, 'source_descriptions_changed': False,
        'gold_answers_sent': False, 'prior_pilot_failures_known': True})
    save_json(OUT / 'status.json', {'state': 'prepared', 'requests': 606, 'main_responses': 600})
    print('Prepared 606 requests: project_1 456, project_2 150.', flush=True)


def load_plan():
    plan = json.loads((OUT / 'plan.json').read_text())
    for name, expected in plan['input_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Fixed evaluation input changed: {name}')
    return plan


def parse_answers(raw, request):
    if raw.get('modelVersion') != DEFAULT_MODEL:
        raise ValueError('Unexpected reader model version.')
    result = json.loads(description_text(raw))
    questions = json.loads(request['contents'][0]['parts'][0]['text'])['questions']
    expected = {q['qid'] for q in questions}
    answers = result.get('answers', [])
    if len(answers) != len(expected) or {a['qid'] for a in answers} != expected:
        raise ValueError('Incomplete or repeated answer IDs.')
    for answer in answers:
        if answer['status'] not in ['answered', 'unknown'] or not all(isinstance(answer[k], str) for k in ['answer', 'quote']):
            raise ValueError('Invalid answer structure.')
    issues = []
    try:
        validate_answers(raw, request)
    except ValueError as error:
        issues.append(str(error))
    return result, issues


def wait_until(deadline):
    while time.time() < deadline:
        time.sleep(min(10, max(0, deadline - time.time())))


def read_job(project, job, request, attempts, plan, key, completed):
    folder = OUT / 'calls' / job['name']
    ledger = OUT / f'{project}_attempts.jsonl'
    while True:
        not_before = 0
        if folder.exists():
            if json.loads((folder / 'request.json').read_text()) != request:
                raise ValueError('Saved request differs from plan.')
            if (folder / 'raw_response.json').exists():
                result, issues = parse_answers(json.loads((folder / 'raw_response.json').read_text()), request)
                if (folder / 'result.json').exists():
                    if result != json.loads((folder / 'result.json').read_text()):
                        raise ValueError('Saved result differs from raw response.')
                else:
                    save_json(folder / 'result.json', result)
                    save_json(folder / 'checks.json', {'literal_validation_issues': issues,
                              'answers_repaired': False, 'clinical_entailment_validated': False})
                return result, issues
            error_path = folder / 'error.json'
            error = json.loads(error_path.read_text()) if error_path.exists() else {}
            related = [a for a in attempts if a['name'] == job['name']]
            if error.get('http_status') not in [500, 503] or not related:
                raise RuntimeError('Incomplete, quota or connection error preserved; no ambiguous retry.')
            if len(related) >= MAX_JOB_ATTEMPTS:
                raise RuntimeError('Temporary server error retry limit reached for this request.')
            if len(attempts) >= plan['budgets'][project]:
                raise RuntimeError('User request allocation reached, including failed attempts.')
            cooldown = min(60 * 2 ** (len(related) - 1), 480)
            not_before = time.time() + cooldown
            archive = OUT / 'failed_attempts' / project / f"{job['name']}_{len(attempts):04d}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            save_json(folder / 'recovery.json', {'http_status': error['http_status'],
                      'retry_not_before_epoch': not_before, 'cooldown_seconds': cooldown,
                      'original_name': job['name'], 'request_unchanged': True})
            folder.rename(archive)
            save_json(OUT / f'{project}_status.json', {'state': 'cooling_down',
                'completed_requests': completed, 'attempts': len(attempts),
                'retry_request': job['name'], 'retry_not_before_epoch': not_before})
            print(f'{project}: preserved HTTP {error["http_status"]}; waiting {cooldown}s before retrying {job["name"]}.', flush=True)
        if len(attempts) >= plan['budgets'][project]:
            raise RuntimeError('User request allocation reached, including failed attempts.')
        for recovery_file in (OUT / 'failed_attempts' / project).glob(f"{job['name']}_*/recovery.json"):
            not_before = max(not_before, json.loads(recovery_file.read_text())['retry_not_before_epoch'])
        wait_until(max(not_before, attempts[-1]['started_epoch'] + INTERVAL if attempts else 0))
        folder.mkdir(parents=True)
        save_json(folder / 'request.json', request)
        entry = {'name': job['name'], 'started_epoch': time.time(), 'started_at_utc': now(),
                 'credential_variable': PROJECTS[project], 'reserved_input_tokens': 15000}
        with ledger.open('a') as stream:
            stream.write(json.dumps(entry) + '\n')
        attempts.append(entry)
        try:
            raw = call_gemini(request, key, DEFAULT_MODEL, folder)
        except RuntimeError:
            error_path = folder / 'error.json'
            error = json.loads(error_path.read_text()) if error_path.exists() else {}
            if error.get('http_status') in [500, 503]:
                continue
            raise
        result, issues = parse_answers(raw, request)
        save_json(folder / 'result.json', result)
        save_json(folder / 'checks.json', {'literal_validation_issues': issues,
                  'answers_repaired': False, 'clinical_entailment_validated': False})
        return result, issues


def run_project(project, plan):
    key = read_key(PROJECTS[project])
    ledger = OUT / f'{project}_attempts.jsonl'
    attempts = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    completed = 0
    failed_calibrations = 0
    try:
        for job in [job for job in plan['jobs'] if job['project'] == project]:
            folder = OUT / 'calls' / job['name']
            request = json.loads((OUT / 'prepared' / f"{job['name']}.json").read_text())
            if job['kind'] == 'calibration' and (folder / 'error.json').exists() and not (folder / 'raw_response.json').exists():
                # Preserve the failed diagnostic and its budget entry; do not retry it.
                failed_calibrations += 1
                continue
            result, issues = read_job(project, job, request, attempts, plan, key, completed)
            if job['kind'] == 'calibration':
                if not (folder / 'calibration.json').exists():
                    example = job['expected']
                    expected = {q['qid']: q['expected'] for q in example['questions']}
                    checks = [{'qid': a['qid'], 'answer': a['answer'],
                               'passed': normalize(a['answer']) in [normalize(v) for v in example.get('acceptable_answers', {}).get(a['qid'], [expected[a['qid']]])]}
                              for a in result['answers']]
                    save_json(folder / 'calibration.json', {'checks': checks, 'diagnostic_only': True})
            completed += 1
            save_json(OUT / f'{project}_status.json', {'state': 'running', 'completed_requests': completed,
                'target_requests': plan['budgets'][project], 'attempts': len(attempts), 'updated_at_utc': now()})
            print(f'{project}: {completed}/{plan["budgets"][project]} complete', flush=True)
        save_json(OUT / f'{project}_status.json', {'state': 'complete', 'completed_requests': completed,
            'failed_calibrations': failed_calibrations, 'attempts': len(attempts)})
        return True
    except Exception as error:
        save_json(OUT / f'{project}_status.json', {'state': 'stopped', 'completed_requests': completed,
            'attempts': len(attempts), 'reason': str(error).replace(key, '[REDACTED]')})
        print(f'{project}: stopped; responses preserved. No extra calls or project switching.', flush=True)
        return False


def score_rows(rows):
    summary = {}
    for mode in ['image_only', 'rag']:
        group = [row for row in rows if row['mode'] == mode]
        result = {'questions': len(group), 'unknown_rate': sum(row['status'] == 'unknown' for row in group) / len(group)}
        for kind in ['yes_no', 'open', 'all']:
            selected = [row for row in group if kind == 'all' or row['type'] == kind]
            result[kind] = {'questions': len(selected),
                'exact_match': sum(row['exact_match'] for row in selected) / len(selected) if selected else None,
                'token_f1': sum(row['token_f1'] for row in selected) / len(selected) if selected else None}
        summary[mode] = result
    return summary


def summarize(plan):
    rows, hashes, issues = [], {}, []
    cases = {case['case']: case for case in plan['cases']}
    for job in plan['jobs']:
        folder = OUT / 'calls' / job['name']
        request = json.loads((OUT / 'prepared' / f"{job['name']}.json").read_text())
        if request != json.loads((folder / 'request.json').read_text()):
            raise ValueError('Actual request changed.')
        if job['kind'] == 'calibration' and (folder / 'error.json').exists() and not (folder / 'raw_response.json').exists():
            issues.append({'request': job['name'], 'issue': 'Calibration request failed; no response saved and no retry made.'})
            continue
        result, flags = parse_answers(json.loads((folder / 'raw_response.json').read_text()), request)
        if result != json.loads((folder / 'result.json').read_text()):
            raise ValueError('Saved answers changed.')
        hashes[str((folder / 'raw_response.json').relative_to(ROOT))] = digest(folder / 'raw_response.json')
        issues.extend({'request': job['name'], 'issue': flag} for flag in flags)
        if job['kind'] != 'main':
            continue
        truth = {q['qid']: q for q in cases[job['case']]['qa']}
        for answer in result['answers']:
            gold = truth[answer['qid']]
            kind = 'yes_no' if normalize(gold['answer']) in ['yes', 'no'] else 'open'
            rows.append({'case': job['case'], 'mode': job['mode'], 'project': job['project'],
                'qid': answer['qid'], 'question': gold['question'], 'gold_answer': gold['answer'],
                **answer, 'type': kind, 'binary_answer_form_invalid': kind == 'yes_no' and answer['status'] == 'answered' and normalize(answer['answer']) not in ['yes', 'no'],
                **score_answer(answer['answer'], gold['answer'], answer['status'] == 'unknown')})
    expected = 2 * sum(len(case['qa']) for case in plan['cases'])
    if len(rows) != expected or len({(r['case'], r['mode'], r['qid']) for r in rows}) != expected:
        raise ValueError('Incomplete answer coverage.')
    verify_sources()
    target = OUT / 'comparison'
    target.mkdir()
    save_json(target / 'answers.json', rows)
    with (target / 'answers.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    save_json(target / 'summary.json', {'images': 300, 'descriptions': 600, 'answer_records': len(rows),
        'model': DEFAULT_MODEL, 'metrics': score_rows(rows), 'literal_validation_issues': issues,
        'invalid_binary_answer_forms': sum(r['binary_answer_form_invalid'] for r in rows),
        'all_600_main_responses_complete': True, 'human_validation': False, 'answers_repaired': False,
        'interpretation': 'AI-extracted description-to-QA proxy. Question-level averages; unknown scores zero. Known reader errors and incomplete annotations limit interpretation. Not clinical accuracy.',
        'raw_response_sha256': hashes, 'plan_sha256': digest(OUT / 'plan.json')})
    total_attempts = sum(len((OUT / f'{project}_attempts.jsonl').read_text().splitlines()) for project in PROJECTS)
    save_json(OUT / 'status.json', {'state': 'complete_and_scored', 'main_responses': 600,
              'planned_requests': 606, 'total_attempts': total_attempts, 'updated_at_utc': now()})


def backup():
    archive = ROOT / 'data/experiment_archive/test_reader_evaluation_300.zip'
    if archive.exists():
        archive = archive.with_name(f'{archive.stem}_{time.time_ns()}.zip')
    keys = [read_key(variable).encode() for variable in PROJECTS.values()]
    files = sorted(path for path in OUT.rglob('*') if path.is_file() and path.name != 'run.lock')
    hashes = {}
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for path in files:
            content = path.read_bytes()
            if any(key in content for key in keys):
                raise ValueError('Credential detected in output; backup stopped.')
            name = str(path.relative_to(ROOT)); stream.writestr(name, content); hashes[name] = digest(path)
    import hashlib
    with zipfile.ZipFile(archive) as stream:
        for name, expected in hashes.items():
            if hashlib.sha256(stream.read(name)).hexdigest() != expected:
                raise ValueError('Backup verification failed.')
    save_json(archive.with_name(archive.stem + '_backup.json'), {'archive': str(archive.relative_to(ROOT)),
        'sha256': digest(archive), 'verified_files': len(hashes), 'credentials_included': False, 'created_at_utc': now()})


def run():
    lock = OUT / 'run.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(descriptor, str(os.getpid()).encode()); os.close(descriptor)
    try:
        plan = load_plan()
        if read_key(PROJECTS['project_1']) == read_key(PROJECTS['project_2']):
            raise ValueError('Expected two distinct project credentials.')
        save_json(OUT / 'status.json', {'state': 'running', 'pid': os.getpid(), 'started_at_utc': now(), 'budgets': BUDGETS})
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_project, project, plan) for project in PROJECTS]
            complete = [future.result() for future in futures]
        if all(complete):
            summarize(plan)
        else:
            save_json(OUT / 'status.json', {'state': 'incomplete_no_comparison', 'updated_at_utc': now()})
        backup()
    finally:
        lock.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    args = parser.parse_args()
    {'prepare': prepare, 'run': run}[args.action]()
