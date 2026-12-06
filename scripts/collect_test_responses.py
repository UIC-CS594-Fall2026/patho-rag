"""Collect frozen test descriptions using two projects, without evaluating them."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import time

from describe_image import DEFAULT_MODEL, ROOT, SYSTEM_PROMPT, USER_PROMPT, build_request, description_text, digest, load_retrieval, save_json


OUT = ROOT / "data/final_test_collection_300"
FREEZE = ROOT / "configs/frozen_system_v1.json"
SEED = 20261211
MIN_INTERVAL = 5.1
TOKEN_WINDOW = 200000
MAX_ATTEMPTS_PER_PROJECT = 330
PROJECTS = {"project_1": "GEMINI_API_KEY", "project_2": "GEMINI_API_KEY_2"}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def read_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def read_key(name, env_file=ROOT / ".env"):
    if os.environ.get(name, "").strip():
        return os.environ[name].strip()
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        field, separator, value = line.partition("=")
        if separator and field.strip() == name:
            values = shlex.split(value, comments=True)
            if len(values) == 1 and values[0].strip():
                return values[0].strip()
    raise ValueError(f"Missing {name}; no key value was logged.")


def check_freeze():
    frozen = json.loads(FREEZE.read_text())
    for name, expected in {**frozen["code_sha256"], **frozen["local_artifact_sha256"]}.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen system artifact changed: {name}")
    gen = frozen["generation"]
    if gen["model"] != DEFAULT_MODEL or gen["system_prompt"] != SYSTEM_PROMPT or gen["user_prompt"] != USER_PROMPT:
        raise ValueError("Generator differs from the frozen system.")
    return frozen


def sample_images(catalog, members, training_ids):
    groups = {}
    for row in members:
        groups.setdefault(row["group_id"], []).append(row)
    excluded = set()
    for group in groups.values():
        if any(set(row["splits"].split(",")) & {"train", "validation"} for row in group):
            excluded.update(row["image_sha256"] for row in group if "test" in row["splits"].split(","))
    tests = {r["sha256"]: r for r in catalog if "test" in r["splits"]}
    eligible = sorted(set(tests) - excluded - training_ids)
    selected = random.Random(SEED).sample(eligible, 300)
    return [tests[key] for key in selected], sorted(set(tests) & excluded), len(eligible)


def prepare():
    if OUT.exists():
        raise FileExistsError("The test collection already exists; nothing was overwritten.")
    frozen = check_freeze()
    keys = [read_key(name) for name in PROJECTS.values()]
    if keys[0] == keys[1]:
        raise ValueError("The two project credentials must be distinct.")
    catalog_path = ROOT / "data/inspection/image_comparison/catalog.json"
    groups_path = ROOT / "data/inspection/image_comparison/final_review/visual_group_members.csv"
    catalog = json.loads(catalog_path.read_text())
    members = list(csv.DictReader(groups_path.open()))
    training = read_lines(ROOT / "data/prepared/train/records.jsonl")
    selected, excluded, eligible_count = sample_images(catalog, members, {r["image_id"] for r in training})
    OUT.mkdir()
    cases = []
    for number, item in enumerate(selected, 1):
        path = ROOT / "data/inspection/image_comparison/images" / item["filename"]
        if digest(path) != item["sha256"]:
            raise ValueError("A selected original test image changed.")
        cases.append({"case": number, "image_id": item["sha256"], "image_path": str(path.relative_to(ROOT)),
                      "project": "project_1" if number % 2 else "project_2",
                      "width": item["width"], "height": item["height"],
                      "source_file": item["source_file"], "source_row": item["source_row"]})
    save_json(OUT / "selection.json", {"seed": SEED, "original_test_images": 858, "eligible_images": eligible_count,
              "known_train_or_validation_related_images_excluded": excluded, "cases": cases,
              "selection_uses_test_answers": False, "exclusions_are_preexisting_visual_groups": True})
    jobs, hashes = [], {}
    from retrieve_image import ImageRetriever

    retriever = ImageRetriever()
    try:
        for case in cases:
            number = case["case"]
            folder = OUT / f"image_{number:03d}"
            folder.mkdir()
            image = ROOT / case["image_path"]
            retrieval = retriever.retrieve(image, top_k=5)
            if retrieval["exact_training_overlap"]:
                raise ValueError("A selected query overlaps training exactly.")
            save_json(folder / "retrieval.json", retrieval)
            checked = load_retrieval(image, folder / "retrieval.json", 5)
            hashes[case["image_path"]] = case["image_id"]
            hashes[str((folder / "retrieval.json").relative_to(ROOT))] = digest(folder / "retrieval.json")
            for mode in ["image_only", "rag"]:
                request, meta = build_request(image, None if mode == "image_only" else checked)
                if request["generationConfig"] != frozen["generation"]["generation_config"]:
                    raise ValueError("Generation settings differ from the freeze.")
                size = meta["sent_image_size"]
                text_bytes = sum(len(p.get("text", "").encode()) for p in request["contents"][0]["parts"])
                text_bytes += len(json.dumps(request["systemInstruction"]).encode())
                # Conservative scheduling headroom, not an exact image-token count.
                reservation = max(15000, text_bytes + 8192 * max(1, math.ceil(size[0] * size[1] / 2000000)))
                if reservation > TOKEN_WINDOW:
                    raise ValueError("Request is too large for this collection's scheduling budget.")
                prepared = folder / f"prepared_{mode}.json"
                save_json(prepared, request)
                hashes[str(prepared.relative_to(ROOT))] = digest(prepared)
                jobs.append({**case, "mode": mode, "output_dir": str((folder / mode).relative_to(ROOT)),
                             "prepared_request": str(prepared.relative_to(ROOT)),
                             "retrieval_json": str((folder / "retrieval.json").relative_to(ROOT)),
                             "sent_image_sha256": meta["sent_image_sha256"], "reserved_input_tokens": reservation})
            if number % 25 == 0:
                print(f"Prepared retrieval and both payloads for {number}/300 test images.", flush=True)
    finally:
        retriever.close()
    random.Random(SEED + 1).shuffle(jobs)
    sources = [FREEZE, catalog_path, groups_path, ROOT / "scripts/collect_test_responses.py", OUT / "selection.json"]
    hashes.update({str(p.relative_to(ROOT)): digest(p) for p in sources})
    plan = {"created_at_utc": timestamp(), "freeze_id": frozen["freeze_id"], "source_commit": frozen["source_commit"],
            "model": frozen["generation"]["model"], "response_model_version": frozen["generation"]["response_model_version_observed_in_validation"],
            "generation_config": frozen["generation"]["generation_config"], "cases": cases, "jobs": jobs,
            "input_sha256": hashes, "minimum_start_interval_per_project": MIN_INTERVAL,
            "rolling_input_scheduling_budget_per_project": TOKEN_WINDOW,
            "max_attempts_per_project": MAX_ATTEMPTS_PER_PROJECT,
            "projects": {name: {"credential_variable": variable, "target_responses": 300,
                                "separate_project_confirmed_by_user": True} for name, variable in PROJECTS.items()},
            "both_conditions_for_each_image_use_same_project": True,
            "test_questions_or_answers_loaded": False, "evaluation_allowed": False,
            "stop_after": "600 technically verified responses and backup; no metrics or content review"}
    save_json(OUT / "plan.json", plan)
    snapshots = OUT / "source_snapshots"
    snapshots.mkdir()
    for path in [ROOT / "scripts/collect_test_responses.py", ROOT / "scripts/describe_image.py", ROOT / "scripts/retrieve_image.py", FREEZE]:
        (snapshots / path.name).write_bytes(path.read_bytes())
    for project in PROJECTS:
        save_json(OUT / f"{project}_status.json", {"state": "prepared", "completed_responses": 0, "attempts": 0})
    save_json(OUT / "status.json", {"state": "prepared", "target_responses": 600, "evaluation_run": False})
    print("All 600 request payloads saved before generation. No test answers were loaded.", flush=True)


def load_plan():
    plan = json.loads((OUT / "plan.json").read_text())
    if len(plan["cases"]) != 300 or len(plan["jobs"]) != 600 or plan["evaluation_allowed"]:
        raise ValueError("Expected the collection-only 300-image plan.")
    for name, expected in plan["input_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"A frozen collection input changed: {name}")
    for project in PROJECTS:
        assigned = [j for j in plan["jobs"] if j["project"] == project]
        if len(assigned) != 300 or len({j["image_id"] for j in assigned}) != 150:
            raise ValueError("Expected 150 paired images per project.")
    return plan


def validate_response(job, plan):
    folder = ROOT / job["output_dir"]
    status = json.loads((folder / "status.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    request = json.loads((folder / "request.json").read_text())
    raw = json.loads((folder / "raw_response.json").read_text())
    text = description_text(raw)
    expected_mode = "image_only" if job["mode"] == "image_only" else "retrieval_augmented"
    valid = [status.get("state") == "complete", request == json.loads((ROOT / job["prepared_request"]).read_text()),
             result["request_sha256"] == digest(folder / "request.json"), result["query_image_id"] == job["image_id"],
             result["requested_model"] == plan["model"], result["response_model_version"] == plan["response_model_version"],
             result["generation_config"] == plan["generation_config"], result["mode"] == expected_mode,
             result["reference_count"] == (0 if job["mode"] == "image_only" else 5),
             result["sent_image_sha256"] == job["sent_image_sha256"],
             text == result["description"] == (folder / "description.txt").read_text().strip()]
    encoded = request["contents"][0]["parts"][1]["inlineData"]["data"]
    valid.append(hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest() == job["sent_image_sha256"])
    usage = result.get("usage", {})
    valid.append(usage == raw.get("usageMetadata"))
    valid.append(all(isinstance(usage.get(k), int) and usage[k] > 0 for k in ["promptTokenCount", "candidatesTokenCount", "totalTokenCount"]))
    if not all(valid):
        raise ValueError(f"Technical response check failed for case {job['case']} {job['mode']}.")
    return result


def wait_seconds(attempts, reservation, current):
    if not attempts:
        return 0.0
    delay = max(0.0, attempts[-1]["started_epoch"] + MIN_INTERVAL - current)
    active = [a for a in attempts if current - a["started_epoch"] < 60]
    total = sum(max(a["reserved_input_tokens"], a.get("prompt_tokens", 0)) for a in active)
    if total + reservation > TOKEN_WINDOW:
        delay = max(delay, min(a["started_epoch"] for a in active) + 60.1 - current)
    return delay


def preserve_failure(job, attempts):
    folder = ROOT / job["output_dir"]
    error_path = folder / "error.json"
    error = json.loads(error_path.read_text()) if error_path.exists() else {}
    status_path = folder / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    failures = OUT / "failed_attempts" / job["project"]
    previous = len(list(failures.glob("attempt_*"))) if failures.exists() else 0
    related = [a for a in attempts if (a["case"], a["mode"]) == (job["case"], job["mode"])]
    if status.get("state") != "failed" or error.get("http_status") not in [500, 503] or not related or len(related) >= 3 or previous >= 30:
        raise RuntimeError(f"{job['project']} stopped on quota, non-transient, incomplete or repeated failure. No project switching or evaluation.")
    if json.loads((folder / "request.json").read_text()) != json.loads((ROOT / job["prepared_request"]).read_text()):
        raise ValueError("Failed request differs from the frozen payload.")
    failures.mkdir(parents=True, exist_ok=True)
    archived = failures / f"attempt_{related[-1]['attempt']:03d}"
    folder.rename(archived)
    deadline = time.time() + 30 * 2 ** (len(related) - 1)
    save_json(archived / "recovery.json", {"retry_not_before_epoch": deadline,
              "original_output_dir": job["output_dir"], "http_status": error["http_status"]})
    return deadline


def run_project(project, plan, key):
    ledger = OUT / f"{project}_attempts.jsonl"
    attempts = read_lines(ledger) if ledger.exists() else []
    completed = 0
    state_path = OUT / f"{project}_status.json"
    try:
        for job in [j for j in plan["jobs"] if j["project"] == project]:
            folder = ROOT / job["output_dir"]
            while True:
                not_before = 0.0
                if folder.exists():
                    status_path = folder / "status.json"
                    status = json.loads(status_path.read_text()) if status_path.exists() else {}
                    if status.get("state") == "complete":
                        validate_response(job, plan)
                        route_path = folder / "project.json"
                        if not route_path.exists():
                            related = [a for a in attempts if (a["case"], a["mode"]) == (job["case"], job["mode"])]
                            if not related:
                                raise ValueError("Completed output has no project attempt record.")
                            save_json(route_path, {"project": project, "credential_variable": PROJECTS[project],
                                                   "attempt": related[-1]["attempt"], "no_key_value_recorded": True})
                        elif json.loads(route_path.read_text())["project"] != project:
                            raise ValueError("Completed output belongs to another project.")
                        completed += 1
                        break
                    not_before = preserve_failure(job, attempts)
                    save_json(state_path, {"state": "cooling_down", "completed_responses": completed,
                                           "attempts": len(attempts), "retry_not_before_epoch": not_before})
                    print(f"{project}: preserved transient failure; cooling down.", flush=True)
                if len(attempts) >= MAX_ATTEMPTS_PER_PROJECT:
                    raise RuntimeError("Project attempt budget reached.")
                for f in (OUT / "failed_attempts" / project).glob("attempt_*/recovery.json"):
                    recovery = json.loads(f.read_text())
                    if recovery["original_output_dir"] == job["output_dir"]:
                        not_before = max(not_before, recovery["retry_not_before_epoch"])
                while True:
                    current = time.time()
                    delay = max(wait_seconds(attempts, job["reserved_input_tokens"], current), not_before - current)
                    if delay <= 0:
                        break
                    time.sleep(min(delay, 20))
                attempt = {"attempt": len(attempts) + 1, "project": project, "case": job["case"], "mode": job["mode"],
                           "started_epoch": time.time(), "started_at_utc": timestamp(),
                           "reserved_input_tokens": job["reserved_input_tokens"]}
                with ledger.open("a") as handle:
                    handle.write(json.dumps(attempt) + "\n")
                attempts.append(attempt)
                save_json(state_path, {"state": "running", "completed_responses": completed, "attempts": len(attempts)})
                command = [sys.executable, str(ROOT / "scripts/describe_image.py"), str(ROOT / job["image_path"]),
                           "--output-dir", str(folder), "--model", plan["model"]]
                command.extend(["--without-retrieval"] if job["mode"] == "image_only" else
                               ["--retrieval-json", str(ROOT / job["retrieval_json"])])
                environment = {k: v for k, v in os.environ.items() if k not in PROJECTS.values()}
                environment["GEMINI_API_KEY"] = key
                process = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
                if process.returncode != 0:
                    continue
                result = validate_response(job, plan)
                attempt["prompt_tokens"] = result["usage"]["promptTokenCount"]
                save_json(folder / "project.json", {"project": project, "credential_variable": PROJECTS[project],
                                                     "attempt": attempt["attempt"], "no_key_value_recorded": True})
                completed += 1
                save_json(state_path, {"state": "running", "completed_responses": completed, "attempts": len(attempts)})
                print(f"{project}: verified {completed}/300 (case {job['case']} {job['mode']}).", flush=True)
                break
        save_json(state_path, {"state": "complete", "completed_responses": completed, "attempts": len(attempts)})
        return True
    except Exception as error:
        save_json(state_path, {"state": "stopped", "completed_responses": completed, "attempts": len(attempts),
                              "reason": str(error).replace(key, "[REDACTED]")})
        print(f"{project}: stopped. Inspect its saved status; no evaluation was run.", flush=True)
        return False


def run():
    plan = load_plan()
    keys = {project: read_key(variable) for project, variable in PROJECTS.items()}
    if len(set(keys.values())) != 2:
        raise ValueError("Expected two distinct credentials.")
    save_json(OUT / "status.json", {"state": "collecting", "target_responses": 600, "evaluation_run": False})
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_project, project, plan, keys[project]) for project in PROJECTS]
        finished = [f.result() for f in futures]
    if not all(finished):
        save_json(OUT / "status.json", {"state": "collection_incomplete", "evaluation_run": False})
        raise RuntimeError("One or more projects stopped; completed outputs are preserved. No evaluation was run.")
    verify()


def verify():
    plan = load_plan()
    results = {(j["case"], j["mode"]): validate_response(j, plan) for j in plan["jobs"]}
    if len(results) != 600:
        raise ValueError("Expected 600 unique completed responses.")
    for case in plan["cases"]:
        number = case["case"]
        folder = OUT / f"image_{number:03d}"
        left, right = [json.loads((folder / f"prepared_{mode}.json").read_text()) for mode in ["image_only", "rag"]]
        if left["systemInstruction"] != right["systemInstruction"] or left["contents"][0]["parts"][:2] != right["contents"][0]["parts"][:2]:
            raise ValueError("Paired images or instructions differ.")
        for mode in ["image_only", "rag"]:
            if json.loads((folder / mode / "project.json").read_text())["project"] != case["project"]:
                raise ValueError("A pair was routed to different projects.")
    projects = {}
    for project in PROJECTS:
        attempts = read_lines(OUT / f"{project}_attempts.jsonl")
        failures = list((OUT / "failed_attempts" / project).glob("attempt_*"))
        if len(attempts) != 300 + len(failures) or len(attempts) > MAX_ATTEMPTS_PER_PROJECT:
            raise ValueError("Project ledger does not match its completed and failed attempts.")
        gaps = [b["started_epoch"] - a["started_epoch"] for a, b in zip(attempts, attempts[1:])]
        if min(gaps) < MIN_INTERVAL - 0.01:
            raise ValueError("Project request spacing violated the protocol.")
        projects[project] = {"completed_responses": 300, "attempts": len(attempts), "preserved_transient_failures": len(failures),
                             "minimum_start_gap_seconds": min(gaps),
                             "maximum_rolling_minute_attempts": max(sum(0 <= a["started_epoch"] - b["started_epoch"] < 60 for b in attempts) for a in attempts)}
    verification = {"verified_at_utc": timestamp(), "paired_images": 300, "completed_responses": 600,
                    "all_responses_stop_normally": True, "all_payloads_match_frozen_requests": True,
                    "all_pairs_use_same_image_model_prompt_and_project": True,
                    "response_model_version": plan["response_model_version"], "projects": projects,
                    "test_questions_or_answers_loaded": False, "evaluation_run": False,
                    "content_quality_review_run": False,
                    "artifact_sha256": {str(f.relative_to(ROOT)): digest(f) for f in OUT.rglob("*")
                                        if f.is_file() and f.suffix != ".log" and f.name not in ["status.json", "verification.json"]}}
    save_json(OUT / "verification.json", verification)
    save_json(OUT / "status.json", {"state": "600_verified_paused_before_evaluation", "completed_responses": 600,
                                    "paired_images": 300, "evaluation_run": False, "await_user_discussion": True})
    print("All 600 responses verified. Stopped before evaluation or content review.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "verify"])
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "verify": verify}[args.action]()
