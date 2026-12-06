"""Run and verify the fixed 50-image validation generation comparison."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from describe_image import DEFAULT_MODEL, ROOT, build_request, description_text, digest, load_retrieval, save_json


OUT = ROOT / "data/generation_evaluation_50"
SEED = 20261207
MIN_INTERVAL = 10.0
TOKEN_RESERVATION = 30000
TOKEN_WINDOW_BUDGET = 200000
MAX_ATTEMPTS = 105


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    if OUT.exists():
        raise FileExistsError("The 50-image experiment already exists; nothing was overwritten.")
    queries = {r["image_id"]: r for r in lines(ROOT / "data/plip_full/validation_queries.jsonl")}
    metadata = lines(ROOT / "data/full_validation_evaluation/queries.jsonl")
    prior = {c["image_id"] for c in json.loads((ROOT / "data/generation_comparison/plan.json").read_text())["cases"]}
    eligible = sorted(r["image_id"] for r in metadata if r["image_id"] not in prior
                      and not any(r[k] for k in ["development_query", "exact_training_overlap", "known_visual_overlap"]))
    selected = random.Random(SEED).sample(eligible, 50)
    training = {r["image_id"]: r for r in lines(ROOT / "data/prepared/train/records.jsonl")}
    run = ROOT / "data/multiview_comparison/biomedclip_global_local"
    summary = json.loads((run / "summary.json").read_text())
    if digest(run / "results.jsonl") != summary["artifact_sha256"]["results.jsonl"]:
        raise ValueError("Saved retrieval rankings changed.")
    ranked = {r["image_id"]: r for r in lines(run / "results.jsonl")}
    prepared = []
    for number, image_id in enumerate(selected, 1):
        query = queries[image_id]
        image = ROOT / query["image_path"]
        if digest(image) != image_id:
            raise ValueError("Query image bytes changed.")
        hits = []
        for rank, hit in enumerate(ranked[image_id]["hits"][:5], 1):
            record = training[hit["image_id"]]
            if record["split"] != "train":
                raise ValueError("Only training references are permitted.")
            hits.append({**hit, "rank": rank, "image_path": record["image_path"], "qa_pairs": record["qa_pairs"]})
        retrieval = {"query_image": str(image), "query_image_id": image_id,
                     "model": summary["model"], "revision": summary["revision"], "collection": summary["collection"],
                     "view_protocol": "global_local_v1", "top_k": 5, "exact_training_overlap": False,
                     "score_formula": "0.5 * global_cosine + 0.5 * mean_best_local_cosine",
                     "source": "Previously verified full-validation retrieval results; unchanged rankings and training Q/A",
                     "hits": hits}
        if len(hits) != 5 or len({h["image_id"] for h in hits}) != 5:
            raise ValueError("Expected five distinct references.")
        prepared.append((number, query, retrieval))
    OUT.mkdir()
    cases, jobs, hashes = [], [], {}
    for number, query, retrieval in prepared:
        folder = OUT / f"image_{number:02d}"
        folder.mkdir()
        save_json(folder / "retrieval.json", retrieval)
        checked = load_retrieval(ROOT / query["image_path"], folder / "retrieval.json", 5)
        hashes[str((folder / "retrieval.json").relative_to(ROOT))] = digest(folder / "retrieval.json")
        hashes[query["image_path"]] = query["image_id"]
        for mode in ["image_only", "rag"]:
            request, meta = build_request(ROOT / query["image_path"], None if mode == "image_only" else checked)
            text_bytes = sum(len(p.get("text", "").encode()) for p in request["contents"][0]["parts"])
            text_bytes += len(json.dumps(request["systemInstruction"]).encode())
            # Deliberate headroom for these figure-sized inputs. This is a scheduling
            # allowance, not an exact tokenizer calculation or a quota guarantee.
            if text_bytes > 20000 or meta["sent_image_size"][0] * meta["sent_image_size"][1] > 2000000:
                raise ValueError("Request exceeds this experiment's conservative preflight size guard.")
            target = folder / f"prepared_{mode}.json"
            save_json(target, request)
            hashes[str(target.relative_to(ROOT))] = digest(target)
            jobs.append({"case": number, "mode": mode, "image_id": query["image_id"], "image_path": query["image_path"],
                         "output_dir": str((folder / mode).relative_to(ROOT)),
                         "prepared_request": str(target.relative_to(ROOT)),
                         "retrieval_json": str((folder / "retrieval.json").relative_to(ROOT)),
                         "sent_image_sha256": meta["sent_image_sha256"], "text_utf8_bytes": text_bytes})
        cases.append({"case": number, "image_id": query["image_id"], "image_path": query["image_path"],
                      "width": query["width"], "height": query["height"], "original_mode": query["original_mode"]})
    random.Random(SEED + 1).shuffle(jobs)
    for name in ["scripts/describe_image.py", "scripts/evaluate_generation.py", "data/plip_full/validation_queries.jsonl",
                 "data/full_validation_evaluation/queries.jsonl", "data/prepared/train/records.jsonl",
                 "data/multiview_comparison/biomedclip_global_local/results.jsonl", "data/generation_comparison/plan.json"]:
        hashes[name] = digest(ROOT / name)
    plan = {"created_at_utc": now(), "seed": SEED, "eligible_images": len(eligible), "model": DEFAULT_MODEL,
            "cases": cases, "jobs": jobs, "max_generation_attempts": MAX_ATTEMPTS,
            "generation_config": request["generationConfig"], "input_sha256": hashes,
            "minimum_seconds_between_starts": MIN_INTERVAL, "input_token_scheduling_reservation": TOKEN_RESERVATION,
            "rolling_input_token_budget": TOKEN_WINDOW_BUDGET,
            "quota_basis": "User-provided AI Studio screenshot: 15 RPM, 250,000 input TPM, 500 RPD. Project-wide remaining quota is not exposed to this runner.",
            "query_annotations_used_for_selection_or_generation": False, "test_set_used": False}
    save_json(OUT / "plan.json", plan)
    save_json(OUT / "status.json", {"state": "prepared", "generation_attempts": 0, "completed_responses": 0})
    print(json.dumps({"selected_images": 50, "eligible_images": len(eligible), "prepared_requests": 100,
                      "max_text_utf8_bytes": max(j["text_utf8_bytes"] for j in jobs), "minimum_start_interval": MIN_INTERVAL}))


def load_plan():
    plan = json.loads((OUT / "plan.json").read_text())
    if len(plan["cases"]) != 50 or len(plan["jobs"]) != 100 or plan["max_generation_attempts"] != MAX_ATTEMPTS:
        raise ValueError("Expected the fixed 50-image, 100-request plan.")
    for name, expected in plan["input_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"A frozen experiment input changed: {name}")
    return plan


def validate_response(job, plan):
    folder = ROOT / job["output_dir"]
    status = json.loads((folder / "status.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    request = json.loads((folder / "request.json").read_text())
    raw = json.loads((folder / "raw_response.json").read_text())
    expected = json.loads((ROOT / job["prepared_request"]).read_text())
    mode = "image_only" if job["mode"] == "image_only" else "retrieval_augmented"
    checks = [status.get("state") == "complete", request == expected,
              result["request_sha256"] == digest(folder / "request.json"),
              result["query_image_id"] == job["image_id"], result["requested_model"] == plan["model"],
              result["generation_config"] == plan["generation_config"], result["mode"] == mode,
              result["reference_count"] == (0 if job["mode"] == "image_only" else 5),
              result["script_sha256"] == plan["input_sha256"]["scripts/describe_image.py"],
              result["sent_image_sha256"] == job["sent_image_sha256"]]
    text = description_text(raw)
    if not all(checks) or text != result["description"] or text != (folder / "description.txt").read_text().strip():
        raise ValueError(f"Response verification failed: {folder}")
    inline = request["contents"][0]["parts"][1]["inlineData"]["data"]
    if hashlib.sha256(base64.b64decode(inline)).hexdigest() != job["sent_image_sha256"]:
        raise ValueError("The response is linked to different image bytes.")
    usage = result.get("usage", {})
    if not all(isinstance(usage.get(k), int) and usage[k] > 0
               for k in ["promptTokenCount", "candidatesTokenCount", "totalTokenCount"]):
        raise ValueError("Missing token usage for completed generation.")
    return result


def wait_seconds(attempts, current):
    if not attempts:
        return 0.0
    wait = max(0.0, attempts[-1]["started_epoch"] + MIN_INTERVAL - current)
    window = [a for a in attempts if current - a["started_epoch"] < 60]
    reserved = sum(max(TOKEN_RESERVATION, a.get("prompt_tokens", 0)) for a in window)
    if reserved + TOKEN_RESERVATION > TOKEN_WINDOW_BUDGET:
        wait = max(wait, min(a["started_epoch"] for a in window) + 60.1 - current)
    return wait


def preserve_transient_failure(job, attempts):
    folder = ROOT / job["output_dir"]
    status = json.loads((folder / "status.json").read_text())
    error_path = folder / "error.json"
    error = json.loads(error_path.read_text()) if error_path.exists() else {}
    failures = OUT / "failed_attempts"
    previous = len(list(failures.glob("attempt_*"))) if failures.exists() else 0
    job_attempts = [a for a in attempts if (a["case"], a["mode"]) == (job["case"], job["mode"])]
    if (status.get("state") != "failed" or error.get("http_status") not in [500, 503]
            or not job_attempts or len(job_attempts) >= 3 or previous >= 5):
        raise RuntimeError("Stopped on a non-retryable, incomplete or repeatedly failing request. No comparison was run.")
    if json.loads((folder / "request.json").read_text()) != json.loads((ROOT / job["prepared_request"]).read_text()):
        raise ValueError("A failed request differs from the frozen payload; it cannot be retried.")
    failures.mkdir(exist_ok=True)
    archive = failures / f"attempt_{job_attempts[-1]['attempt']:03d}"
    folder.rename(archive)
    not_before = max(time.time(), job_attempts[-1]["started_epoch"]) + 60 * 2 ** (len(job_attempts) - 1)
    save_json(archive / "recovery.json", {"http_status": error["http_status"], "retry_not_before_epoch": not_before,
                                         "identical_payload_required": True, "original_output_dir": job["output_dir"]})
    save_json(OUT / "status.json", {"state": "cooling_down_after_transient_error", "failed_case": job["case"],
                                    "generation_attempts": len(attempts), "retry_not_before_epoch": not_before})
    print(f"Preserved HTTP {error['http_status']} attempt; cooling down before retrying case {job['case']} {job['mode']}.", flush=True)
    return not_before


def run():
    plan = load_plan()
    ledger = OUT / "attempts.jsonl"
    attempts = lines(ledger) if ledger.exists() else []
    completed = 0
    for job in plan["jobs"]:
        folder = ROOT / job["output_dir"]
        while True:
            not_before = 0
            if folder.exists():
                status_path = folder / "status.json"
                status = json.loads(status_path.read_text()) if status_path.exists() else {}
                if status.get("state") == "complete":
                    validate_response(job, plan)
                    completed += 1
                    break
                not_before = preserve_transient_failure(job, attempts)
            if len(attempts) >= plan["max_generation_attempts"]:
                raise ValueError("The attempt budget has been reached. No extra request was made.")
            # Also honor a saved cooldown if the process was restarted after archiving.
            for recovery in (OUT / "failed_attempts").glob("attempt_*/recovery.json"):
                value = json.loads(recovery.read_text())
                if value["original_output_dir"] == job["output_dir"]:
                    not_before = max(not_before, value["retry_not_before_epoch"])
            while True:
                current = time.time()
                delay = max(wait_seconds(attempts, current), not_before - current)
                if delay <= 0:
                    break
                time.sleep(min(delay, 30))
            attempt = {"attempt": len(attempts) + 1, "case": job["case"], "mode": job["mode"],
                       "started_epoch": time.time(), "started_at_utc": now()}
            with ledger.open("a") as handle:
                handle.write(json.dumps(attempt) + "\n")
            attempts.append(attempt)
            save_json(OUT / "status.json", {"state": "running", "generation_attempts": len(attempts),
                                            "completed_responses": completed, "last_started": attempt})
            command = [sys.executable, str(ROOT / "scripts/describe_image.py"), str(ROOT / job["image_path"]),
                       "--output-dir", str(folder), "--model", plan["model"]]
            command.extend(["--without-retrieval"] if job["mode"] == "image_only" else
                           ["--retrieval-json", str(ROOT / job["retrieval_json"])])
            process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            if process.returncode != 0:
                save_json(OUT / "status.json", {"state": "stopped_on_error", "generation_attempts": len(attempts),
                    "completed_responses": completed, "failed_job": job})
                # The next loop archives and retries only explicit HTTP 500/503 failures.
                continue
            result = validate_response(job, plan)
            attempt["prompt_tokens"] = result["usage"]["promptTokenCount"]
            completed += 1
            save_json(OUT / "status.json", {"state": "running", "generation_attempts": len(attempts),
                                            "completed_responses": completed, "last_completed": job})
            print(f"Verified {completed}/100: case {job['case']} {job['mode']}", flush=True)
            break
    verify()


def verify():
    plan = load_plan()
    results = [validate_response(job, plan) for job in plan["jobs"]]
    if len(results) != 100:
        raise ValueError("All 100 responses must pass before comparison.")
    pairs = {}
    for job, result in zip(plan["jobs"], results):
        pairs.setdefault(job["case"], {})[job["mode"]] = (job, result)
    for modes in pairs.values():
        left, right = [json.loads((ROOT / modes[m][0]["prepared_request"]).read_text()) for m in ["image_only", "rag"]]
        if left["systemInstruction"] != right["systemInstruction"] or left["contents"][0]["parts"][:2] != right["contents"][0]["parts"][:2]:
            raise ValueError("Paired image or instructions differ.")
    attempts = lines(OUT / "attempts.jsonl")
    failed_count = len(list((OUT / "failed_attempts").glob("attempt_*")))
    if (len(attempts) != 100 + failed_count or len(attempts) > MAX_ATTEMPTS
            or len({(a["case"], a["mode"]) for a in attempts}) != 100):
        raise ValueError("Attempt ledger does not match successful responses and preserved failures.")
    gaps = [b["started_epoch"] - a["started_epoch"] for a, b in zip(attempts, attempts[1:])]
    if min(gaps) < MIN_INTERVAL - 0.01:
        raise ValueError("Observed request spacing violated the protocol.")
    usage = {key: sum(r["usage"][key] for r in results)
             for key in ["promptTokenCount", "candidatesTokenCount", "totalTokenCount"]}
    payload = {"verified_at_utc": now(), "completed_responses": 100, "paired_images": 50,
               "all_responses_stop_normally": True, "all_requests_match_frozen_inputs": True,
               "all_descriptions_match_raw_responses": True, "all_pairs_share_image_prompt_and_settings": True,
               "generation_attempts": len(attempts), "transient_retries": failed_count, "minimum_start_gap_seconds": min(gaps),
               "response_model_versions": sorted({r["response_model_version"] for r in results}),
               "usage": usage, "test_set_evaluated": False,
               "artifact_sha256": {str(p.relative_to(ROOT)): digest(p) for p in OUT.rglob("*")
                                   if p.is_file() and p.name not in ["status.json", "verification.json"]}}
    save_json(OUT / "verification.json", payload)
    save_json(OUT / "status.json", {"state": "all_100_verified_comparison_pending", "completed_responses": 100,
                                    "generation_attempts": len(attempts), "paired_images": 50, "test_set_evaluated": False})
    print("All 100 descriptions passed verification. Comparison is now permitted.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "verify"])
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "verify": verify}[args.action]()
