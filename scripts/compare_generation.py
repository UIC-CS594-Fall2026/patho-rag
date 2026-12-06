"""Run a fixed five-image validation pilot with at most nine new Gemini calls."""

import argparse
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

from describe_image import DEFAULT_MODEL, ROOT, build_request, digest, load_retrieval, save_json


OUT = ROOT / "data/generation_comparison"
FIRST = ROOT / "data/generation_demo/first_rag"
SEED = 20261206


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare():
    if OUT.exists():
        raise FileExistsError("The pilot directory already exists. Existing files were left unchanged.")
    queries = read_lines(ROOT / "data/plip_full/validation_queries.jsonl")
    metadata = {r["image_id"]: r for r in read_lines(ROOT / "data/full_validation_evaluation/queries.jsonl")}
    first_result = json.loads((FIRST / "result.json").read_text())
    first_status = json.loads((FIRST / "status.json").read_text())
    anchor = first_result["query_image_id"]
    if first_status["state"] != "complete" or first_result["requested_model"] != DEFAULT_MODEL:
        raise ValueError("The existing response is not a compatible completed Gemini run.")
    by_id = {r["image_id"]: r for r in queries}
    eligible = sorted(q for q in by_id if q != anchor and not metadata[q]["development_query"]
                      and not metadata[q]["exact_training_overlap"] and not metadata[q]["known_visual_overlap"])
    selected = [anchor] + random.Random(SEED).sample(eligible, 4)
    if any(metadata[q]["exact_training_overlap"] or metadata[q]["known_visual_overlap"] for q in selected):
        raise ValueError("This pilot excludes flagged training-image overlap.")
    anchor_image = ROOT / by_id[anchor]["image_path"]
    anchor_retrieval = load_retrieval(anchor_image, FIRST / "retrieval.json", 5)
    request, _ = build_request(anchor_image, anchor_retrieval)
    if request != json.loads((FIRST / "request.json").read_text()):
        raise ValueError("The existing response used different image bytes, instructions or generation settings.")

    OUT.mkdir()
    jobs = []
    cases = []
    from retrieve_image import ImageRetriever

    retriever = ImageRetriever()
    try:
        for number, image_id in enumerate(selected, 1):
            query = by_id[image_id]
            folder = OUT / f"image_{number:02d}"
            folder.mkdir()
            retrieval = anchor_retrieval if image_id == anchor else retriever.retrieve(ROOT / query["image_path"])
            save_json(folder / "retrieval.json", retrieval)
            if image_id == anchor:
                shutil.copytree(FIRST, folder / "rag")
                save_json(folder / "reuse.json", {"source": str(FIRST.relative_to(ROOT)),
                                                  "source_result_sha256": digest(FIRST / "result.json"),
                                                  "new_generation_calls": 0})
            for mode in ["image_only", "rag"]:
                if image_id == anchor and mode == "rag":
                    continue
                jobs.append({"case": number, "mode": mode, "query_image_id": image_id,
                             "image_path": query["image_path"],
                             "output_dir": str((folder / mode).relative_to(ROOT)),
                             "retrieval_json": str((folder / "retrieval.json").relative_to(ROOT))})
            cases.append({"case": number, "image_id": image_id, "image_path": query["image_path"],
                          "original_mode": query["original_mode"], "width": query["width"], "height": query["height"],
                          "exact_training_overlap": False, "known_visual_overlap": False,
                          "previously_generated_rag_reused": image_id == anchor})
    finally:
        retriever.close()
    random.Random(SEED + 1).shuffle(jobs)
    assert len(jobs) == 9 and len(cases) == 5
    plan = {"seed": SEED, "model": DEFAULT_MODEL, "max_new_requests": 9, "top_k": 5,
            "selection": "One existing smoke-test image plus four seeded random validation images, excluding prior 40-query development cases and known training overlap for the random sample. No answers, retrieval scores or new generation outcomes used for selection.",
            "generation_config": request["generationConfig"], "cases": cases, "jobs": jobs,
            "input_sha256": {"data/plip_full/validation_queries.jsonl": digest(ROOT / "data/plip_full/validation_queries.jsonl"),
                             "data/full_validation_evaluation/queries.jsonl": digest(ROOT / "data/full_validation_evaluation/queries.jsonl"),
                             "scripts/describe_image.py": digest(ROOT / "scripts/describe_image.py")},
            "query_answers_supplied_to_generator": False, "test_set_used": False,
            "human_or_expert_evaluation": False}
    save_json(OUT / "plan.json", plan)
    save_json(OUT / "status.json", {"state": "prepared", "new_requests_attempted": 0,
                                    "reused_responses": 1, "required_responses": 10})
    print(json.dumps({"cases": cases, "new_requests_planned": len(jobs)}, indent=2))


def run():
    plan = json.loads((OUT / "plan.json").read_text())
    if len(plan["jobs"]) != 9 or plan["max_new_requests"] != 9:
        raise ValueError("Expected the fixed nine-request pilot plan.")
    for name, expected in plan["input_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"A frozen pilot input changed: {name}")
    attempts = read_lines(OUT / "attempts.jsonl") if (OUT / "attempts.jsonl").exists() else []
    last_start = None
    for job in plan["jobs"]:
        folder = ROOT / job["output_dir"]
        if folder.exists():
            status = json.loads((folder / "status.json").read_text()) if (folder / "status.json").exists() else {}
            if status.get("state") != "complete":
                raise ValueError(f"An existing run is incomplete. Inspect it before any further calls: {folder}")
            result = json.loads((folder / "result.json").read_text())
            expected_mode = "image_only" if job["mode"] == "image_only" else "retrieval_augmented"
            if (result["query_image_id"] != job["query_image_id"] or result["requested_model"] != plan["model"]
                    or result["generation_config"] != plan["generation_config"] or result["mode"] != expected_mode):
                raise ValueError("An existing result does not match its planned job.")
            continue
        if len(attempts) >= plan["max_new_requests"]:
            raise ValueError("The nine-request budget has been reached.")
        if last_start is not None:
            time.sleep(max(0, 5 - (time.monotonic() - last_start)))
        attempt = {"case": job["case"], "mode": job["mode"], "attempt": len(attempts) + 1}
        with (OUT / "attempts.jsonl").open("a") as handle:
            handle.write(json.dumps(attempt) + "\n")
        attempts.append(attempt)
        command = [sys.executable, str(ROOT / "scripts/describe_image.py"), str(ROOT / job["image_path"]),
                   "--output-dir", str(folder), "--model", plan["model"]]
        if job["mode"] == "image_only":
            command.append("--without-retrieval")
        else:
            command.extend(["--retrieval-json", str(ROOT / job["retrieval_json"])])
        last_start = time.monotonic()
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        save_json(OUT / "status.json", {"state": "running" if completed.returncode == 0 else "stopped_on_error",
                                        "new_requests_attempted": len(attempts), "reused_responses": 1,
                                        "required_responses": 10})
        if completed.returncode != 0:
            raise RuntimeError(f"Stopped on case {job['case']} {job['mode']}. Saved request details are in {folder}. No automatic retry.")
        print(f"Saved case {job['case']} {job['mode']}; {len(attempts)}/9 new requests attempted.", flush=True)
    save_json(OUT / "status.json", {"state": "generation_complete_review_pending", "new_requests_attempted": len(attempts),
                                    "reused_responses": 1, "completed_responses": 10, "test_set_used": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run()
