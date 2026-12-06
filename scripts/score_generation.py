"""Compare the 50-image run only after all 100 responses pass verification."""

import csv
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from describe_image import ROOT, digest, save_json
from evaluate_generation import OUT, load_plan, validate_response


METRICS = ["open_answer_phrase_coverage", "open_answer_token_precision",
           "open_answer_token_recall", "open_answer_token_f1"]


def tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).lower(), flags=re.UNICODE)


def lexical_scores(description, pairs):
    answers = sorted({" ".join(tokens(q["answer"])) for q in pairs
                      if q["answer"].strip().lower() not in ["yes", "no"]} - {""})
    if not answers:
        return {**{key: None for key in METRICS}, "unique_open_answers": 0, "matched_open_answers": []}
    normalized = " " + " ".join(tokens(description)) + " "
    matched = [answer for answer in answers if " " + answer + " " in normalized]
    expected = set(" ".join(answers).split())
    predicted = set(tokens(description))
    common = expected & predicted
    precision = len(common) / len(predicted) if predicted else 0
    recall = len(common) / len(expected)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"open_answer_phrase_coverage": len(matched) / len(answers),
            "open_answer_token_precision": precision, "open_answer_token_recall": recall,
            "open_answer_token_f1": f1, "unique_open_answers": len(answers), "matched_open_answers": matched}


def verified_outputs():
    marker = OUT / "verification.json"
    if not marker.exists():
        raise ValueError("Comparison is blocked until all 100 responses pass verification.")
    verification = json.loads(marker.read_text())
    if verification.get("completed_responses") != 100 or verification.get("paired_images") != 50:
        raise ValueError("Comparison requires 100 verified responses for 50 images.")
    for name, expected in verification["artifact_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"A verified output changed: {name}")
    plan = load_plan()
    outputs = {}
    for job in plan["jobs"]:
        outputs[(job["case"], job["mode"])] = validate_response(job, plan)
    if len(outputs) != 100:
        raise ValueError("Missing or duplicate paired outputs.")
    return plan, verification, outputs


def main():
    plan, verification, outputs = verified_outputs()
    target = OUT / "comparison"
    if target.exists():
        raise FileExistsError("The comparison already exists; nothing was overwritten.")
    # Hidden query annotations are first loaded after the complete verification gate.
    annotation_path = ROOT / "data/plip_full/analysis/validation_annotations_offline.jsonl"
    annotations = {r["image_id"]: r["qa_pairs"] for r in map(json.loads, annotation_path.read_text().splitlines())}
    rows, detailed = [], []
    for case in plan["cases"]:
        pairs = annotations[case["image_id"]]
        for mode in ["image_only", "rag"]:
            result = outputs[(case["case"], mode)]
            scores = lexical_scores(result["description"], pairs)
            rows.append({"case": case["case"], "image_id": case["image_id"], "mode": mode,
                         **{k: scores[k] for k in METRICS + ["unique_open_answers"]},
                         "matched_open_answer_count": len(scores["matched_open_answers"]),
                         "description_words": len(result["description"].split()),
                         "prompt_tokens": result["usage"]["promptTokenCount"],
                         "output_tokens": result["usage"]["candidatesTokenCount"],
                         "total_tokens": result["usage"]["totalTokenCount"]})
            detailed.append({"case": case["case"], "image_id": case["image_id"], "mode": mode,
                             "description": result["description"], "query_qa": pairs, **scores})
    stats = {}
    for metric in METRICS:
        paired = [[next(r[metric] for r in rows if r["case"] == c["case"] and r["mode"] == mode)
                   for mode in ["image_only", "rag"]] for c in plan["cases"]]
        values = np.asarray([v for v in paired if all(x is not None for x in v)], dtype=float)
        if not len(values):
            stats[metric] = {"images_scored": 0}
            continue
        delta = values[:, 1] - values[:, 0]
        rng = np.random.default_rng(20261210)
        samples = rng.integers(0, len(delta), size=(2000, len(delta)))
        interval = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
        stats[metric] = {"images_scored": len(delta), "image_only_mean": float(values[:, 0].mean()),
                         "rag_mean": float(values[:, 1].mean()), "paired_mean_difference": float(delta.mean()),
                         "paired_image_bootstrap_95_interval": list(map(float, interval)),
                         "rag_higher": int((delta > 1e-12).sum()), "tied": int((np.abs(delta) <= 1e-12).sum()),
                         "rag_lower": int((delta < -1e-12).sum())}
    usage = {mode: {k: sum(r[k] for r in rows if r["mode"] == mode)
                    for k in ["prompt_tokens", "output_tokens", "total_tokens"]} for mode in ["image_only", "rag"]}
    report = {"images": 50, "descriptions": 100, "model": plan["model"], "metrics": stats, "usage": usage,
              "verification_sha256": digest(OUT / "verification.json"), "plan_sha256": digest(OUT / "plan.json"),
              "annotation_sha256": digest(annotation_path), "scoring_script_sha256": digest(__file__),
              "test_set_evaluated": False, "new_judge_requests": 0, "expert_evaluation": False,
              "interpretation": "Literal annotation overlap only. These metrics are not clinical accuracy, factual precision, entailment, or a complete description-quality score. Negative findings, synonyms and missing annotations are not resolved."}
    target.mkdir()
    save_json(target / "summary.json", report)
    save_json(target / "case_details.json", detailed)
    with (target / "per_case.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = ["# Fixed 50-image generation comparison", "", report["interpretation"], "",
            "All 100 responses passed the verification gate before hidden annotations were loaded or scores calculated.", "",
            "| Lexical metric | Images | Image only | RAG | Paired difference | 95% image-bootstrap interval |",
            "| --- | ---: | ---: | ---: | ---: | --- |"]
    for metric, result in stats.items():
        if result["images_scored"]:
            low, high = result["paired_image_bootstrap_95_interval"]
            text.append(f"| {metric} | {result['images_scored']} | {result['image_only_mean']:.4f} | {result['rag_mean']:.4f} | {result['paired_mean_difference']:+.4f} | [{low:+.4f}, {high:+.4f}] |")
    text += ["", "Metrics are macro-averaged over images with at least one nonempty open answer. Repeated normalized answers are deduplicated. Yes/no Q/A are excluded from lexical scores. Phrase matches use complete normalized token sequences. Token precision/recall/F1 use unique word sets with no stemming, stopword removal, synonym expansion or negation interpretation.",
             "", "A lexical match does not establish that the description asserts the right fact. Missing annotation overlap does not imply an invented statement. Bootstrap intervals describe image-sampling variation for these scores; they do not address label validity, patient independence, generation randomness or clinical accuracy.",
             "", "The sample excludes prior development/pilot images and known overlap. It does not represent the full validation set without qualification. The ten-case qualitative review is kept separate. No test evaluation, additional judge calls or agents were used."]
    (target / "README.md").write_text("\n".join(text) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
