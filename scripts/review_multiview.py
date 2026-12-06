"""Pool and assess fixed-query multi-view results without changing rankings."""

import argparse
from collections import Counter
import csv
import html
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from compare_multiview import OUT as RUN, ROOT, boxes, read_rgb, pad, MEAN
from compare_retrieval import read_lines
from embed_and_retrieve import checksum, write_json


OUT = RUN / "analysis"
PREVIOUS = ROOT / "data/retrieval_comparison/analysis"
RESULTS = {name: ROOT / "data/retrieval_comparison" / name / "results.jsonl" for name in
           ["plip_crop", "plip_pad", "biomedclip_crop", "plip20_biomedclip_rerank"]}
RESULTS.update({f"{name}_global_local": RUN / f"{name}_global_local/results.jsonl" for name in ["plip", "biomedclip"]})


def prepare():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir()
    old_pool = json.loads((PREVIOUS / "review_pool.json").read_text())
    old_labels = read_lines(PREVIOUS / "judgments.jsonl")
    labels = {(r["query_image_id"], r["reference_image_id"]): r for r in old_labels}
    training = {r["image_id"]: r for r in read_lines(ROOT / "data/prepared/train/records.jsonl")}
    results = {name: {r["image_id"]: r for r in read_lines(path)} for name, path in RESULTS.items()}
    pool, unlabeled = [], []
    for query in old_pool:
        ids = sorted({h["image_id"] for method in results.values() for h in method[query["image_id"]]["hits"][:5]})
        refs = [{"pool_reference": i, "image_id": key, "image_path": training[key]["image_path"],
                 "qa_pairs": [{"question": p["question"], "answer": p["answer"]} for p in training[key]["qa_pairs"]]}
                for i, key in enumerate(ids, 1)]
        query_data = {k: v for k, v in query.items() if k != "references"}
        pool.append({**query_data, "references": refs})
        unlabeled.append({**query_data, "references": [r for r in refs if (query["image_id"], r["image_id"]) not in labels]})
    write_json(OUT / "review_pool.json", pool)
    write_json(OUT / "unlabeled_review_pack.json", unlabeled)
    (OUT / "judgments.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old_labels))
    write_json(OUT / "pool_summary.json", {"queries": len(pool), "previous_pairs": len(labels),
                                          "pooled_pairs": sum(len(q["references"]) for q in pool),
                                          "new_pairs": sum(len(q["references"]) for q in unlabeled),
                                          "previous_judgments_sha256": checksum(PREVIOUS / "judgments.jsonl"),
                                          "new_pack_omits_models_ranks_scores_and_overlap": True})
    print((OUT / "pool_summary.json").read_text())


def show(start, stop):
    for query in json.loads((OUT / "unlabeled_review_pack.json").read_text())[start - 1:stop]:
        print(f"\nQUERY {query['review_query']}")
        for pair in query["qa_pairs"]:
            print(f" Q: {pair['question']} -> {pair['answer']}")
        for ref in query["references"]:
            print(f" REF P{ref['pool_reference']}")
            for pair in ref["qa_pairs"]:
                print(f" {pair['question']} -> {pair['answer']}")


def save_batch(rows):
    pack = json.loads((OUT / "unlabeled_review_pack.json").read_text())
    saved = read_lines(OUT / "judgments.jsonl")
    keys = {(r["query_image_id"], r["reference_image_id"]) for r in saved}
    for query_number, position, label, reason in rows:
        query = pack[query_number - 1]
        ref = next(r for r in query["references"] if r["pool_reference"] == position)
        key = (query["image_id"], ref["image_id"])
        assert key not in keys and label in {"0", "1", "2", "U"} and reason.strip()
        keys.add(key)
        saved.append({"review_query": query_number, "validation_query_number": query["validation_query_number"],
                      "query_image_id": key[0], "reference_image_id": key[1], "pool_reference": position,
                      "label": label, "label_origin": "multiview_annotation_review", "rank": None,
                      "assessor": "ChatGPT annotation-based proxy review", "query_evidence": query["qa_pairs"],
                      "reference_evidence": ref["qa_pairs"], "reason": reason})
    temporary = OUT / "judgments.jsonl.tmp"
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in saved))
    temporary.replace(OUT / "judgments.jsonl")
    print(f"Saved {len(rows)} judgments; {len(saved)} total.")


def measure(rows, relevant):
    n = len(rows)
    count = sum(label in relevant for row in rows for label in row)
    unknown = sum(label == "U" for row in rows for label in row)
    success = sum(any(label in relevant for label in row) for row in rows)
    possible = sum(any(label in relevant or label == "U" for label in row) for row in rows)
    first = sum(row[0] in relevant for row in rows)
    first_u = sum(row[0] == "U" for row in rows)
    return {"queries": n, "label_counts": dict(Counter(x for row in rows for x in row)),
            "relevant_pairs_confirmed": count, "unknown_pairs": unknown,
            "precision_at_5": [count / (5 * n), (count + unknown) / (5 * n)],
            "success_queries_confirmed": success, "success_queries_possible": possible,
            "success_at_5": [success / n, possible / n], "first_result_confirmed": first,
            "precision_at_1": [first / n, (first + first_u) / n]}


def evaluate():
    pack = json.loads((OUT / "review_pool.json").read_text())
    rows = read_lines(OUT / "judgments.jsonl")
    labels = {(r["query_image_id"], r["reference_image_id"]): r for r in rows}
    required = {(q["image_id"], r["image_id"]) for q in pack for r in q["references"]}
    assert len(labels) == len(rows) == len(required) and set(labels) == required, "Incomplete or duplicated judgments"
    for query in pack:
        for ref in query["references"]:
            row = labels[(query["image_id"], ref["image_id"])]
            assert row["label"] in {"0", "1", "2", "U"} and row["reason"].strip()
            assert all(e in query["qa_pairs"] for e in row["query_evidence"])
            assert all(e in ref["qa_pairs"] for e in row["reference_evidence"])
    for old in read_lines(PREVIOUS / "judgments.jsonl"):
        assert labels[(old["query_image_id"], old["reference_image_id"])] == old
    metadata = {r["image_id"]: r for r in read_lines(ROOT / "data/plip_full/analysis/query_review_manifest.jsonl")}
    results = {name: {r["image_id"]: r for r in read_lines(path)} for name, path in RESULTS.items()}
    metrics, per_query, changes = {}, [], {}
    for name, rankings in results.items():
        metrics[name] = {}
        for cohort, selected in {
            "all_40": pack,
            "without_known_training_visual_overlap": [q for q in pack if not metadata[q["image_id"]]["known_shared_visual_group"]],
            "known_training_visual_overlap": [q for q in pack if metadata[q["image_id"]]["known_shared_visual_group"]],
        }.items():
            values = [[labels[(q["image_id"], h["image_id"])]["label"] for h in rankings[q["image_id"]]["hits"][:5]] for q in selected]
            metrics[name][cohort] = {"strict": measure(values, {"2"}), "partial_or_strong": measure(values, {"1", "2"})}
        for q in pack:
            hits = rankings[q["image_id"]]["hits"][:5]
            per_query.append({"variant": name, "review_query": q["review_query"], "image_id": q["image_id"],
                              "labels": [labels[(q["image_id"], h["image_id"])]["label"] for h in hits],
                              "reference_ids": [h["image_id"] for h in hits]})
    for name in ["plip", "biomedclip"]:
        old, new = results[f"{name}_crop"], results[f"{name}_global_local"]
        shared = [len({h["image_id"] for h in old[key]["hits"][:5]} & {h["image_id"] for h in new[key]["hits"][:5]}) for key in new]
        changes[name] = {"validation_queries": len(new), "top1_changed": sum(old[k]["hits"][0]["image_id"] != new[k]["hits"][0]["image_id"] for k in new),
                         "top5_set_changed": sum(n != 5 for n in shared), "mean_shared_top5_images": float(np.mean(shared))}
        old_success = {q["review_query"] for q in pack if any(labels[(q["image_id"], h["image_id"])]["label"] == "2" for h in old[q["image_id"]]["hits"][:5])}
        new_success = {q["review_query"] for q in pack if any(labels[(q["image_id"], h["image_id"])]["label"] == "2" for h in new[q["image_id"]]["hits"][:5])}
        changes[name].update({"review_queries_gaining_strong_top5": sorted(new_success - old_success),
                              "review_queries_losing_strong_top5": sorted(old_success - new_success),
                              "review_queries_retaining_strong_top5": sorted(old_success & new_success)})
    summary = {"assessment": "One ChatGPT assessor; annotation-based development proxy, not expert clinical ground truth",
               "queries": len(pack), "pooled_pairs": len(rows), "judgment_origin_counts": dict(Counter(r["label_origin"] for r in rows)),
               "old_judgments_preserved": True, "all_evidence_verified": True, "metrics": metrics,
               "ranking_changes_all_832": changes, "judgments_sha256": checksum(OUT / "judgments.jsonl"),
               "uncertainty": "Bounds allow unknown labels to be relevant; not confidence intervals or assessor-error bounds"}
    write_json(OUT / "metrics.json", summary)
    write_json(OUT / "per_query.json", per_query)
    with (OUT / "judgments.csv").open("w", newline="") as file:
        fields = ["review_query", "query_image_id", "reference_image_id", "label", "label_origin", "reason", "query_evidence", "reference_evidence"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if k.endswith("evidence") else row[k] for k in fields})
    report = ["# Global and local retrieval comparison", "", summary["assessment"], "",
              "The fixed 40-query sample is development data. Only training images are indexed. Validation Q/A were used after ranking for annotation review. Test data were not used.", "",
              "Four vectors per image: one padded full view, three 75%-short-side square windows. Final score is half global cosine and half mean best local cosine. No weights or crop geometry were tuned to labels.", ""]
    report += ["## Main finding", ""]
    for name in ["plip", "biomedclip"]:
        old = metrics[f"{name}_crop"]["all_40"]["strict"]
        new = metrics[f"{name}_global_local"]["all_40"]["strict"]
        old_independent = metrics[f"{name}_crop"]["without_known_training_visual_overlap"]["strict"]
        new_independent = metrics[f"{name}_global_local"]["without_known_training_visual_overlap"]["strict"]
        report += [f"**{name}:** confirmed strong top-five success changes from {old['success_queries_confirmed']}/40 with the crop baseline to {new['success_queries_confirmed']}/40 with global/local. Strong first-result matches change from {old['first_result_confirmed']}/40 to {new['first_result_confirmed']}/40. In the 37-query cohort without known visual overlap, strong top-five success changes from {old_independent['success_queries_confirmed']}/37 to {new_independent['success_queries_confirmed']}/37.", ""]
    report += ["This completed run has mixed results: both models return more strong-or-partial evidence across the top five, but strong first-result relevance falls. More related evidence does not automatically produce a better first result. These small development-sample differences do not establish a general winner. Keep the original baselines. This run tests one crop layout and one fixed fusion rule, not all global/local designs.", ""]
    for cohort, title in [("all_40", "All 40 queries"), ("without_known_training_visual_overlap", "37 queries without known training visual overlap"), ("known_training_visual_overlap", "3 queries with known shared visual content")]:
        report += [f"## {title}", "", "| Method | Strong references | Unknown | Queries with strong top-5 | Strong first result | Strong-or-partial references |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name in RESULTS:
            strict = metrics[name][cohort]["strict"]
            broad = metrics[name][cohort]["partial_or_strong"]
            report.append(f"| {name} | {strict['relevant_pairs_confirmed']}/{strict['queries'] * 5} | {strict['unknown_pairs']} | {strict['success_queries_confirmed']}/{strict['queries']} | {strict['first_result_confirmed']}/{strict['queries']} | {broad['relevant_pairs_confirmed']}/{strict['queries'] * 5} |")
        report += ["", "| Method | Strong Precision@5 bounds | Strong Success@5 bounds | Strong Precision@1 bounds |", "| --- | ---: | ---: | ---: |"]
        for name in RESULTS:
            s = metrics[name][cohort]["strict"]
            bounds = [f"{100*s[key][0]:.1f}% to {100*s[key][1]:.1f}%" for key in ["precision_at_5", "success_at_5", "precision_at_1"]]
            report.append(f"| {name} | {' | '.join(bounds)} |")
        report.append("")
    report += ["Bounds describe unknown-label uncertainty, not statistical confidence. No complete clinical recall or expert-level correctness is claimed.", "",
               "## Changes relative to each model's crop baseline", ""]
    for name, change in changes.items():
        report += [f"**{name}:** top-1 changed for {change['top1_changed']}/832 queries. Mean shared top-five images: {change['mean_shared_top5_images']:.2f}/5. These are ranking changes, not quality scores.", "",
                   f"Fixed-review queries gaining a confirmed strong top-five match: {change['review_queries_gaining_strong_top5']}. Losing one: {change['review_queries_losing_strong_top5']}.", ""]
    report += ["## Runtime", "", "| Model | Training embedding seconds | Validation embedding seconds | Search and independent check seconds |", "| --- | ---: | ---: | ---: |"]
    for name in ["plip", "biomedclip"]:
        run_summary = json.loads((RUN / f"{name}_global_local/summary.json").read_text())
        t = run_summary["embedding_seconds"]
        report.append(f"| {name} | {t['training']:.1f} | {t['validation']:.1f} | {run_summary['verification']['search_and_numpy_check_seconds']:.1f} |")
    report += ["", "CPU, four threads. PLIP timings cover three newly embedded local views; its padded global vectors were reused. BiomedCLIP timings cover all four views. These timings are not an equal-work encoder speed benchmark.", "",
               "## Artifacts and preservation", "", "The original comparison and its judgments remain unchanged. A ZIP backup of prior arrays, rankings, labels, metrics, reports and code is referenced with hashes in ../preservation.json. Source image files remain in their original directories.", "",
               "New embeddings, all 2,599 candidate component scores for every validation query, top-20 distinct-image rankings and verification summaries are in the two model directories. Image orders and exact crop coordinates are in the run root. Raw Q/A remain paired and linked to original image IDs.", "",
               "## Limits", "", "Geometric windows do not detect real panels. They can miss regions between windows or magnify irrelevant tissue. Small source images cannot gain new detail through resizing. Both full views still shrink to 224 x 224. Local MAX_SIM allows a reference crop to match several query crops. The fixed fusion rule may hide a useful global or local match. This is a first controlled comparison, not proof that every global/local design works or fails.", ""]
    (OUT / "report.md").write_text("\n".join(report))
    contributions = []
    training_ids = json.loads((RUN / "training_image_ids.json").read_text())
    validation_ids = json.loads((RUN / "validation_image_ids.json").read_text())
    train_index = {key: i for i, key in enumerate(training_ids)}
    query_index = {key: i for i, key in enumerate(validation_ids)}
    for name in ["plip", "biomedclip"]:
        scores = np.load(RUN / f"{name}_global_local/all_scores.npy")
        for q in pack:
            matrix = scores[query_index[q["image_id"]]]
            global_order = np.argsort(-matrix[:, 0], kind="stable")
            local_order = np.argsort(-matrix[:, 1], kind="stable")
            global_ranks = np.empty(len(training_ids), dtype=int)
            local_ranks = np.empty(len(training_ids), dtype=int)
            global_ranks[global_order] = np.arange(1, len(training_ids) + 1)
            local_ranks[local_order] = np.arange(1, len(training_ids) + 1)
            contributions.append({"model": name, "review_query": q["review_query"], "image_id": q["image_id"],
                                  "hits": [{**h, "label": labels[(q["image_id"], h["image_id"])]["label"],
                                            "global_only_rank": int(global_ranks[train_index[h["image_id"]]]),
                                            "local_only_rank": int(local_ranks[train_index[h["image_id"]]])}
                                           for h in results[f"{name}_global_local"][q["image_id"]]["hits"][:5]]})
    write_json(OUT / "view_contributions.json", contributions)
    gallery(pack, results, labels)
    for name in RESULTS:
        print(name, json.dumps(metrics[name]["all_40"]))


def gallery(pack, results, labels):
    def image_tag(path, caption):
        relative = os.path.relpath(ROOT / path, OUT)
        return f'<figure><img loading="lazy" src="{html.escape(relative)}"><figcaption>{html.escape(caption)}</figcaption></figure>'
    body = ["<h1>Global and local retrieval review</h1><p>Fixed 40-query development sample. Labels: 2 strong, 1 partial, 0 no supported useful relation, U unknown. One ChatGPT annotation-based assessor.</p>"]
    for q in pack:
        body.append(f"<section><h2>Query {q['review_query']}</h2>")
        image, _ = read_rgb(ROOT / q["image_path"])
        views = [pad(image, MEAN)] + [image.crop(box).resize((224, 224), Image.Resampling.BICUBIC) for box in boxes(*image.size)]
        sheet = Image.new("RGB", (4 * 224, 250), "white")
        draw = ImageDraw.Draw(sheet)
        for i, view in enumerate(views):
            sheet.paste(view, (224 * i, 26))
            draw.text((224 * i + 5, 5), "Full padded" if i == 0 else f"Local {i}", fill="black")
        target = OUT / f"views_{q['review_query']:02d}.jpg"
        sheet.save(target, quality=90)
        body.append(image_tag(str(target.relative_to(ROOT)), "Actual model views, before normalization"))
        body.append("<details><summary>Original query Q/A</summary><pre>" + html.escape(json.dumps(q["qa_pairs"], indent=2)) + "</pre></details>")
        refs = {r["image_id"]: r for r in q["references"]}
        for name in RESULTS:
            body.append(f"<h3>{name}</h3><div class='row'>")
            for i, hit in enumerate(results[name][q["image_id"]]["hits"][:5], 1):
                r = refs[hit["image_id"]]
                judgment = labels[(q["image_id"], r["image_id"])]
                body.append("<article>" + image_tag(r["image_path"], f"Rank {i}: label {judgment['label']}") + "<p>" + html.escape(judgment["reason"]) + "</p><details><summary>Original Q/A</summary><pre>" + html.escape(json.dumps(r["qa_pairs"], indent=2)) + "</pre></details>")
                if "global_score" in hit:
                    body.append("<details><summary>View matching scores</summary><pre>" + html.escape(json.dumps(hit, indent=2)) + "</pre></details>")
                body.append("</article>")
            body.append("</div>")
        body.append("</section>")
    (OUT / "review.html").write_text("<!doctype html><meta charset='utf-8'><title>Multi-view retrieval review</title><style>body{font-family:Arial;margin:24px}section{border-top:2px solid #bbb;padding:12px 0}.row{display:flex;gap:12px}article{width:19%}figure{margin:0}img{max-width:100%;max-height:240px;object-fit:contain}pre{white-space:pre-wrap;font-size:12px}p{font-size:14px}</style>" + "\n".join(body))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "evaluate", "show"])
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--stop", type=int, default=40)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "show":
        show(args.start, args.stop)
    else:
        evaluate()
