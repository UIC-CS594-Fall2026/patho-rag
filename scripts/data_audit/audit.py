"""Inspect the downloaded PathVQA files without changing the source data."""

from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import csv
import hashlib
import json
import statistics
import warnings

from PIL import Image
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2] / "data/pathvqa/data"
OUTPUT = Path(__file__).resolve().parents[2] / "data/inspection"
SPLITS = ("train", "validation", "test")


def normalize(text):
    return " ".join(text.lower().split())


def describe(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    return {
        "min": ordered[0],
        "median": statistics.median(ordered),
        "mean": round(statistics.mean(ordered), 2),
        "p95": ordered[int((len(ordered) - 1) * 0.95)],
        "max": ordered[-1],
    }


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    images = {}
    encoded_images = {}
    records = []
    errors = []
    image_warnings = []
    file_stats = []
    split_ids = {split: set() for split in SPLITS}
    split_rows = {split: [] for split in SPLITS}
    nulls = Counter()
    blanks = Counter()
    text_issues = Counter()

    for split in SPLITS:
        for path in sorted(ROOT.glob(f"{split}-*.parquet")):
            parquet = pq.ParquetFile(path)
            if parquet.schema_arrow.names != ["image", "question", "answer"]:
                raise ValueError(f"Unexpected columns in {path}")
            file_stats.append({"file": path.name, "split": split,
                               "rows": parquet.metadata.num_rows,
                               "bytes": path.stat().st_size})
            row_index = 0
            for batch in parquet.iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    image_id = ""
                    image_path = ""
                    image_value = row["image"]
                    if image_value is None or not image_value.get("bytes"):
                        nulls["image"] += 1
                    else:
                        image_path = image_value.get("path") or ""
                        content = image_value["bytes"]
                        encoded_id = hashlib.sha256(content).hexdigest()
                        if encoded_id not in encoded_images:
                            try:
                                with warnings.catch_warnings(record=True) as caught:
                                    warnings.simplefilter("always")
                                    with Image.open(BytesIO(content)) as image:
                                        image.load()
                                        rgb = image.convert("RGB")
                                        digest = hashlib.sha256(str(rgb.size).encode())
                                        digest.update(rgb.tobytes())
                                        image_id = digest.hexdigest()
                                        extrema = rgb.getextrema()
                                        details = {
                                            "image_id": image_id,
                                            "width": rgb.width, "height": rgb.height,
                                            "mode": image.mode, "format": image.format,
                                            "constant_image": all(a == b for a, b in extrema),
                                            "source_file": path.name, "source_row": row_index,
                                            "source_split": split, "source_path": image_path,
                                        }
                                    for warning in caught:
                                        image_warnings.append({"file": path.name,
                                            "row": row_index, "message": str(warning.message)})
                                images.setdefault(image_id, details)
                                encoded_images[encoded_id] = image_id
                            except Exception as error:
                                encoded_images[encoded_id] = ""
                                errors.append({"file": path.name, "row": row_index,
                                               "error": str(error)})
                        image_id = encoded_images[encoded_id]

                    values = {}
                    for field in ("question", "answer"):
                        value = row[field]
                        if value is None:
                            nulls[field] += 1
                            value = ""
                        if not isinstance(value, str):
                            raise TypeError(f"Unexpected {field} type in {path}:{row_index}")
                        if not value.strip():
                            blanks[field] += 1
                        if value != value.strip():
                            text_issues[f"{field}_outer_whitespace"] += 1
                        if any(ord(c) < 32 and c not in "\n\r\t" for c in value):
                            text_issues[f"{field}_control_characters"] += 1
                        values[field] = value

                    answer = normalize(values["answer"])
                    record = {"split": split, "file": path.name, "row": row_index,
                              "image_id": image_id, "image_path": image_path,
                              **values,
                              "answer_type": "yes/no" if answer in {"yes", "no"} else "open"}
                    records.append(record)
                    split_rows[split].append(record)
                    if image_id:
                        split_ids[split].add(image_id)
                    row_index += 1
            if row_index != parquet.metadata.num_rows:
                raise ValueError(f"Row count mismatch in {path}")
        print(f"Read {split}: {len(split_rows[split]):,} rows", flush=True)

    summary = {"files": file_stats, "splits": {}, "nulls": dict(nulls),
               "blank_text": dict(blanks), "text_issues": dict(text_issues),
               "image_decode_errors": errors, "image_decode_warnings": image_warnings}
    for split in SPLITS:
        rows = split_rows[split]
        exact = {(r["image_id"], r["question"], r["answer"]) for r in rows}
        normalized = {(r["image_id"], normalize(r["question"]), normalize(r["answer"])) for r in rows}
        per_image = Counter(r["image_id"] for r in rows)
        unique_per_image = Counter(item[0] for item in exact)
        types = Counter(r["answer_type"] for r in rows)
        summary["splits"][split] = {
            "rows": len(rows), "unique_images": len(split_ids[split]),
            "unique_image_question_answer_pairs": len(exact),
            "repeated_image_question_answer_rows": len(rows) - len(exact),
            "extra_repeats_after_text_normalization": len(exact) - len(normalized),
            "unique_question_strings": len({r["question"] for r in rows}),
            "unique_answer_strings": len({r["answer"] for r in rows}),
            "answer_types": dict(types),
            "yes_no_counts": dict(Counter(normalize(r["answer"]) for r in rows if r["answer_type"] == "yes/no")),
            "qa_rows_per_image": describe(list(per_image.values())),
            "distinct_qa_pairs_per_image": describe(list(unique_per_image.values())),
        }

    questions = Counter(normalize(r["question"]) for r in records)
    answers = Counter(normalize(r["answer"]) for r in records)
    open_answers = Counter(normalize(r["answer"]) for r in records if r["answer_type"] == "open")
    image_questions = defaultdict(set)
    image_qa = defaultdict(list)
    for row in records:
        image_questions[(row["image_id"], normalize(row["question"]))].add(normalize(row["answer"]))
        image_qa[row["image_id"]].append(row)
    multiple_answers = [{"image_id": image_id, "question": question, "answers": sorted(values)}
                        for (image_id, question), values in image_questions.items() if len(values) > 1]
    binary_conflicts = [item for item in multiple_answers if {"yes", "no"} <= set(item["answers"])]
    only_binary = [image_id for image_id, rows in image_qa.items() if all(r["answer_type"] == "yes/no" for r in rows)]
    train_open = {normalize(r["answer"]) for r in split_rows["train"] if r["answer_type"] == "open"}
    answer_overlap = {}
    for split in ("validation", "test"):
        rows = [r for r in split_rows[split] if r["answer_type"] == "open"]
        unseen = [r for r in rows if normalize(r["answer"]) not in train_open]
        answer_overlap[split] = {"open_rows": len(rows), "rows_with_unseen_answer_string": len(unseen),
                                 "examples": list(dict.fromkeys(r["answer"] for r in unseen))[:15]}

    overlap = {}
    shared_examples = []
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = split_ids[left] & split_ids[right]
        overlap[f"{left}_{right}"] = len(shared)
        for image_id in shared:
            shared_examples.append({"splits": [left, right], "image_id": image_id,
                                    "rows": image_qa[image_id]})

    path_ids = defaultdict(set)
    for r in records:
        path_ids[r["image_path"]].add(r["image_id"])
    image_list = list(images.values())
    summary.update({
        "total_rows": len(records), "unique_decoded_images": len(images),
        "unique_encoded_images": len(encoded_images),
        "image_modes": dict(Counter(i["mode"] for i in image_list)),
        "image_formats": dict(Counter(i["format"] for i in image_list)),
        "width": describe([i["width"] for i in image_list]),
        "height": describe([i["height"] for i in image_list]),
        "pixel_count": describe([i["width"] * i["height"] for i in image_list]),
        "constant_images": [i["image_id"] for i in image_list if i["constant_image"]],
        "images_with_short_side_under_100": sum(min(i["width"], i["height"]) < 100 for i in image_list),
        "exact_image_overlap": overlap, "shared_image_examples": shared_examples,
        "filenames_used_for_different_images": sum(len(ids) > 1 for ids in path_ids.values()),
        "images_with_only_yes_no_answers": len(only_binary),
        "image_question_groups_with_multiple_answers": len(multiple_answers),
        "multiple_answer_examples": multiple_answers[:15],
        "yes_no_conflicts": binary_conflicts,
        "question_words": describe([len(r["question"].split()) for r in records]),
        "answer_words": describe([len(r["answer"].split()) for r in records]),
        "open_answer_words": describe([len(r["answer"].split()) for r in records if r["answer_type"] == "open"]),
        "top_questions": questions.most_common(15), "top_answers": answers.most_common(15),
        "top_open_answers": open_answers.most_common(15),
        "open_answer_string_overlap_with_train": answer_overlap,
    })
    write_csv(OUTPUT / "annotations.csv", records)
    manifest = [{**i, "splits": ",".join(s for s in SPLITS if i["image_id"] in split_ids[s]),
                 "qa_rows": len(image_qa[i["image_id"]])} for i in image_list]
    write_csv(OUTPUT / "images.csv", manifest)

    selected = []
    for split in SPLITS:
        selected.append(next(r["image_id"] for r in split_rows[split] if r["image_id"]))
    selected.extend([
        min(image_list, key=lambda i: i["width"] * i["height"])["image_id"],
        max(image_list, key=lambda i: i["width"] * i["height"])["image_id"],
        max(image_qa, key=lambda image_id: len(image_qa[image_id])),
    ])
    for mode in sorted(summary["image_modes"]):
        selected.append(next(i["image_id"] for i in image_list if i["mode"] == mode))
    samples = []
    sample_dir = OUTPUT / "examples"
    sample_dir.mkdir(exist_ok=True)
    for number, image_id in enumerate(dict.fromkeys(selected), start=1):
        details = images[image_id]
        table = pq.read_table(ROOT / details["source_file"])
        source = table.slice(details["source_row"], 1).to_pylist()[0]
        filename = f"example_{number:02d}.png"
        with Image.open(BytesIO(source["image"]["bytes"])) as image:
            image.convert("RGB").save(sample_dir / filename)
        sample = {**details, "preview": filename, "qa_rows": image_qa[image_id]}
        samples.append(sample)
        (sample_dir / f"example_{number:02d}.json").write_text(json.dumps(sample, indent=2) + "\n")
    summary["preview_examples"] = [{"preview": s["preview"], "source_split": s["source_split"],
                                    "width": s["width"], "height": s["height"],
                                    "mode": s["mode"], "qa_rows": len(s["qa_rows"])} for s in samples]
    (OUTPUT / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in ["splits", "total_rows", "unique_decoded_images",
        "unique_encoded_images", "image_modes", "image_formats", "width", "height",
        "exact_image_overlap", "filenames_used_for_different_images",
        "images_with_only_yes_no_answers", "image_question_groups_with_multiple_answers",
        "yes_no_conflicts", "top_questions", "top_open_answers", "open_answer_string_overlap_with_train",
        "image_decode_errors", "image_decode_warnings", "nulls", "blank_text", "preview_examples"]}, indent=2))


if __name__ == "__main__":
    run()
