"""Group cleaned training Q/A by image and save each original JPEG once."""

import csv
import hashlib
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "pathvqa_clean"
OUTPUT = ROOT / "data" / "prepared" / "train"
STAGING = OUTPUT.with_name("train_build")


def file_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError(
            "Prepared training data or a build directory already exists. "
            "Existing files were left unchanged."
        )

    manifest = json.loads((SOURCE / "manifest.json").read_text())
    train_file = SOURCE / "data" / "train.parquet"
    row_map_file = SOURCE / "row_map.csv"
    source_file = next(item for item in manifest["output_files"] if item["path"] == "data/train.parquet")
    if file_sha256(train_file) != source_file["sha256"]:
        raise ValueError("The cleaned training file does not match its manifest checksum.")

    source_rows = {}
    with row_map_file.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != "train":
                continue
            index = int(row["output_row"])
            if index in source_rows:
                raise ValueError(f"Repeated training row in source mapping: {index}")
            source_rows[index] = row

    expected = manifest["splits"]["train"]
    if set(source_rows) != set(range(expected["cleaned_rows"])):
        raise ValueError("Source mapping must cover every cleaned training row exactly once.")

    image_dir = STAGING / "images"
    image_dir.mkdir(parents=True)
    records = {}
    row_index = 0
    for batch in pq.ParquetFile(train_file).iter_batches(batch_size=256):
        for row in batch.to_pylist():
            source = source_rows[row_index]
            content = row["image"]["bytes"]
            image_id = hashlib.sha256(content).hexdigest()
            if image_id != source["image_sha256"]:
                raise ValueError(f"Image differs from source mapping at training row {row_index}.")
            if not source["source_file"].startswith("train-"):
                raise ValueError(f"Non-training provenance at training row {row_index}.")

            image_file = image_dir / f"{image_id}.jpg"
            if image_id not in records:
                image_file.write_bytes(content)
                records[image_id] = {
                    "image_id": image_id,
                    "point_id": str(uuid5(NAMESPACE_URL, f"pathvqa:train:{image_id}")),
                    "image_path": (OUTPUT / "images" / image_file.name).relative_to(ROOT).as_posix(),
                    "split": "train",
                    "qa_pairs": [],
                }
            elif image_file.read_bytes() != content:
                raise ValueError("Identical image hashes produced different original JPEG bytes.")

            records[image_id]["qa_pairs"].append({
                "qa_id": f"train:{source['source_file']}:{source['source_row']}",
                "question": row["question"],
                "answer": row["answer"],
                "source": {
                    "cleaned_row": row_index,
                    "original_file": source["source_file"],
                    "original_row": int(source["source_row"]),
                    "original_split_row": int(source["source_split_row"]),
                    "original_image_path": row["image"]["path"],
                },
            })
            row_index += 1

    if row_index != expected["cleaned_rows"] or len(records) != expected["images"]:
        raise ValueError("Prepared row and image counts do not match the cleaned training manifest.")
    if sum(len(record["qa_pairs"]) for record in records.values()) != row_index:
        raise ValueError("Some cleaned training annotations were not attached to an image.")

    records_file = STAGING / "records.jsonl"
    with records_file.open("w", encoding="utf-8") as handle:
        for image_id in sorted(records):
            handle.write(json.dumps(records[image_id], ensure_ascii=False) + "\n")

    summary = {
        "split": "train",
        "image_records": len(records),
        "qa_pairs": row_index,
        "dataset": manifest["source_dataset"],
        "dataset_revision": manifest["source_revision"],
        "cleaned_file": train_file.relative_to(ROOT).as_posix(),
        "cleaned_file_sha256": source_file["sha256"],
        "row_map_file": row_map_file.relative_to(ROOT).as_posix(),
        "row_map_sha256": file_sha256(row_map_file),
        "records_sha256": file_sha256(records_file),
        "image_id": "SHA-256 of the original encoded JPEG bytes",
        "point_id": "UUID5 with NAMESPACE_URL and pathvqa:train:{image_id}",
        "qa_id": "train:{original_file}:{original_row}",
        "source_row_numbers": "zero based",
        "image_paths_relative_to": "repository root",
        "image_bytes_and_qa_text_unchanged": True,
        "embeddings_generated": False,
        "qdrant_records_inserted": 0,
    }
    (STAGING / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    STAGING.rename(OUTPUT)
    print(f"Prepared {len(records):,} training-image records with {row_index:,} Q/A pairs.")
    print(f"Records: {OUTPUT / 'records.jsonl'}")
    print(f"Original JPEGs: {OUTPUT / 'images'}")


if __name__ == "__main__":
    main()
