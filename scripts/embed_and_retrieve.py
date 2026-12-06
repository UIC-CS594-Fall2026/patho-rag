"""Complete the PLIP training index and retrieve references for validation images."""

from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq
from qdrant_client import QdrantClient, models
import torch
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from sample_retrieval import MODEL_ID, MODEL_REVISION, embed_images
from setup_qdrant import COLLECTION_NAME, DATABASE_PATH, VECTOR_SIZE


ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "data/prepared/train"
SAMPLE = ROOT / "data/plip_sample"
OUTPUT = ROOT / "data/plip_full"
BUILD = OUTPUT.with_name("plip_full_build")
TOP_K = 5


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_vectors(vectors, count):
    if vectors.shape != (count, VECTOR_SIZE) or not np.isfinite(vectors).all():
        raise ValueError("Unexpected embedding shape or non-finite values.")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def complete_vectors(records, cached, model, processor, label):
    vectors = np.empty((len(records), VECTOR_SIZE), dtype=np.float32)
    missing = []
    for index, record in enumerate(records):
        if record["image_id"] in cached:
            vectors[index] = cached[record["image_id"]]
        else:
            missing.append(index)
    for start in range(0, len(missing), 256):
        indices = missing[start:start + 256]
        paths = [ROOT / records[i]["image_path"] for i in indices]
        # Validation files remain in BUILD until all checks finish.
        if label == "validation":
            paths = [BUILD / "validation_images" / f"{records[i]['image_id']}.jpg" for i in indices]
        vectors[indices] = embed_images(paths, model, processor)
        print(f"{label}: embedded {min(start + len(indices), len(missing))}/{len(missing)} new images", flush=True)
    check_vectors(vectors, len(records))
    return vectors, len(records) - len(missing), len(missing)


def validation_queries(training_ids):
    # Only pixels and source row numbers are read here. Answers stay outside retrieval.
    queries = {}
    path = ROOT / "data/pathvqa_clean/data/validation.parquet"
    row_index = 0
    (BUILD / "validation_images").mkdir(parents=True)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["image"]):
        for row in batch.to_pylist():
            content = row["image"]["bytes"]
            image_id = hashlib.sha256(content).hexdigest()
            if image_id not in queries:
                image_path = BUILD / "validation_images" / f"{image_id}.jpg"
                image_path.write_bytes(content)
                with Image.open(image_path) as image:
                    mode = image.mode
                    width, height = ImageOps.exif_transpose(image).size
                queries[image_id] = {
                    "image_id": image_id, "split": "validation",
                    "image_path": f"data/plip_full/validation_images/{image_id}.jpg",
                    "cleaned_rows": [], "original_mode": mode,
                    "width": width, "height": height,
                    "exact_training_overlap": image_id in training_ids,
                }
            queries[image_id]["cleaned_rows"].append(row_index)
            row_index += 1
    return list(queries.values())


def main():
    started = time.perf_counter()
    if OUTPUT.exists() or BUILD.exists():
        raise FileExistsError("Full-run output or build directory exists; refusing to overwrite it.")
    records_path = PREPARED / "records.jsonl"
    prepared = json.loads((PREPARED / "summary.json").read_text())
    sample = json.loads((SAMPLE / "summary.json").read_text())
    manifest = json.loads((ROOT / "data/pathvqa_clean/manifest.json").read_text())
    if checksum(records_path) != prepared["records_sha256"]:
        raise ValueError("Prepared training records differ from their manifest.")
    if sample["prepared_records_sha256"] != prepared["records_sha256"]:
        raise ValueError("Sample and prepared training records differ.")
    if sample["model"] != MODEL_ID or sample["revision"] != MODEL_REVISION:
        raise ValueError("Sample model revision does not match this run.")
    source_checksums = {}
    for split in ["train", "validation"]:
        file = next(f for f in manifest["output_files"] if f["path"] == f"data/{split}.parquet")
        path = ROOT / "data/pathvqa_clean" / file["path"]
        source_checksums[split] = checksum(path)
        if source_checksums[split] != file["sha256"]:
            raise ValueError(f"Cleaned {split} file differs from its manifest.")

    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    if len(records) != prepared["image_records"] or any(r["split"] != "train" for r in records):
        raise ValueError("Expected only prepared training records.")
    training_by_id = {r["image_id"]: r for r in records}
    if len(training_by_id) != len(records) or len({r["point_id"] for r in records}) != len(records):
        raise ValueError("Training image IDs and point IDs must be unique.")
    for record in records:
        if checksum(ROOT / record["image_path"]) != record["image_id"]:
            raise ValueError("A prepared training image differs from its ID.")

    client = QdrantClient(path=str(DATABASE_PATH))
    try:
        config = client.get_collection(COLLECTION_NAME).config.params.vectors
        if not isinstance(config, models.VectorParams) or config.size != VECTOR_SIZE or config.distance != models.Distance.COSINE:
            raise ValueError("Main collection must use 512-dimensional cosine vectors.")
        if client.count(COLLECTION_NAME, exact=True).count != 0:
            raise ValueError("Main collection is not empty; existing records were left unchanged.")
        sample_count_before = client.count(sample["sample_collection"], exact=True).count
    finally:
        client.close()

    model_dir = ROOT / "data/models/huggingface/models--vinid--plip/snapshots" / MODEL_REVISION
    for filename, key in [("preprocessor_config.json", "processor_sha256"), ("pytorch_model.bin", "weights_sha256")]:
        if checksum(model_dir / filename) != sample[key]:
            raise ValueError(f"Cached {filename} differs from the sample run.")
    torch.set_num_threads(4)
    processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = CLIPVisionModelWithProjection.from_pretrained(model_dir, local_files_only=True).eval()
    sample_records = [json.loads(line) for line in (SAMPLE / "records.jsonl").read_text().splitlines()]
    sample_train_vectors = np.load(SAMPLE / "training_embeddings.npy", allow_pickle=False)
    check_vectors(sample_train_vectors, len(sample_records))
    for record in sample_records:
        if training_by_id.get(record["image_id"]) != record:
            raise ValueError("Sample record does not match prepared training data.")
    # Check compatibility before reusing saved vectors.
    checked = embed_images([ROOT / r["image_path"] for r in sample_records[:16]], model, processor)
    np.testing.assert_allclose(checked, sample_train_vectors[:16], atol=1e-6)
    sample_files = ["records.jsonl", "results.json", "training_embeddings.npy", "query_embeddings.npy", "summary.json"]
    sample_checksums = {name: checksum(SAMPLE / name) for name in sample_files}
    cached_train = {r["image_id"]: v for r, v in zip(sample_records, sample_train_vectors)}

    BUILD.mkdir()
    training_vectors, training_reused, training_new = complete_vectors(records, cached_train, model, processor, "train")
    np.save(BUILD / "training_embeddings.npy", training_vectors)
    write_json(BUILD / "training_image_ids.json", [r["image_id"] for r in records])

    queries = validation_queries(set(training_by_id))
    if len(queries) != manifest["splits"]["validation"]["images"]:
        raise ValueError("Validation unique-image count differs from the cleaning manifest.")
    old_queries = json.loads((SAMPLE / "results.json").read_text())
    old_vectors = np.load(SAMPLE / "query_embeddings.npy", allow_pickle=False)
    check_vectors(old_vectors, len(old_queries))
    query_ids = {q["image_id"] for q in queries}
    if any(q["image_id"] not in query_ids for q in old_queries):
        raise ValueError("Sample queries differ from the validation data.")
    cached_queries = {q["image_id"]: v for q, v in zip(old_queries, old_vectors)}
    query_vectors, query_reused, query_new = complete_vectors(queries, cached_queries, model, processor, "validation")
    np.save(BUILD / "validation_embeddings.npy", query_vectors)
    (BUILD / "validation_queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in queries))

    payloads = [{**r, "embedding_model": MODEL_ID, "embedding_revision": MODEL_REVISION} for r in records]
    client = QdrantClient(path=str(DATABASE_PATH))
    try:
        if client.count(COLLECTION_NAME, exact=True).count != 0:
            raise ValueError("Main collection changed during embedding; stopping before insertion.")
        for start in range(0, len(records), 256):
            client.upsert(COLLECTION_NAME, points=[
                models.PointStruct(id=r["point_id"], vector=v.tolist(), payload=p)
                for r, v, p in zip(records[start:start + 256], training_vectors[start:start + 256], payloads[start:start + 256])
            ])
        if client.count(COLLECTION_NAME, exact=True).count != len(records):
            raise ValueError("Unexpected main collection count after insertion.")
    finally:
        client.close()

    # Reopen and validate every stored record before running validation queries.
    client = QdrantClient(path=str(DATABASE_PATH))
    results = []
    ranking_id_matches = 0
    point_indices = {r["point_id"]: i for i, r in enumerate(records)}
    try:
        for start in range(0, len(records), 128):
            stored = client.retrieve(COLLECTION_NAME, ids=[r["point_id"] for r in records[start:start + 128]], with_vectors=True, with_payload=True)
            if len(stored) != len(records[start:start + 128]):
                raise ValueError("Missing stored training records.")
            for point in stored:
                index = point_indices[str(point.id)]
                if point.payload != payloads[index]:
                    raise ValueError("Stored payload differs from its original training record.")
                np.testing.assert_allclose(point.vector, training_vectors[index], atol=1e-6)
        print(f"Verified all {len(records)} persisted vectors and Q/A payloads. Searching validation images.", flush=True)
        for index, (query, vector) in enumerate(zip(queries, query_vectors)):
            hits = client.query_points(COLLECTION_NAME, query=vector.tolist(), limit=TOP_K, with_payload=False).points
            scores = training_vectors @ vector
            order = np.argsort(-scores)[:TOP_K]
            np.testing.assert_allclose([h.score for h in hits], scores[order], atol=1e-6, rtol=0)
            returned_indices = [point_indices[str(h.id)] for h in hits]
            if returned_indices == order.tolist():
                ranking_id_matches += 1
            if len(set(returned_indices)) != TOP_K:
                raise ValueError("Repeated reference image in top-k results.")
            results.append({"image_id": query["image_id"], "split": "validation",
                            "exact_training_overlap": query["exact_training_overlap"], "hits": [
                {"point_id": str(hit.id), "image_id": records[j]["image_id"], "score": hit.score}
                for hit, j in zip(hits, returned_indices)
            ]})
            if (index + 1) % 200 == 0:
                print(f"Searched {index + 1}/{len(queries)} validation images", flush=True)
        sample_count_after = client.count(sample["sample_collection"], exact=True).count
        if sample_count_before != sample_count_after:
            raise ValueError("Sample collection count changed.")
    finally:
        client.close()
    (BUILD / "validation_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))

    for name, digest in sample_checksums.items():
        if checksum(SAMPLE / name) != digest:
            raise ValueError("An original sample artifact changed.")
    for split, digest in source_checksums.items():
        if checksum(ROOT / f"data/pathvqa_clean/data/{split}.parquet") != digest:
            raise ValueError("A cleaned dataset file changed.")
    if checksum(records_path) != prepared["records_sha256"]:
        raise ValueError("Prepared training records changed.")
    summary = {
        "model": MODEL_ID, "revision": MODEL_REVISION, "device": "cpu", "dtype": "float32",
        "preprocessing": sample["preprocessing"], "processor_sha256": sample["processor_sha256"],
        "weights_sha256": sample["weights_sha256"], "collection": COLLECTION_NAME,
        "training_images": len(records), "training_qa_pairs": sum(len(r["qa_pairs"]) for r in records),
        "training_embeddings_reused": training_reused, "training_embeddings_generated": training_new,
        "validation_images": len(queries), "validation_qa_rows": sum(len(q["cleaned_rows"]) for q in queries),
        "validation_embeddings_reused": query_reused, "validation_embeddings_generated": query_new,
        "validation_exact_training_overlap": sum(q["exact_training_overlap"] for q in queries),
        "validation_original_modes": dict(Counter(q["original_mode"] for q in queries)),
        "top_k_unique_images": TOP_K, "similarity": "cosine",
        "prepared_records_sha256": prepared["records_sha256"], "cleaned_source_sha256": source_checksums,
        "pretrained_weights_unchanged": True, "finite_unit_vectors_verified": True,
        "sample_compatibility_max_absolute_error": float(np.max(np.abs(checked - sample_train_vectors[:16]))),
        "persisted_training_vectors_and_payloads_verified": len(records),
        "validation_scores_match_numpy_cosine": True, "validation_rankings_with_identical_numpy_ids": ranking_id_matches,
        "validation_answers_read_or_indexed": False, "test_data_read": False,
        "sample_artifacts_unchanged": True, "sample_collection_count": sample_count_after,
        "sources_unchanged": True,
        "packages": {name: version(name) for name in ["torch", "transformers", "qdrant-client", "numpy", "Pillow", "pyarrow"]},
        "artifact_sha256": {name: checksum(BUILD / name) for name in ["training_embeddings.npy", "training_image_ids.json", "validation_embeddings.npy", "validation_queries.jsonl", "validation_results.jsonl"]},
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "scope": "Full validation retrieval baseline, not a medical relevance or downstream description accuracy score.",
    }
    write_json(BUILD / "summary.json", summary)
    BUILD.rename(OUTPUT)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
