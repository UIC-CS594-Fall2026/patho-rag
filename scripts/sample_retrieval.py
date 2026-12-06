"""Check pretrained PLIP image retrieval on a small training-only collection."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq
from qdrant_client import QdrantClient, models
import torch
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from setup_qdrant import COLLECTION_NAME, DATABASE_PATH, VECTOR_SIZE


ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "data" / "prepared" / "train"
OUTPUT = ROOT / "data" / "plip_sample"
BUILD = OUTPUT.with_name("plip_sample_build")
MODEL_ID = "vinid/plip"
MODEL_REVISION = "67ade53ddd32195868f422585f72698ef5d15094"
SAMPLE_COLLECTION = "pathvqa_train_plip_sample"
SAMPLE_SIZE = 128
QUERY_COUNT = 8
TOP_K = 3
SEED = 42


def training_sample(records):
    # Include all original color modes before filling the sample randomly.
    modes = {}
    for record in records:
        with Image.open(ROOT / record["image_path"]) as image:
            modes.setdefault(image.mode, record)
        if {"RGB", "CMYK", "L"} <= modes.keys():
            break
    selected = {r["image_id"]: r for r in modes.values()}
    remaining = [r for r in records if r["image_id"] not in selected]
    for record in random.Random(SEED).sample(remaining, SAMPLE_SIZE - len(selected)):
        selected[record["image_id"]] = record
    return sorted(selected.values(), key=lambda r: r["image_id"])


def validation_queries(training_ids):
    queries = []
    seen = set()
    path = ROOT / "data" / "pathvqa_clean" / "data" / "validation.parquet"
    row_index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["image"]):
        for row in batch.to_pylist():
            content = row["image"]["bytes"]
            image_id = hashlib.sha256(content).hexdigest()
            current_row = row_index
            row_index += 1
            if image_id in training_ids or image_id in seen:
                continue
            seen.add(image_id)
            (BUILD / "queries" / f"{image_id}.jpg").write_bytes(content)
            queries.append({
                "image_id": image_id,
                "image_path": f"data/plip_sample/queries/{image_id}.jpg",
                "split": "validation",
                "cleaned_row": current_row,
            })
            if len(queries) == QUERY_COUNT:
                return queries
    raise ValueError("Not enough distinct validation query images.")


def embed_images(paths, model, processor):
    batches = []
    for start in range(0, len(paths), 16):
        images = []
        for path in paths[start:start + 16]:
            with Image.open(path) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            features = model(**inputs).image_embeds
            features = torch.nn.functional.normalize(features, dim=-1)
        batches.append(features.cpu().numpy().astype(np.float32))
    vectors = np.concatenate(batches)
    if vectors.shape != (len(paths), VECTOR_SIZE) or not np.isfinite(vectors).all():
        raise ValueError("PLIP returned an invalid embedding shape or non-finite values.")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    return vectors


def main():
    started = time.perf_counter()
    if OUTPUT.exists() or BUILD.exists():
        raise FileExistsError("Sample output or a build directory already exists; refusing to overwrite it.")
    records_file = PREPARED / "records.jsonl"
    prepared_summary = json.loads((PREPARED / "summary.json").read_text())
    if hashlib.sha256(records_file.read_bytes()).hexdigest() != prepared_summary["records_sha256"]:
        raise ValueError("Prepared records differ from their manifest checksum.")
    records = [json.loads(line) for line in records_file.read_text().splitlines()]
    if any(r["split"] != "train" for r in records):
        raise ValueError("Reference records must all belong to training.")
    selected = training_sample(records)
    paths = [ROOT / r["image_path"] for r in selected]
    mode_counts = Counter()
    for record, path in zip(selected, paths):
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["image_id"]:
            raise ValueError("A selected training JPEG differs from its image ID.")
        with Image.open(path) as image:
            mode_counts[image.mode] += 1

    client = QdrantClient(path=str(DATABASE_PATH))
    try:
        if client.collection_exists(SAMPLE_COLLECTION):
            raise FileExistsError("The sample collection already exists; it was left unchanged.")
        main_count = client.count(COLLECTION_NAME, exact=True).count
    finally:
        client.close()

    torch.set_num_threads(4)
    model_dir = snapshot_download(
        repo_id=MODEL_ID, revision=MODEL_REVISION,
        cache_dir=ROOT / "data" / "models" / "huggingface",
        allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"],
    )
    processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = CLIPVisionModelWithProjection.from_pretrained(model_dir, local_files_only=True).eval()
    print(f"Embedding {len(selected)} training images with pinned pretrained PLIP on CPU.", flush=True)
    training_vectors = embed_images(paths, model, processor)
    (BUILD / "queries").mkdir(parents=True)
    queries = validation_queries({r["image_id"] for r in records})
    query_paths = [BUILD / "queries" / f"{q['image_id']}.jpg" for q in queries]
    query_vectors = embed_images(query_paths, model, processor)
    payloads = [{**r, "embedding_model": MODEL_ID, "embedding_revision": MODEL_REVISION} for r in selected]
    expected = {r["point_id"]: (i, payload) for i, (r, payload) in enumerate(zip(selected, payloads))}

    client = QdrantClient(path=str(DATABASE_PATH))
    try:
        client.create_collection(SAMPLE_COLLECTION, vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE))
        client.upsert(SAMPLE_COLLECTION, points=[
            models.PointStruct(id=r["point_id"], vector=v.tolist(), payload=p)
            for r, v, p in zip(selected, training_vectors, payloads)
        ])
    finally:
        client.close()

    # Reopen before checking search, vectors, and nested Q/A payload persistence.
    client = QdrantClient(path=str(DATABASE_PATH))
    try:
        stored = client.retrieve(SAMPLE_COLLECTION, ids=list(expected), with_payload=True, with_vectors=True)
        assert len(stored) == SAMPLE_SIZE
        for point in stored:
            index, payload = expected[str(point.id)]
            assert point.payload == payload
            np.testing.assert_allclose(point.vector, training_vectors[index], atol=1e-6)
        for vector in training_vectors:
            hit = client.query_points(SAMPLE_COLLECTION, query=vector.tolist(), limit=1).points[0]
            assert abs(hit.score - 1.0) < 1e-5

        results = []
        for query, vector in zip(queries, query_vectors):
            hits = client.query_points(SAMPLE_COLLECTION, query=vector.tolist(), limit=TOP_K, with_payload=True).points
            scores = training_vectors @ vector
            np.testing.assert_allclose([h.score for h in hits], np.sort(scores)[::-1][:TOP_K], atol=1e-6)
            assert len({h.payload["image_id"] for h in hits}) == TOP_K
            results.append({**query, "hits": [
                {"point_id": str(h.id), "score": h.score, "payload": h.payload} for h in hits
            ]})
        assert client.count(COLLECTION_NAME, exact=True).count == main_count
    finally:
        client.close()

    np.save(BUILD / "training_embeddings.npy", training_vectors)
    np.save(BUILD / "query_embeddings.npy", query_vectors)
    (BUILD / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8")
    (BUILD / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "model": MODEL_ID, "revision": MODEL_REVISION, "device": "cpu", "dtype": "float32",
        "sample_collection": SAMPLE_COLLECTION, "training_images": len(selected),
        "training_qa_pairs": sum(len(r["qa_pairs"]) for r in selected),
        "original_color_modes": dict(mode_counts), "selection_seed": SEED,
        "validation_queries": len(queries), "top_k_unique_images": TOP_K,
        "training_embedding_shape": list(training_vectors.shape),
        "preprocessing": "EXIF orientation, RGB conversion, then pinned official CLIPImageProcessor",
        "prepared_records_sha256": prepared_summary["records_sha256"],
        "processor_sha256": hashlib.sha256((Path(model_dir) / "preprocessor_config.json").read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256((Path(model_dir) / "pytorch_model.bin").read_bytes()).hexdigest(),
        "pretrained_weights_unchanged": True, "finite_unit_vectors_verified": True,
        "payload_and_vector_persistence_verified": True, "self_search_checks_passed": SAMPLE_SIZE,
        "validation_rankings_match_numpy_cosine": True, "validation_answers_indexed": False,
        "validation_query_bytes_distinct_from_all_training_images": True,
        "main_collection_count_before": main_count, "main_collection_count_after": main_count,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "scope": "Functional sample check, not a retrieval-quality or medical-accuracy benchmark.",
    }
    (BUILD / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    BUILD.rename(OUTPUT)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
