"""Compare frozen image encoders, PLIP padding, and second-encoder reranking."""

import gc
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
from open_clip.model import _build_vision_tower
from open_clip.transform import image_transform
from PIL import Image, ImageOps
from qdrant_client import QdrantClient, models
import torch
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from embed_and_retrieve import checksum, check_vectors, write_json
from sample_retrieval import MODEL_ID, MODEL_REVISION, embed_images
from setup_qdrant import DATABASE_PATH


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "data/plip_full"
OUTPUT = ROOT / "data/retrieval_comparison"
BIOMED_ID = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMED_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
TOP_K = 20


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def pad(image, mean):
    image = ImageOps.contain(image, (224, 224), Image.Resampling.BICUBIC)
    background = tuple(round(255 * x) for x in mean)
    canvas = Image.new("RGB", (224, 224), background)
    canvas.paste(image, ((224 - image.width) // 2, (224 - image.height) // 2))
    return canvas


def embed(paths, model, processor, kind, label):
    batches = []
    started = time.perf_counter()
    for start in range(0, len(paths), 16):
        images = [rgb(path) for path in paths[start:start + 16]]
        if kind == "plip_pad":
            images = [pad(image, processor.image_mean) for image in images]
            inputs = processor(images=images, return_tensors="pt", do_resize=False, do_center_crop=False)
        else:
            inputs = torch.stack([processor(image) for image in images])
        with torch.inference_mode():
            features = model(**inputs).image_embeds if kind == "plip_pad" else model(inputs)
            features = torch.nn.functional.normalize(features, dim=-1)
        batches.append(features.cpu().numpy().astype(np.float32))
        if (start + 16) % 256 == 0:
            print(f"{kind} {label}: {min(start + 16, len(paths))}/{len(paths)}", flush=True)
    vectors = np.concatenate(batches)
    check_vectors(vectors, len(paths))
    return vectors, time.perf_counter() - started


def search(collection, training, queries, train_vectors, query_vectors):
    point_indices = {record["point_id"]: i for i, record in enumerate(training)}
    results = []
    started = time.perf_counter()
    client = QdrantClient(path=str(DATABASE_PATH))
    try:
        assert client.count(collection, exact=True).count == len(training)
        for record, vector in zip(queries, query_vectors):
            hits = client.query_points(collection, query=vector.tolist(), limit=TOP_K, with_payload=False).points
            scores = train_vectors @ vector
            expected = np.argsort(-scores)[:TOP_K]
            actual = [point_indices[str(hit.id)] for hit in hits]
            np.testing.assert_allclose([hit.score for hit in hits], scores[expected], atol=1e-6, rtol=0)
            # Near ties may swap under floating-point normalization, but no
            # returned candidate may have a score below the expected cutoff.
            assert len(set(actual)) == TOP_K
            assert all(scores[i] >= scores[expected[-1]] - 1e-6 for i in actual)
            results.append({"image_id": record["image_id"], "exact_training_overlap": record["exact_training_overlap"],
                            "hits": [{"image_id": training[i]["image_id"], "point_id": str(hit.id), "score": hit.score}
                                     for hit, i in zip(hits, actual)]})
    finally:
        client.close()
    return results, time.perf_counter() - started


def save_variant(name, collection, model_id, revision, preprocessing, training,
                 queries, train_vectors, query_vectors, seconds):
    path = OUTPUT / name
    if path.exists():
        raise FileExistsError(f"Existing experiment output: {path}")
    payloads = [{**record, "embedding_model": model_id, "embedding_revision": revision,
                 "embedding_preprocessing": preprocessing} for record in training]
    client = QdrantClient(path=str(DATABASE_PATH))
    try:
        if client.collection_exists(collection):
            raise FileExistsError(f"Existing experiment collection: {collection}")
        client.create_collection(collection, vectors_config=models.VectorParams(size=512, distance=models.Distance.COSINE))
        for start in range(0, len(training), 256):
            client.upsert(collection, points=[
                models.PointStruct(id=record["point_id"], vector=vector.tolist(), payload=payload)
                for record, vector, payload in zip(training[start:start + 256], train_vectors[start:start + 256], payloads[start:start + 256])
            ])
    finally:
        client.close()
    # Reopen before checking every stored vector and payload.
    client = QdrantClient(path=str(DATABASE_PATH))
    try:
        for start in range(0, len(training), 128):
            batch = training[start:start + 128]
            saved = client.retrieve(collection, ids=[r["point_id"] for r in batch], with_payload=True, with_vectors=True)
            expected = {r["point_id"]: i for i, r in enumerate(training[start:start + 128], start)}
            assert len(saved) == len(batch)
            for point in saved:
                index = expected[str(point.id)]
                assert point.payload == payloads[index]
                np.testing.assert_allclose(point.vector, train_vectors[index], atol=1e-6)
    finally:
        client.close()
    results, search_seconds = search(collection, training, queries, train_vectors, query_vectors)
    path.mkdir()
    np.save(path / "training_embeddings.npy", train_vectors)
    np.save(path / "validation_embeddings.npy", query_vectors)
    (path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results))
    write_json(path / "summary.json", {
        "model": model_id, "revision": revision, "collection": collection,
        "preprocessing": preprocessing, "training_images": len(training), "validation_images": len(queries),
        "training_qa_pairs": sum(len(r["qa_pairs"]) for r in training), "top_k": TOP_K,
        "embedding_seconds": seconds, "search_and_numpy_check_seconds": search_seconds,
        "all_vectors_and_payloads_verified": True, "all_query_scores_match_numpy_cosine": True,
        "validation_answers_used": False, "device": "cpu", "dtype": "float32",
        "artifact_sha256": {name: checksum(path / name) for name in ["training_embeddings.npy", "validation_embeddings.npy", "results.jsonl"]},
    })
    return results


def main():
    if (OUTPUT / "summary.json").exists():
        raise FileExistsError("Completed comparison exists; refusing to overwrite it.")
    for name in ["plip_crop", "plip_pad", "biomedclip_crop", "plip20_biomedclip_rerank"]:
        if (OUTPUT / name).exists():
            raise FileExistsError(f"Experiment output already exists: {name}")
    baseline_summary = json.loads((BASELINE / "summary.json").read_text())
    for name, digest in baseline_summary["artifact_sha256"].items():
        assert checksum(BASELINE / name) == digest
    training_path = ROOT / "data/prepared/train/records.jsonl"
    assert checksum(training_path) == baseline_summary["prepared_records_sha256"]
    training = read_lines(training_path)
    queries = read_lines(BASELINE / "validation_queries.jsonl")
    assert json.loads((BASELINE / "training_image_ids.json").read_text()) == [r["image_id"] for r in training]
    for record in training + queries:
        assert checksum(ROOT / record["image_path"]) == record["image_id"]
    train_paths = [ROOT / r["image_path"] for r in training]
    query_paths = [ROOT / r["image_path"] for r in queries]
    plip_train = np.load(BASELINE / "training_embeddings.npy")
    plip_queries = np.load(BASELINE / "validation_embeddings.npy")
    torch.set_num_threads(4)

    results, seconds = search("pathvqa_train_plip", training, queries, plip_train, plip_queries)
    baseline_dir = OUTPUT / "plip_crop"
    baseline_dir.mkdir()
    (baseline_dir / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results))
    old_results = read_lines(BASELINE / "validation_results.jsonl")
    assert all([h["image_id"] for h in new["hits"][:5]] == [h["image_id"] for h in old["hits"]]
               for new, old in zip(results, old_results))
    write_json(baseline_dir / "summary.json", {"source": "data/plip_full", "top_k": TOP_K,
                                              "top_five_unchanged": True, "search_seconds": seconds})
    print("Baseline top-20 rankings saved; original top five unchanged.", flush=True)

    model_dir = ROOT / "data/models/huggingface/models--vinid--plip/snapshots" / MODEL_REVISION
    assert checksum(model_dir / "preprocessor_config.json") == baseline_summary["processor_sha256"]
    assert checksum(model_dir / "pytorch_model.bin") == baseline_summary["weights_sha256"]
    processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = CLIPVisionModelWithProjection.from_pretrained(model_dir, local_files_only=True).eval().requires_grad_(False)
    checked = embed_images(train_paths[:16], model, processor)
    np.testing.assert_allclose(checked, plip_train[:16], atol=1e-6)
    pad_train, train_seconds = embed(train_paths, model, processor, "plip_pad", "train")
    pad_queries, query_seconds = embed(query_paths, model, processor, "plip_pad", "validation")
    save_variant("plip_pad", "pathvqa_train_plip_padded", MODEL_ID, MODEL_REVISION,
                 "RGB; fit entire image inside 224x224; rounded channel-mean padding; official rescale/normalize",
                 training, queries, pad_train, pad_queries, {"train": train_seconds, "validation": query_seconds})
    del model, pad_train, pad_queries
    gc.collect()

    model_dir = ROOT / "data/models/huggingface/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/snapshots" / BIOMED_REVISION
    config = json.loads((model_dir / "open_clip_config.json").read_text())
    state = torch.load(model_dir / "open_clip_pytorch_model.bin", map_location="cpu", weights_only=True)
    model = _build_vision_tower(config["model_cfg"]["embed_dim"], config["model_cfg"]["vision_cfg"])
    # This is the exact OpenCLIP vision tower, including its learned projection.
    # The text tower is unnecessary for image-only queries and is not loaded.
    visual_state = {key.removeprefix("visual."): value for key, value in state.items() if key.startswith("visual.")}
    model.load_state_dict(visual_state, strict=True)
    model.eval().requires_grad_(False)
    del state, visual_state
    gc.collect()
    biomed_processor = image_transform(224, is_train=False, **config["preprocess_cfg"])
    print(f"BiomedCLIP official transform: {biomed_processor}", flush=True)
    biomed_train, train_seconds = embed(train_paths, model, biomed_processor, "biomedclip_crop", "train")
    biomed_queries, query_seconds = embed(query_paths, model, biomed_processor, "biomedclip_crop", "validation")
    save_variant("biomedclip_crop", "pathvqa_train_biomedclip", BIOMED_ID, BIOMED_REVISION,
                 str(biomed_processor), training, queries, biomed_train, biomed_queries,
                 {"train": train_seconds, "validation": query_seconds})

    positions = {record["image_id"]: i for i, record in enumerate(training)}
    reranked = []
    for index, result in enumerate(results):
        candidates = result["hits"]
        scores = biomed_train[[positions[h["image_id"]] for h in candidates]] @ biomed_queries[index]
        order = np.argsort(-scores, kind="stable")
        hits = [{"image_id": candidates[j]["image_id"], "point_id": candidates[j]["point_id"],
                 "score": float(scores[j]), "plip_candidate_rank": int(j) + 1,
                 "plip_candidate_score": candidates[j]["score"]} for j in order]
        assert {h["image_id"] for h in hits} == {h["image_id"] for h in candidates}
        reranked.append({"image_id": result["image_id"], "exact_training_overlap": result["exact_training_overlap"], "hits": hits})
    path = OUTPUT / "plip20_biomedclip_rerank"
    path.mkdir()
    (path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in reranked))
    write_json(path / "summary.json", {"candidate_model": MODEL_ID, "rerank_model": BIOMED_ID,
                                       "candidate_count": TOP_K, "rerank": "BiomedCLIP image cosine within PLIP top 20",
                                       "validation_answers_used": False, "candidate_sets_preserved": True})
    for name, digest in baseline_summary["artifact_sha256"].items():
        assert checksum(BASELINE / name) == digest
    assert checksum(training_path) == baseline_summary["prepared_records_sha256"]
    for split, digest in baseline_summary["cleaned_source_sha256"].items():
        assert checksum(ROOT / f"data/pathvqa_clean/data/{split}.parquet") == digest
    write_json(OUTPUT / "summary.json", {
        "training_images": len(training), "training_qa_pairs": sum(len(r["qa_pairs"]) for r in training),
        "validation_images": len(queries), "top_k_saved": TOP_K,
        "variants": ["plip_crop", "plip_pad", "biomedclip_crop", "plip20_biomedclip_rerank"],
        "plip_revision": MODEL_REVISION, "biomedclip_revision": BIOMED_REVISION,
        "biomedclip_weights_sha256": checksum(model_dir / "open_clip_pytorch_model.bin"),
        "biomedclip_config_sha256": checksum(model_dir / "open_clip_config.json"),
        "biomedclip_vision_parameters": sum(p.numel() for p in model.parameters()),
        "biomedclip_vision_weights_strictly_loaded": True,
        "plip_baseline_recompute_max_absolute_error": float(np.max(abs(checked - plip_train[:16]))),
        "baseline_and_sources_unchanged": True, "validation_answers_used_for_retrieval": False,
        "test_data_read": False, "fine_tuning": False,
        "packages": {name: version(name) for name in ["torch", "torchvision", "transformers", "open_clip_torch", "timm", "numpy", "Pillow"]},
        "quality_metrics": "Separate pooled reference judgments are required before comparing relevance.",
    })
    print("Four retrieval variants complete. Baseline and source checksums unchanged.", flush=True)


if __name__ == "__main__":
    main()
