"""Compare whole-image and regional retrieval using frozen image encoders."""

from datetime import datetime, timezone
import gc
from importlib.metadata import version
import json
from pathlib import Path
import time
import warnings
import zipfile

import numpy as np
from open_clip.model import _build_vision_tower
from PIL import Image, ImageOps
from qdrant_client import QdrantClient, models
import torch
from torchvision.transforms import functional as TF
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from compare_retrieval import BIOMED_ID, BIOMED_REVISION, pad, read_lines
from embed_and_retrieve import checksum, check_vectors, write_json
from sample_retrieval import MODEL_ID, MODEL_REVISION
from setup_qdrant import DATABASE_PATH


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/multiview_comparison"
OLD = ROOT / "data/retrieval_comparison"
BASE = ROOT / "data/plip_full"
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]
PROTOCOL = """# Global and local view experiment

Frozen before retrieval: same 2,599 training images, 832 validation queries,
original Q/A metadata, pinned PLIP and BiomedCLIP weights. No test images,
fine-tuning, generated facts, or validation answers in retrieval.

For each EXIF-oriented RGB image, make four views:
1. Fit the complete image inside 224 x 224 with rounded CLIP channel-mean
   padding, preserving aspect ratio. Reuse existing PLIP padded vectors.
2. Three square local windows, each with side round(0.75 * min(width, height)).
   Place them at the start, center, and end of the longer axis, centered on
   the shorter axis. Square images use the horizontal axis. Resize each
   window to 224 x 224 with PIL bicubic interpolation, without another crop.
   The 75% rule gives distinct local windows even for square images. These
   are geometric windows, not detected panels. For extreme aspect ratios,
   gaps can remain between windows; the global view retains full coverage.

Use the same geometry for training and query images, and the official model
normalization and learned projection. Unit-normalize each 512-dimensional
vector. Never compare coordinates across models.

Store one Qdrant point per original training image with its original ID and
Q/A payload. Named vectors: global (one vector), local (three vectors using
MAX_SIM). Each query local crop may match any reference local crop, regardless
of position. Local score = mean over the three query crops of their best
reference-crop cosine. Final score = 0.5 * global cosine + 0.5 * local score.
The same reference crop can match more than one query crop. This directed
matching is an experimental choice and can favor a misleading local region.

For this small dataset, search every training point for both vector fields,
then combine by original point ID. Save all 2,599 component/final scores per
query, plus the top 20 distinct image IDs, best matching crop pairs, timing,
view coordinates and checksums. Check every Qdrant component score against
independent NumPy cosine calculations. No approximate candidate truncation.

Compare PLIP and BiomedCLIP global+local against the preserved crop, padding
and reranking baselines. Use the same fixed 40-query seed-42 development
review and rubric. Preserve all previous judgments, pool new top-five pairs,
and assess them without model/rank/score/overlap labels. Do not treat unjudged
pairs as irrelevant. Report strong and partial relevance, unknown bounds,
and known-overlap cohorts separately. These annotation-based judgments are
from one ChatGPT assessor, not pathologist-confirmed clinical labels.

Do not tune crop sizes or fusion weights against these judgments. NaFlex and
new reranking experiments are deferred. Preserve existing files and collections.
"""


def archive_previous():
    archive_dir = ROOT / "data/experiment_archive"
    archive_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = archive_dir / f"before_multiview_{stamp}.zip"
    files = []
    for folder in [ROOT / "data/plip_sample", BASE, OLD]:
        files.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                     and p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"})
    files.extend(ROOT / name for name in ["README.md", "requirements.txt", "data/README.md"])
    files.extend((ROOT / "scripts").glob("*.py"))
    preserved = {str(p.relative_to(ROOT)): {"sha256": checksum(p), "bytes": p.stat().st_size}
                 for p in sorted(set(files))}
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_STORED) as archive:
        for relative in preserved:
            archive.write(ROOT / relative, arcname=relative)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
    return {"archive": str(target.relative_to(ROOT)), "archive_sha256": checksum(target),
            "files": preserved,
            "scope": "Prior arrays, rankings, labels, metrics, reports, settings and code; image files remain in their existing locations."}


def boxes(width, height):
    side = max(1, round(0.75 * min(width, height)))
    if width >= height:
        top = (height - side) // 2
        return [(left, top, left + side, top + side)
                for left in [0, (width - side) // 2, width - side]]
    left = (width - side) // 2
    return [(left, top, left + side, top + side)
            for top in [0, (height - side) // 2, height - side]]


def read_rgb(path):
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    return image, sorted({str(w.message) for w in captured})


def make_manifest(records):
    result = []
    for record in records:
        image, messages = read_rgb(ROOT / record["image_path"])
        crop_boxes = boxes(*image.size)
        assert len(set(crop_boxes)) == 3
        result.append({"image_id": record["image_id"], "image_path": record["image_path"],
                       "oriented_size": list(image.size), "local_boxes_xyxy": crop_boxes,
                       "crop_axis": "horizontal" if image.width >= image.height else "vertical",
                       "warnings": messages})
    return result


def embed_views(records, model, processor, model_name, split, include_global):
    chunks = []
    started = time.perf_counter()
    for start in range(0, len(records), 4):
        views = []
        batch = records[start:start + 4]
        for record in batch:
            image, _ = read_rgb(ROOT / record["image_path"])
            if include_global:
                views.append(pad(image, MEAN))
            views.extend(image.crop(box).resize((224, 224), Image.Resampling.BICUBIC)
                         for box in boxes(*image.size))
        if model_name == "plip":
            inputs = processor(images=views, return_tensors="pt", do_resize=False, do_center_crop=False)
        else:
            inputs = torch.stack([TF.normalize(TF.to_tensor(image), MEAN, STD) for image in views])
        with torch.inference_mode():
            values = model(**inputs).image_embeds if model_name == "plip" else model(inputs)
            values = torch.nn.functional.normalize(values, dim=-1).cpu().numpy().astype(np.float32)
        check_vectors(values, len(views))
        chunks.append(values.reshape(len(batch), 4 if include_global else 3, 512))
        if (start + 4) % 128 == 0 or start + 4 >= len(records):
            print(f"{model_name} {split}: {min(start + 4, len(records))}/{len(records)} images", flush=True)
    return np.concatenate(chunks), time.perf_counter() - started


def index_and_search(path, collection, training, queries, train, validation, model_name):
    client = QdrantClient(path=str(DATABASE_PATH))
    started = time.perf_counter()
    try:
        if client.collection_exists(collection):
            raise FileExistsError(collection)
        client.create_collection(collection, vectors_config={
            "global": models.VectorParams(size=512, distance=models.Distance.COSINE),
            "local": models.VectorParams(size=512, distance=models.Distance.COSINE,
                                        multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM)),
        })
        for start in range(0, len(training), 128):
            client.upsert(collection, points=[models.PointStruct(
                id=record["point_id"], vector={"global": train[i, 0].tolist(), "local": train[i, 1:].tolist()},
                payload={**record, "embedding_model": model_name, "view_protocol": "global_local_v1"})
                for i, record in enumerate(training[start:start + 128], start)])
    finally:
        client.close()
    client = QdrantClient(path=str(DATABASE_PATH))
    try:
        assert client.count(collection, exact=True).count == len(training)
        positions = {record["point_id"]: i for i, record in enumerate(training)}
        for start in range(0, len(training), 128):
            records = client.retrieve(collection, ids=[r["point_id"] for r in training[start:start + 128]],
                                      with_vectors=True, with_payload=True)
            assert len(records) == len(training[start:start + 128])
            for record in records:
                i = positions[str(record.id)]
                assert record.payload == {**training[i], "embedding_model": model_name, "view_protocol": "global_local_v1"}
                np.testing.assert_allclose(record.vector["global"], train[i, 0], atol=1e-6)
                np.testing.assert_allclose(record.vector["local"], train[i, 1:], atol=1e-6)
        stored_seconds = time.perf_counter() - started
        started = time.perf_counter()
        all_scores = np.empty((len(queries), len(training), 3), dtype=np.float32)
        results = []
        maximum_error = 0.0
        with (path / "results.jsonl").open("x") as output:
            for qi, (query, vectors) in enumerate(zip(queries, validation)):
                global_hits = client.query_points(collection, using="global", query=vectors[0].tolist(),
                                                  limit=len(training), with_payload=False).points
                local_hits = client.query_points(collection, using="local", query=vectors[1:].tolist(),
                                                 limit=len(training), with_payload=False).points
                assert len(global_hits) == len(local_hits) == len(training)
                gs = np.empty(len(training), dtype=np.float32)
                ls = np.empty(len(training), dtype=np.float32)
                assert len({str(h.id) for h in global_hits}) == len(training)
                assert len({str(h.id) for h in local_hits}) == len(training)
                for hit in global_hits:
                    gs[positions[str(hit.id)]] = hit.score
                for hit in local_hits:
                    ls[positions[str(hit.id)]] = hit.score / 3
                expected_global = train[:, 0] @ vectors[0]
                region_scores = np.einsum("nrd,qd->nqr", train[:, 1:], vectors[1:], optimize=True)
                expected_local = region_scores.max(axis=2).mean(axis=1)
                np.testing.assert_allclose(gs, expected_global, atol=2e-6, rtol=0)
                np.testing.assert_allclose(ls, expected_local, atol=2e-6, rtol=0)
                maximum_error = max(maximum_error, float(np.max(abs(gs - expected_global))), float(np.max(abs(ls - expected_local))))
                scores = 0.5 * gs + 0.5 * ls
                order = np.argsort(-scores, kind="stable")[:20]
                all_scores[qi] = np.stack([gs, ls, scores], axis=1)
                row = {"image_id": query["image_id"], "exact_training_overlap": query["exact_training_overlap"],
                       "hits": [{"image_id": training[i]["image_id"], "point_id": training[i]["point_id"],
                                 "score": float(scores[i]), "global_score": float(gs[i]), "local_score": float(ls[i]),
                                 "best_reference_local_for_each_query_local": region_scores[i].argmax(axis=1).tolist()}
                                for i in order]}
                assert len({h["image_id"] for h in row["hits"]}) == 20
                output.write(json.dumps(row) + "\n")
                output.flush()
                results.append(row)
                if (qi + 1) % 64 == 0 or qi + 1 == len(queries):
                    print(f"{model_name} search: {qi + 1}/{len(queries)}", flush=True)
        np.save(path / "all_scores.npy", all_scores)
        return {"index_and_verification_seconds": stored_seconds, "search_and_numpy_check_seconds": time.perf_counter() - started,
                "maximum_qdrant_numpy_component_error": maximum_error, "all_payloads_and_vectors_verified": True,
                "all_query_components_verified": True, "score_columns": ["global_cosine", "local_mean_max_cosine", "combined"]}
    finally:
        client.close()


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite experiment: {OUT}")
    preservation = archive_previous()
    OUT.mkdir()
    write_json(OUT / "preservation.json", preservation)
    (OUT / "protocol.md").write_text(PROTOCOL)
    training = read_lines(ROOT / "data/prepared/train/records.jsonl")
    queries = read_lines(BASE / "validation_queries.jsonl")
    baseline = json.loads((BASE / "summary.json").read_text())
    for name, digest in baseline["artifact_sha256"].items():
        assert checksum(BASE / name) == digest
    assert checksum(ROOT / "data/prepared/train/records.jsonl") == baseline["prepared_records_sha256"]
    assert len(training) == 2599 and len(queries) == 832
    assert sum(len(r["qa_pairs"]) for r in training) == 17971
    for record in training + queries:
        assert checksum(ROOT / record["image_path"]) == record["image_id"]
    for name, records in [("training", training), ("validation", queries)]:
        write_json(OUT / f"{name}_image_ids.json", [r["image_id"] for r in records])
        write_json(OUT / f"{name}_views.json", make_manifest(records))
    torch.set_num_threads(4)
    variants = {}
    for name in ["plip", "biomedclip"]:
        path = OUT / f"{name}_global_local"
        path.mkdir()
        if name == "plip":
            directory = ROOT / "data/models/huggingface/models--vinid--plip/snapshots" / MODEL_REVISION
            assert checksum(directory / "pytorch_model.bin") == baseline["weights_sha256"]
            processor = CLIPImageProcessor.from_pretrained(directory, local_files_only=True)
            assert processor.image_mean == MEAN and processor.image_std == STD
            model = CLIPVisionModelWithProjection.from_pretrained(directory, local_files_only=True).eval().requires_grad_(False)
            model_id, revision = MODEL_ID, MODEL_REVISION
            include_global = False
            weight_name = "pytorch_model.bin"
        else:
            directory = ROOT / "data/models/huggingface/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/snapshots" / BIOMED_REVISION
            config = json.loads((directory / "open_clip_config.json").read_text())
            assert config["preprocess_cfg"]["mean"] == MEAN and config["preprocess_cfg"]["std"] == STD
            state = torch.load(directory / "open_clip_pytorch_model.bin", map_location="cpu", weights_only=True)
            model = _build_vision_tower(config["model_cfg"]["embed_dim"], config["model_cfg"]["vision_cfg"])
            model.load_state_dict({k.removeprefix("visual."): v for k, v in state.items() if k.startswith("visual.")}, strict=True)
            model.eval().requires_grad_(False)
            del state
            gc.collect()
            processor = None
            model_id, revision = BIOMED_ID, BIOMED_REVISION
            include_global = True
            weight_name = "open_clip_pytorch_model.bin"
        arrays = []
        timings = {}
        for split, records in [("training", training), ("validation", queries)]:
            values, seconds = embed_views(records, model, processor, name, split, include_global)
            if name == "plip":
                global_vectors = np.load(OLD / "plip_pad" / f"{split}_embeddings.npy")
                values = np.concatenate([global_vectors[:, None, :], values], axis=1)
            assert values.shape == (len(records), 4, 512)
            np.save(path / f"{split}_embeddings.npy", values)
            arrays.append(values)
            timings[split] = seconds
        del model
        gc.collect()
        # The arrays are saved before database operations, so an interrupted
        # search does not lose the expensive embedding work.
        verification = index_and_search(path, f"pathvqa_train_{name}_global_local_v1", training, queries, *arrays, name)
        variants[name] = {"model": model_id, "revision": revision, "weights_sha256": checksum(directory / weight_name),
                          "collection": f"pathvqa_train_{name}_global_local_v1", "embedding_seconds": timings,
                          "plip_global_vectors_reused": name == "plip", "training_images": len(training),
                          "training_vector_count": len(training) * 4, "validation_images": len(queries),
                          "qa_pairs": 17971, "validation_answers_used_in_retrieval": False,
                          "top_k_saved": 20, "device": "cpu", "threads": 4,
                          "verification": verification,
                          "artifact_sha256": {p.name: checksum(p) for p in path.iterdir() if p.is_file()}}
        write_json(path / "summary.json", variants[name])
        del arrays
    # README and comparison code are included in the backup but may be
    # documented later. Every previously saved result must remain identical.
    for relative, info in preservation["files"].items():
        assert checksum(ROOT / relative) == info["sha256"], relative
    for split, digest in baseline["cleaned_source_sha256"].items():
        assert checksum(ROOT / f"data/pathvqa_clean/data/{split}.parquet") == digest
    write_json(OUT / "summary.json", {"variants": variants, "prior_results_unchanged": True,
                                    "protocol_sha256": checksum(OUT / "protocol.md"),
                                    "versions": {p: version(p) for p in ["torch", "transformers", "open_clip_torch", "qdrant-client", "numpy", "Pillow"]},
                                    "script_sha256": checksum(Path(__file__)),
                                    "created_at_utc": datetime.now(timezone.utc).isoformat()})
    print("Both multi-view runs complete. Existing results and source data preserved.", flush=True)


if __name__ == "__main__":
    main()
