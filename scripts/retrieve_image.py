"""Retrieve training references for one image using BiomedCLIP global/local views."""

import argparse
import json
from pathlib import Path

import numpy as np
from open_clip.model import _build_vision_tower
from PIL import Image
from qdrant_client import QdrantClient, models
import torch
from torchvision.transforms import functional as TF

from compare_multiview import MEAN, STD, boxes, read_rgb
from compare_retrieval import BIOMED_ID, BIOMED_REVISION, pad, read_lines
from embed_and_retrieve import check_vectors, checksum
from setup_qdrant import DATABASE_PATH


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/multiview_comparison/biomedclip_global_local"
COLLECTION = "pathvqa_train_biomedclip_global_local_v1"


class ImageRetriever:
    """Load the saved encoder and collection once for repeated image queries."""

    def __init__(self):
        if not DATABASE_PATH.is_dir():
            raise FileNotFoundError(f"The existing Qdrant database is missing: {DATABASE_PATH}")
        summary = json.loads((RUN / "summary.json").read_text())
        if (summary["model"], summary["revision"], summary["collection"]) != (
            BIOMED_ID, BIOMED_REVISION, COLLECTION
        ):
            raise ValueError("The saved run does not match the selected BiomedCLIP model and collection.")

        prepared = ROOT / "data/prepared/train"
        prepared_summary = json.loads((prepared / "summary.json").read_text())
        if checksum(prepared / "records.jsonl") != prepared_summary["records_sha256"]:
            raise ValueError("The prepared training records have changed.")
        records = read_lines(prepared / "records.jsonl")
        self.point_order = {r["point_id"]: i for i, r in enumerate(records)}
        self.image_ids = {r["point_id"]: r["image_id"] for r in records}
        self.training_ids = set(self.image_ids.values())
        self.count = len(records)
        if (self.count != summary["training_images"] or len(self.point_order) != self.count
                or len(self.training_ids) != self.count or any(r["split"] != "train" for r in records)):
            raise ValueError("Expected distinct training-image records matching the saved run.")

        directory = ROOT / "data/models/huggingface" / (
            "models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/snapshots"
        ) / BIOMED_REVISION
        if checksum(directory / "open_clip_pytorch_model.bin") != summary["weights_sha256"]:
            raise ValueError("The cached BiomedCLIP weights do not match the saved run.")
        config = json.loads((directory / "open_clip_config.json").read_text())
        if config["preprocess_cfg"]["mean"] != MEAN or config["preprocess_cfg"]["std"] != STD:
            raise ValueError("The cached model normalization differs from the saved view protocol.")

        self.client = QdrantClient(path=str(DATABASE_PATH))
        try:
            if not self.client.collection_exists(COLLECTION):
                raise ValueError(f"The existing collection is missing: {COLLECTION}")
            vectors = self.client.get_collection(COLLECTION).config.params.vectors
            if not isinstance(vectors, dict) or set(vectors) != {"global", "local"}:
                raise ValueError("Expected the existing global/local vector fields.")
            if any(v.size != 512 or v.distance != models.Distance.COSINE for v in vectors.values()):
                raise ValueError("Expected 512-dimensional cosine vectors.")
            local = vectors["local"].multivector_config
            if local is None or local.comparator != models.MultiVectorComparator.MAX_SIM:
                raise ValueError("Expected MAX_SIM for local vectors.")
            if self.client.count(COLLECTION, exact=True).count != self.count:
                raise ValueError("The collection size differs from the saved training index.")

            torch.set_num_threads(4)
            self.model = _build_vision_tower(config["model_cfg"]["embed_dim"], config["model_cfg"]["vision_cfg"])
            state = torch.load(directory / "open_clip_pytorch_model.bin", map_location="cpu", weights_only=True)
            self.model.load_state_dict(
                {k.removeprefix("visual."): v for k, v in state.items() if k.startswith("visual.")}, strict=True
            )
            self.model.eval().requires_grad_(False)
        except Exception:
            self.client.close()
            raise

    def retrieve(self, image_path, top_k=5):
        if type(top_k) is not int or not 1 <= top_k <= self.count:
            raise ValueError(f"top_k must be between 1 and {self.count}.")
        image_path = Path(image_path).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        image, warnings = read_rgb(image_path)
        crop_boxes = boxes(*image.size)
        views = [pad(image, MEAN)] + [
            image.crop(box).resize((224, 224), Image.Resampling.BICUBIC) for box in crop_boxes
        ]
        inputs = torch.stack([TF.normalize(TF.to_tensor(view), MEAN, STD) for view in views])
        with torch.inference_mode():
            vectors = torch.nn.functional.normalize(self.model(inputs), dim=-1).cpu().numpy().astype(np.float32)
        check_vectors(vectors, 4)

        # Fusion uses every reference, as in the experiment, rather than two truncated lists.
        global_hits = self.client.query_points(
            COLLECTION, using="global", query=vectors[0].tolist(), limit=self.count, with_payload=False
        ).points
        local_hits = self.client.query_points(
            COLLECTION, using="local", query=vectors[1:].tolist(), limit=self.count, with_payload=False
        ).points
        expected = set(self.point_order)
        if (len(global_hits) != self.count or len(local_hits) != self.count
                or {str(h.id) for h in global_hits} != expected or {str(h.id) for h in local_hits} != expected):
            raise ValueError("Search results do not cover the saved training points exactly once.")
        global_scores = {str(h.id): np.float32(h.score) for h in global_hits}
        local_scores = {str(h.id): np.float32(h.score / 3) for h in local_hits}
        scores = {key: 0.5 * global_scores[key] + 0.5 * local_scores[key] for key in self.point_order}
        selected = sorted(scores, key=lambda key: (-scores[key], self.point_order[key]))[:top_k]
        points = self.client.retrieve(COLLECTION, ids=selected, with_payload=True, with_vectors=False)
        payloads = {str(p.id): p.payload for p in points}
        if set(payloads) != set(selected):
            raise ValueError("Some retrieved points are missing their annotations.")
        hits = []
        for rank, point_id in enumerate(selected, 1):
            payload = payloads[point_id]
            if (payload.get("split") != "train" or payload.get("image_id") != self.image_ids[point_id]
                    or payload.get("embedding_model") != "biomedclip"
                    or payload.get("view_protocol") != "global_local_v1"):
                raise ValueError("Retrieved metadata does not match the selected training index.")
            hits.append({"rank": rank, "image_id": payload["image_id"], "point_id": point_id,
                         "image_path": payload["image_path"], "score": float(scores[point_id]),
                         "global_score": float(global_scores[point_id]), "local_score": float(local_scores[point_id]),
                         "qa_pairs": payload["qa_pairs"]})
        image_id = checksum(image_path)
        return {"query_image": str(image_path), "query_image_id": image_id,
                "oriented_size": list(image.size), "local_boxes_xyxy": crop_boxes, "image_warnings": warnings,
                "exact_training_overlap": image_id in self.training_ids,
                "model": BIOMED_ID, "revision": BIOMED_REVISION, "collection": COLLECTION,
                "view_protocol": "global_local_v1", "top_k": top_k,
                "score_formula": "0.5 * global_cosine + 0.5 * mean_best_local_cosine", "hits": hits}

    def close(self):
        self.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a local image")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, help="Save JSON to a new file instead of printing it")
    args = parser.parse_args()
    if not args.image.expanduser().is_file():
        parser.error(f"Image file not found: {args.image}")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.output is not None and args.output.expanduser().exists():
        parser.error("The output already exists; choose a new filename")
    retriever = ImageRetriever()
    try:
        result = retriever.retrieve(args.image, args.top_k)
    finally:
        retriever.close()
    content = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        output = args.output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            handle.write(content)
        print(f"Saved {len(result['hits'])} references to {output}")


if __name__ == "__main__":
    main()
