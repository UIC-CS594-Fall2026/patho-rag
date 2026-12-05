"""Create the persistent local collection for training-image embeddings."""

from pathlib import Path

from qdrant_client import QdrantClient, models


DATABASE_PATH = Path(__file__).resolve().parents[1] / "data" / "qdrant"
COLLECTION_NAME = "pathvqa_train_plip"
VECTOR_SIZE = 512


def setup_qdrant(database_path=DATABASE_PATH):
    client = QdrantClient(path=str(database_path))
    try:
        exists = client.collection_exists(COLLECTION_NAME)
        if not exists:
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )

        collection = client.get_collection(COLLECTION_NAME)
        vectors = collection.config.params.vectors
        if not isinstance(vectors, models.VectorParams) or (
            vectors.size != VECTOR_SIZE or vectors.distance != models.Distance.COSINE
        ):
            raise ValueError(
                f"{COLLECTION_NAME} must use one {VECTOR_SIZE}-dimensional cosine vector. "
                "The existing collection was left unchanged."
            )

        action = "Reused" if exists else "Created"
        print(f"{action} {COLLECTION_NAME} at {database_path}")
        print(f"Vector size: {vectors.size}; distance: {vectors.distance.value}")
        print(f"Stored image records: {collection.points_count}")
    finally:
        client.close()


if __name__ == "__main__":
    setup_qdrant()
