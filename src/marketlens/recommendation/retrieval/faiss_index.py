"""FAISS index build, persistence and nearest-neighbour retrieval."""
"""Exact FAISS content-based product retrieval."""

import hashlib
import json
import os
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

CONTENT_DIR = PROJECT_ROOT / "data" / "artifacts" / "content"

CATALOG_FILE = (
    PROJECT_ROOT
    / "data"
    / "gold"
    / "merrec"
    / "product_catalog.parquet"
)

EMBEDDING_FILE = CONTENT_DIR / "product_embeddings.npy"
EMBEDDING_MANIFEST_FILE = (
    CONTENT_DIR / "product_embedding_manifest.json"
)

INDEX_FILE = CONTENT_DIR / "product_index.faiss"
PRODUCT_IDS_FILE = CONTENT_DIR / "product_ids.json"
INDEX_MANIFEST_FILE = CONTENT_DIR / "faiss_index_manifest.json"

EXPECTED_DIMENSION = 384

DEFAULT_TOP_K = 20
DEFAULT_INITIAL_CANDIDATES = 100


# ---------------------------------------------------------
# VALIDATION UTILITIES
# ---------------------------------------------------------

def calculate_product_id_hash(product_ids: list[str]) -> str:
    """Calculate SHA256 for an ordered product ID list."""

    payload = "\n".join(product_ids).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def load_catalog(
    catalog_path: Path = CATALOG_FILE,
) -> pd.DataFrame:
    """Load and validate the product catalog."""

    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Product catalog not found: {catalog_path}"
        )

    catalog = pd.read_parquet(catalog_path)

    required_columns = {
        "product_id",
        "first_seen",
    }

    missing = required_columns - set(catalog.columns)

    if missing:
        raise ValueError(
            f"Catalog missing required columns: {sorted(missing)}"
        )

    catalog["product_id"] = (
        catalog["product_id"].astype(str)
    )

    catalog["first_seen"] = pd.to_datetime(
        catalog["first_seen"],
        errors="raise",
    )

    catalog = catalog.sort_values(
        "product_id",
        kind="stable",
    ).reset_index(drop=True)

    if catalog["product_id"].duplicated().any():
        raise ValueError(
            "Catalog contains duplicate product IDs."
        )

    if catalog["first_seen"].isna().any():
        raise ValueError(
            "Catalog contains missing first_seen timestamps."
        )

    return catalog


def load_embedding_manifest() -> dict:
    """Load the embedding manifest."""

    if not EMBEDDING_MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"Embedding manifest not found: "
            f"{EMBEDDING_MANIFEST_FILE}"
        )

    with open(
        EMBEDDING_MANIFEST_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


# ---------------------------------------------------------
# INDEX BUILDING
# ---------------------------------------------------------

def build_faiss_index() -> dict:
    """
    Build an exact inner-product FAISS index.

    Embeddings are already L2-normalized, so inner product
    represents cosine similarity.
    """

    CONTENT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not EMBEDDING_FILE.exists():
        raise FileNotFoundError(
            f"Embeddings not found: {EMBEDDING_FILE}"
        )

    catalog = load_catalog()
    embedding_manifest = load_embedding_manifest()

    product_ids = catalog["product_id"].tolist()

    expected_hash = calculate_product_id_hash(
        product_ids
    )

    # Validate catalog-to-embedding alignment.
    if expected_hash != embedding_manifest["product_id_sha256"]:
        raise ValueError(
            "Product ID hash mismatch. "
            "Catalog ordering or product IDs have changed."
        )

    embeddings = np.load(
        EMBEDDING_FILE,
        mmap_mode="r",
    )

    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must be a 2D matrix."
        )

    if embeddings.shape[0] != len(product_ids):
        raise ValueError(
            "Embedding count does not match catalog count."
        )

    if embeddings.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION} dimensions, "
            f"received {embeddings.shape[1]}."
        )

    if embeddings.shape[0] != embedding_manifest["product_count"]:
        raise ValueError(
            "Embedding manifest product count mismatch."
        )

    # FAISS expects contiguous float32 arrays.
    vectors = np.ascontiguousarray(
        embeddings,
        dtype=np.float32,
    )

    if not np.isfinite(vectors).all():
        raise ValueError(
            "Embedding matrix contains NaN or infinite values."
        )

    # IndexFlatIP = exact inner-product search.
    index = faiss.IndexFlatIP(
        EXPECTED_DIMENSION
    )

    index.add(vectors)

    if index.ntotal != len(product_ids):
        raise RuntimeError(
            "FAISS index size does not match product catalog."
        )

    # Save index atomically.
    temporary_index = INDEX_FILE.with_suffix(
        ".faiss.tmp"
    )

    faiss.write_index(
        index,
        str(temporary_index),
    )

    os.replace(
        temporary_index,
        INDEX_FILE,
    )

    # Persist product ID ordering.
    temporary_ids = PRODUCT_IDS_FILE.with_suffix(
        ".json.tmp"
    )

    with open(
        temporary_ids,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            product_ids,
            file,
            ensure_ascii=False,
        )

    os.replace(
        temporary_ids,
        PRODUCT_IDS_FILE,
    )

    # Persist index metadata.
    index_manifest = {
        "index_type": "IndexFlatIP",
        "similarity": "cosine_similarity",
        "dimension": EXPECTED_DIMENSION,
        "product_count": len(product_ids),
        "product_id_sha256": expected_hash,
        "embedding_model": embedding_manifest["model"],
        "embedding_file": str(EMBEDDING_FILE),
        "catalog_file": str(CATALOG_FILE),
        "index_file": str(INDEX_FILE),
        "product_ids_file": str(PRODUCT_IDS_FILE),
        "temporal_filter": "first_seen < prediction_time",
    }

    temporary_manifest = INDEX_MANIFEST_FILE.with_suffix(
        ".json.tmp"
    )

    with open(
        temporary_manifest,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            index_manifest,
            file,
            indent=4,
        )

    os.replace(
        temporary_manifest,
        INDEX_MANIFEST_FILE,
    )

    print("\nFAISS INDEX BUILD")
    print("-------------------------")
    print("Index type:", index.__class__.__name__)
    print("Products indexed:", index.ntotal)
    print("Dimensions:", EXPECTED_DIMENSION)
    print("Similarity: Cosine")
    print("Index:", INDEX_FILE)
    print("Product mapping:", PRODUCT_IDS_FILE)

    return index_manifest


# ---------------------------------------------------------
# INDEX LOADING
# ---------------------------------------------------------

class ContentIndex:
    """Loaded FAISS index with temporal product metadata."""

    def __init__(
        self,
        index: faiss.Index,
        product_ids: list[str],
        first_seen: np.ndarray,
    ):
        self.index = index
        self.product_ids = product_ids
        self.first_seen = first_seen

        self.product_to_position = {
            product_id: position
            for position, product_id in enumerate(product_ids)
        }

        self.dimension = index.d

        if index.ntotal != len(product_ids):
            raise ValueError(
                "FAISS index and product mapping are misaligned."
            )

        if len(first_seen) != len(product_ids):
            raise ValueError(
                "Temporal metadata and product mapping are misaligned."
            )


def load_faiss_index() -> ContentIndex:
    """Load the persisted index and validate its artifacts."""

    required_files = [
        INDEX_FILE,
        PRODUCT_IDS_FILE,
        INDEX_MANIFEST_FILE,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required FAISS artifact missing: {path}"
            )

    with open(
        INDEX_MANIFEST_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    with open(
        PRODUCT_IDS_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        product_ids = json.load(file)

    catalog = load_catalog()

    catalog_ids = catalog["product_id"].tolist()

    if product_ids != catalog_ids:
        raise ValueError(
            "Persisted product mapping does not match current catalog."
        )

    actual_hash = calculate_product_id_hash(
        product_ids
    )

    if actual_hash != manifest["product_id_sha256"]:
        raise ValueError(
            "Persisted product ID hash does not match index manifest."
        )

    index = faiss.read_index(
        str(INDEX_FILE)
    )

    if index.d != EXPECTED_DIMENSION:
        raise ValueError(
            "Loaded FAISS index has an unexpected dimension."
        )

    if index.ntotal != len(product_ids):
        raise ValueError(
            "Loaded FAISS index has an unexpected product count."
        )

    first_seen = (
        catalog["first_seen"]
        .to_numpy(dtype="datetime64[ns]")
    )

    print("\nFAISS INDEX LOADED")
    print("-------------------------")
    print("Products:", index.ntotal)
    print("Dimensions:", index.d)

    return ContentIndex(
        index=index,
        product_ids=product_ids,
        first_seen=first_seen,
    )


# ---------------------------------------------------------
# QUERY EMBEDDING
# ---------------------------------------------------------

def build_session_embedding(
    history_product_ids: list[str],
    content_index: ContentIndex,
    embeddings_path: Path = EMBEDDING_FILE,
) -> np.ndarray:
    """
    Create a normalized session vector from historical products.

    Uses mean pooling over available product embeddings.
    The target product must never be included in history.
    """

    if not history_product_ids:
        raise ValueError(
            "Cannot create a session embedding from empty history."
        )

    embeddings = np.load(
        embeddings_path,
        mmap_mode="r",
    )

    positions = [
        content_index.product_to_position[product_id]
        for product_id in history_product_ids
        if product_id in content_index.product_to_position
    ]

    if not positions:
        raise ValueError(
            "No historical products have available embeddings."
        )

    history_vectors = np.asarray(
        embeddings[positions],
        dtype=np.float32,
    )

    session_vector = history_vectors.mean(
        axis=0,
        dtype=np.float32,
    )

    norm = np.linalg.norm(session_vector)

    if norm == 0 or not np.isfinite(norm):
        raise ValueError(
            "Invalid session embedding."
        )

    session_vector /= norm

    return np.ascontiguousarray(
        session_vector.reshape(1, -1),
        dtype=np.float32,
    )


# ---------------------------------------------------------
# TEMPORAL CONTENT RETRIEVAL
# ---------------------------------------------------------

def search_products(
    query_embedding: np.ndarray,
    prediction_time,
    content_index: ContentIndex,
    top_k: int = DEFAULT_TOP_K,
    initial_candidates: int = DEFAULT_INITIAL_CANDIDATES,
) -> list[dict]:
    """
    Retrieve top-K products eligible at prediction time.

    Temporal rule:
        first_seen < prediction_time

    Adaptive over-fetching ensures enough temporally
    eligible candidates are returned without searching
    the entire catalog for every query.
    """

    if top_k < 1:
        raise ValueError(
            "top_k must be positive."
        )

    if initial_candidates < top_k:
        raise ValueError(
            "initial_candidates must be >= top_k."
        )

    query = np.asarray(
        query_embedding,
        dtype=np.float32,
    )

    if query.ndim == 1:
        query = query.reshape(1, -1)

    if query.shape != (1, content_index.dimension):
        raise ValueError(
            "Query embedding has an invalid shape."
        )

    if not np.isfinite(query).all():
        raise ValueError(
            "Query embedding contains invalid values."
        )

    norm = np.linalg.norm(query)

    if norm == 0:
        raise ValueError(
            "Query embedding cannot be zero."
        )

    # Ensure normalized query for cosine similarity.
    query = np.ascontiguousarray(
        query / norm,
        dtype=np.float32,
    )

    prediction_time = pd.Timestamp(
        prediction_time
    )

    if prediction_time.tz is not None:
        prediction_time = prediction_time.tz_convert(
            None
        )

    prediction_time = prediction_time.to_datetime64()

    total_products = content_index.index.ntotal

    candidate_count = min(
        initial_candidates,
        total_products,
    )

    eligible_results = []

    while True:

        scores, positions = content_index.index.search(
            query,
            candidate_count,
        )

        eligible_results = []

        for score, position in zip(
            scores[0],
            positions[0],
        ):

            if position < 0:
                continue

            # Strict temporal eligibility.
            if (
                content_index.first_seen[position]
                < prediction_time
            ):
                eligible_results.append(
                    {
                        "product_id": content_index.product_ids[position],
                        "similarity": float(score),
                    }
                )

                if len(eligible_results) == top_k:
                    break

        # Enough eligible candidates found.
        if len(eligible_results) >= top_k:
            break

        # Entire catalog has been searched.
        if candidate_count >= total_products:
            break

        # Expand search while preserving exact ranking.
        candidate_count = min(
            candidate_count * 2,
            total_products,
        )

    return eligible_results[:top_k]


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    build_faiss_index()

    content_index = load_faiss_index()

    print("\nFAISS retrieval artifacts are ready.")