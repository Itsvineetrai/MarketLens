"""Product catalog construction and semantic embedding generation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

SILVER_FILE = (
    PROJECT_ROOT
    / "data"
    / "silver"
    / "merrec"
    / "events.parquet"
)

CATALOG_FILE = (
    PROJECT_ROOT
    / "data"
    / "gold"
    / "merrec"
    / "product_catalog.parquet"
)

CONTENT_ARTIFACT_DIR = (
    PROJECT_ROOT
    / "data"
    / "artifacts"
    / "content"
)

EMBEDDING_FILE = (
    CONTENT_ARTIFACT_DIR
    / "product_embeddings.npy"
)

EMBEDDING_MANIFEST_FILE = (
    CONTENT_ARTIFACT_DIR
    / "product_embedding_manifest.json"
)


# ============================================================
# CATALOG CONFIGURATION
# ============================================================

METADATA_FIELDS = [
    "name",
    "c0_name",
    "c1_name",
    "c2_name",
    "brand_name",
]

REQUIRED_COLUMNS = [
    "product_id",
    "item_id",
    "stime",
    "event_id",
    *METADATA_FIELDS,
]


# ============================================================
# EMBEDDING CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384

EMBEDDING_BATCH_SIZE = 128

EMBEDDING_DEVICE = "cpu"


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def clean_text(value) -> str:
    """
    Normalize metadata values.

    Missing values become empty strings.
    No artificial metadata is introduced.
    """

    if pd.isna(value):
        return ""

    return " ".join(str(value).split())


def build_product_text(row: pd.Series) -> str:
    """
    Construct a semantic description for one product.

    Only stable product-level attributes are included.
    """

    labels = {
        "name": "Product",
        "c0_name": "Category",
        "c1_name": "Subcategory",
        "c2_name": "Category detail",
        "brand_name": "Brand",
    }

    parts = []

    for column, label in labels.items():

        value = clean_text(row[column])

        if value:
            parts.append(f"{label}: {value}")

    return "\n".join(parts)


# ============================================================
# PRODUCT CATALOG CONSTRUCTION
# ============================================================

def build_product_catalog(
    events_path: Path = SILVER_FILE,
    output_path: Path = CATALOG_FILE,
) -> pd.DataFrame:
    """
    Build one deterministic metadata record per product_id.

    Representative metadata is selected from the earliest
    observed event.

    Tie-breaking:
        1. stime
        2. item_id
        3. event_id
        4. original source row order

    Listing-dependent attributes such as price, condition,
    size, and color are excluded from semantic text.
    """

    events_path = Path(events_path)
    output_path = Path(output_path)

    if not events_path.exists():
        raise FileNotFoundError(
            f"Silver events file not found: {events_path}"
        )

    events = pd.read_parquet(events_path)

    missing_columns = sorted(
        set(REQUIRED_COLUMNS) - set(events.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Silver data is missing required columns: "
            f"{missing_columns}"
        )

    # Preserve original row order as the final tie-breaker.
    events["_source_row"] = np.arange(
        len(events),
        dtype=np.int64,
    )

    events["stime"] = pd.to_datetime(
        events["stime"],
        errors="coerce",
    )

    events = events.dropna(
        subset=[
            "product_id",
            "stime",
            "item_id",
        ]
    ).copy()

    if events.empty:
        raise ValueError(
            "No valid product records found."
        )

    # Deterministic representative selection.
    events = events.sort_values(
        by=[
            "product_id",
            "stime",
            "item_id",
            "event_id",
            "_source_row",
        ],
        kind="mergesort",
    )

    catalog = (
        events.drop_duplicates(
            subset=["product_id"],
            keep="first",
        )
        [
            [
                "product_id",
                "item_id",
                "stime",
                *METADATA_FIELDS,
            ]
        ]
        .rename(
            columns={
                "item_id": "representative_item_id",
                "stime": "first_seen",
            }
        )
        .reset_index(drop=True)
    )

    # Generate semantic descriptions.
    catalog["embedding_text"] = catalog.apply(
        build_product_text,
        axis=1,
    )

    # Integrity checks.
    if catalog["product_id"].duplicated().any():
        raise AssertionError(
            "Duplicate product IDs detected."
        )

    if catalog["first_seen"].isna().any():
        raise AssertionError(
            "Missing first_seen timestamps detected."
        )

    if catalog["embedding_text"].str.strip().eq("").any():
        raise AssertionError(
            "Empty product descriptions detected."
        )

    # Stable product ordering.
    catalog = catalog.sort_values(
        "product_id",
        kind="mergesort",
    ).reset_index(drop=True)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Atomic Parquet persistence.
    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        catalog.to_parquet(
            temporary_path,
            index=False,
            compression="zstd",
        )

        temporary_path.replace(output_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print("\n========== PRODUCT CATALOG ==========")

    print(f"Source records: {len(events):,}")
    print(f"Unique products: {len(catalog):,}")
    print(f"Output: {output_path}")

    print(
        "Products with brand:",
        int(catalog["brand_name"].notna().sum()),
    )

    print(
        "Products with category detail:",
        int(catalog["c2_name"].notna().sum()),
    )

    print(
        "First observed:",
        catalog["first_seen"].min(),
    )

    print(
        "Last observed:",
        catalog["first_seen"].max(),
    )

    print("\nSample descriptions:")

    for description in catalog["embedding_text"].head(3):
        print("\n" + description)

    return catalog


# ============================================================
# PRODUCT ID HASH
# ============================================================

def calculate_product_id_hash(
    product_ids: list[str],
) -> str:
    """
    Generate a SHA-256 fingerprint of ordered product IDs.

    This ensures embedding rows can be mapped back to
    the exact catalog ordering.
    """

    payload = "\n".join(product_ids).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


# ============================================================
# SEMANTIC EMBEDDING GENERATION
# ============================================================

def generate_product_embeddings(
    catalog_path: Path = CATALOG_FILE,
) -> dict:
    """
    Generate normalized semantic embeddings for products.

    Model:
        sentence-transformers/all-MiniLM-L6-v2

    Output:
        NumPy float32 matrix of shape (products, 384)

    Every row corresponds to the product_id at the same
    position in the sorted product catalog.
    """

    catalog_path = Path(catalog_path)

    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Product catalog not found: {catalog_path}"
        )

    catalog = pd.read_parquet(catalog_path)

    required_columns = {
        "product_id",
        "embedding_text",
    }

    if not required_columns.issubset(catalog.columns):
        raise ValueError(
            f"Catalog must contain: {required_columns}"
        )

    # Ensure deterministic ordering.
    catalog = catalog.sort_values(
        "product_id",
        kind="mergesort",
    ).reset_index(drop=True)

    if catalog["product_id"].duplicated().any():
        raise ValueError(
            "Duplicate product IDs in catalog."
        )

    texts = catalog["embedding_text"].tolist()

    if not texts:
        raise ValueError(
            "Product catalog is empty."
        )

    if any(
        not isinstance(text, str) or not text.strip()
        for text in texts
    ):
        raise ValueError(
            "Catalog contains invalid embedding descriptions."
        )

    product_ids = (
        catalog["product_id"]
        .astype(str)
        .tolist()
    )

    product_id_hash = calculate_product_id_hash(
        product_ids
    )

    CONTENT_ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n========== EMBEDDING GENERATION ==========")

    print("Model:", EMBEDDING_MODEL)
    print("Products:", f"{len(texts):,}")
    print("Batch size:", EMBEDDING_BATCH_SIZE)
    print("Device:", EMBEDDING_DEVICE)

    # Load pretrained model.
    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=EMBEDDING_DEVICE,
    )

    # Generate semantic embeddings.
    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        precision="float32",
    )

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32,
    )

    # --------------------------------------------------------
    # EMBEDDING VALIDATION
    # --------------------------------------------------------

    expected_shape = (
        len(catalog),
        EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}. "
            f"Expected: {expected_shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain NaN or infinite values."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-4,
    ):
        raise ValueError(
            "Embedding vectors are not L2-normalized."
        )

    # --------------------------------------------------------
    # ATOMIC EMBEDDING PERSISTENCE
    # --------------------------------------------------------

    temporary_embedding_file = (
        EMBEDDING_FILE.with_suffix(".npy.tmp")
    )

    try:
        with temporary_embedding_file.open("wb") as file:
            np.save(
                file,
                embeddings,
                allow_pickle=False,
            )

        temporary_embedding_file.replace(
            EMBEDDING_FILE
        )

    finally:
        if temporary_embedding_file.exists():
            temporary_embedding_file.unlink()

    # --------------------------------------------------------
    # MANIFEST
    # --------------------------------------------------------

    manifest = {
        "model": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "normalization": "l2",
        "dtype": "float32",
        "device": EMBEDDING_DEVICE,
        "batch_size": EMBEDDING_BATCH_SIZE,
        "product_count": len(product_ids),
        "product_id_sha256": product_id_hash,
        "catalog_file": str(catalog_path),
        "embedding_file": str(EMBEDDING_FILE),
    }

    temporary_manifest = (
        EMBEDDING_MANIFEST_FILE.with_suffix(
            ".json.tmp"
        )
    )

    try:
        temporary_manifest.write_text(
            json.dumps(
                manifest,
                indent=4,
            ),
            encoding="utf-8",
        )

        temporary_manifest.replace(
            EMBEDDING_MANIFEST_FILE
        )

    finally:
        if temporary_manifest.exists():
            temporary_manifest.unlink()

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("\n========== EMBEDDING RESULTS ==========")

    print("Shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)
    print("Dimensions:", embeddings.shape[1])

    print(
        "Average vector norm:",
        round(float(norms.mean()), 6),
    )

    print(
        "Embedding size (MB):",
        round(
            EMBEDDING_FILE.stat().st_size
            / (1024 ** 2),
            2,
        ),
    )

    print("Saved:", EMBEDDING_FILE)
    print("Manifest:", EMBEDDING_MANIFEST_FILE)

    return manifest


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    # Rebuild catalog only when the source data changes.
    catalog = build_product_catalog()

    # Generate semantic vectors.
    generate_product_embeddings()