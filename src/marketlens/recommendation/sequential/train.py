"""SASRec training loop, checkpoints and reproducibility controls."""
"""SASRec training and chronological evaluation pipeline."""

import json
import random
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn

from marketlens.evaluation.metrics import evaluate_ranking
from marketlens.evaluation.slices import evaluate_slices
from marketlens.recommendation.sequential.sasrec import SASRec


PROJECT_ROOT = Path(__file__).resolve().parents[4]

SPLIT_DIR = PROJECT_ROOT / "data/gold/merrec/splits"
ARTIFACT_DIR = PROJECT_ROOT / "data/artifacts"

TRAIN_FILE = SPLIT_DIR / "train.parquet"
VALIDATION_FILE = SPLIT_DIR / "validation.parquet"

MODEL_FILE = ARTIFACT_DIR / "sasrec_model.pt"
METRICS_FILE = ARTIFACT_DIR / "sasrec_baseline.json"

DEVICE = torch.device("cpu")

SEED = 42

MAX_SEQUENCE_LENGTH = 50
EMBEDDING_DIM = 64
NUM_HEADS = 2
NUM_LAYERS = 2
DROPOUT = 0.2

BATCH_SIZE = 128
NEGATIVE_SAMPLES = 5
EPOCHS = 5

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

K_VALUES = (5, 10, 20)
CANDIDATE_BATCH_SIZE = 2048


def set_seed() -> None:
    """Set random seeds for reproducibility."""

    random.seed(SEED)
    torch.manual_seed(SEED)


def load_sequences(path: Path) -> list:
    """Load chronological sequence records from Parquet."""

    if not path.exists():
        raise FileNotFoundError(path)

    return pq.read_table(path).to_pylist()


def extract_products(sequence: dict) -> list:
    """Extract valid product IDs while preserving interaction order."""

    return [
        product
        for product in sequence["product_ids"]
        if product is not None
    ]


def build_vocabulary(train_sequences: list) -> dict:
    """Build product vocabulary exclusively from training data."""

    products = sorted({
        product
        for sequence in train_sequences
        for product in extract_products(sequence)
    })

    # ID 0 is reserved for padding.
    return {
        product: index + 1
        for index, product in enumerate(products)
    }


def build_training_examples(sequences, product_to_id):
    """
    Generate chronological prefix-to-next-item training examples.

    Each example contains:
        history: products before the target
        target: next product
        sequence_products: all products in the original sequence

    The full sequence product set prevents false-negative sampling.
    """
    examples = []

    for sequence in sequences:
        products = extract_products(sequence)

        # Keep only products present in the training vocabulary.
        product_ids = [
            product_to_id[product]
            for product in products
            if product in product_to_id
        ]

        if len(product_ids) < 2:
            continue

        # Shared immutable set: avoids duplicating it for every example.
        sequence_products = frozenset(product_ids)

        for index in range(1, len(product_ids)):
            history = product_ids[max(0, index - MAX_SEQUENCE_LENGTH):index]
            target = product_ids[index]

            examples.append(
                (history, target, sequence_products)
            )

    return examples


def pad_sequences(sequences: list) -> tuple:
    """Right-pad sequences and return their original lengths."""

    lengths = torch.tensor(
        [len(sequence) for sequence in sequences],
        dtype=torch.long,
    )

    max_length = max(lengths).item()

    input_ids = torch.zeros(
        len(sequences),
        max_length,
        dtype=torch.long,
    )

    for index, sequence in enumerate(sequences):
        input_ids[index, :len(sequence)] = torch.tensor(
            sequence,
            dtype=torch.long,
        )

    return input_ids.to(DEVICE), lengths.to(DEVICE)


def sample_negatives(
    histories,
    targets,
    excluded_products,
    num_items,
    rng,
    num_negatives=NEGATIVE_SAMPLES,
):
    """
    Sample unique implicit negatives.

    Excludes:
    - Padding ID 0
    - Every product in the complete sequence
    - Duplicate negative samples within a row
    """
    batch_size = len(histories)

    if not (
        len(targets) == batch_size
        and len(excluded_products) == batch_size
    ):
        raise ValueError("Negative sampling inputs must have equal lengths.")

    if num_items <= 1:
        raise ValueError("Vocabulary must contain at least one product.")

    negatives = []

    for history, target, sequence_products in zip(
        histories, targets, excluded_products
    ):
        excluded = set(sequence_products)
        excluded.update(history)
        excluded.add(target)
        excluded.add(0)

        available_count = (num_items - 1) - len(
            {item for item in excluded if 1 <= item < num_items}
        )

        if available_count < num_negatives:
            raise ValueError(
                f"Only {available_count} valid negatives available; "
                f"{num_negatives} required."
            )

        sampled = set()

        while len(sampled) < num_negatives:
            candidate = rng.randint(1, num_items - 1)

            if candidate not in excluded:
                sampled.add(candidate)

        negatives.append(list(sampled))

    return torch.tensor(negatives, dtype=torch.long)

def train_epoch(
    model: SASRec,
    optimizer: torch.optim.Optimizer,
    examples: list,
    num_items: int,
    rng: random.Random,
) -> float:
    """Train SASRec for one epoch."""

    model.train()

    indices = list(range(len(examples)))
    rng.shuffle(indices)

    total_loss = 0.0
    total_examples = 0

    loss_function = nn.BCEWithLogitsLoss()
    epoch_start = time.perf_counter()
    for batch_number, start in enumerate(
        range(0, len(indices), BATCH_SIZE)
    ):

        batch_indices = indices[start:start + BATCH_SIZE]

        batch = [
            examples[index]
            for index in batch_indices
        ]

        histories = [example[0] for example in batch]
        targets = [example[1] for example in batch]
        excluded_products = [example[2] for example in batch]

        input_ids, lengths = pad_sequences(histories)

        target_ids = torch.tensor(
            targets,
            dtype=torch.long,
            device=DEVICE,
        )

        negative_ids = sample_negatives(
            histories=histories,
            targets=targets,
            excluded_products=excluded_products,
            num_items=num_items,
            rng=rng,
        )

        optimizer.zero_grad(set_to_none=True)

        hidden_states = model.encode(input_ids)

        batch_indices_tensor = torch.arange(
            len(histories),
            device=DEVICE,
        )

        # Select the representation at the final valid position.
        final_hidden = hidden_states[
            batch_indices_tensor,
            lengths - 1,
        ]

        positive_scores = model.score_items(
            final_hidden,
            target_ids.unsqueeze(1),
        ).squeeze(1)

        negative_scores = model.score_items(
            final_hidden,
            negative_ids,
        )

        # Binary classification: positive versus sampled negatives.
        logits = torch.cat(
            [positive_scores.unsqueeze(1), negative_scores],
            dim=1,
        )

        labels = torch.zeros_like(logits)
        labels[:, 0] = 1.0

        loss = loss_function(logits, labels)

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()
        if (batch_number + 1) % 100 == 0:
            elapsed = time.perf_counter() - epoch_start

            print(
            f"Batch {batch_number + 1}/{len(indices) // BATCH_SIZE + 1} "
            f"| Elapsed: {elapsed:.1f}s "
            f"| Avg time/batch: {elapsed / (batch_number + 1):.2f}s",
            flush=True,
        )

        total_loss += loss.item() * len(batch)
        total_examples += len(batch)

    return total_loss / max(total_examples, 1)


def generate_recommendations(
    model: SASRec,
    validation_sequences: list,
    product_to_id: dict,
) -> tuple:
    """Generate top-20 recommendations over the training catalog."""

    model.eval()

    id_to_product = {
        index: product
        for product, index in product_to_id.items()
    }

    catalog_ids = torch.tensor(
        list(id_to_product.keys()),
        dtype=torch.long,
        device=DEVICE,
    )

    recommendations = []
    targets = []

    with torch.no_grad():

        for start in range(
            0,
            len(validation_sequences),
            BATCH_SIZE,
        ):

            batch = validation_sequences[
                start:start + BATCH_SIZE
            ]

            histories = []
            batch_targets = []

            for sequence in batch:

                products = extract_products(sequence)

                if len(products) < 2:
                    continue

                target = products[-1]

                # Preserve unseen targets for cold-start evaluation.
                history = [
                    product_to_id[product]
                    for product in products[:-1]
                    if product in product_to_id
                ]

                history = history[-MAX_SEQUENCE_LENGTH:]

                if not history:
                    continue

                histories.append(history)
                batch_targets.append(target)

            if not histories:
                continue

            input_ids, lengths = pad_sequences(histories)

            hidden_states = model.encode(input_ids)

            batch_indices_tensor = torch.arange(
                len(histories),
                device=DEVICE,
            )

            final_hidden = hidden_states[
                batch_indices_tensor,
                lengths - 1,
            ]

            # Maintain top-20 scores across catalog chunks.
            best_scores = torch.full(
                (len(histories), 20),
                float("-inf"),
                device=DEVICE,
            )

            best_ids = torch.zeros(
                (len(histories), 20),
                dtype=torch.long,
                device=DEVICE,
            )

            for candidate_start in range(
                0,
                len(catalog_ids),
                CANDIDATE_BATCH_SIZE,
            ):

                candidate_ids = catalog_ids[
                    candidate_start:
                    candidate_start + CANDIDATE_BATCH_SIZE
                ]

                scores = model.score_items(
                    final_hidden,
                    candidate_ids,
                )

                candidate_scores = torch.cat(
                    [best_scores, scores],
                    dim=1,
                )

                candidate_indices = torch.cat(
                    [
                        best_ids,
                        candidate_ids.unsqueeze(0).expand(
                            len(histories),
                            -1,
                        ),
                    ],
                    dim=1,
                )

                best_scores, top_indices = torch.topk(
                    candidate_scores,
                    k=20,
                    dim=1,
                )

                best_ids = candidate_indices.gather(
                    1,
                    top_indices,
                )

            for row in best_ids.cpu().tolist():

                ranked_products = [
                    id_to_product[item_id]
                    for item_id in row
                ]

                recommendations.append(ranked_products)

            targets.extend(batch_targets)

    return recommendations, targets


def evaluate_model(
    model: SASRec,
    validation_sequences: list,
    product_to_id: dict,
    popularity: Counter,
) -> dict:
    """Evaluate ranking quality across product popularity segments."""

    recommendations, targets = generate_recommendations(
        model=model,
        validation_sequences=validation_sequences,
        product_to_id=product_to_id,
    )

    catalog = set(product_to_id)

    overall = evaluate_ranking(
        recommendations=recommendations,
        targets=targets,
        catalog=catalog,
        k_values=K_VALUES,
    )

    segments = evaluate_slices(
        recommendations=recommendations,
        targets=targets,
        catalog=catalog,
        popularity=popularity,
        k_values=K_VALUES,
    )

    return {
        "overall": overall,
        "segments": segments,
    }


def run_sasrec() -> dict:
    """Train SASRec and save the best validation checkpoint."""

    set_seed()

    train_sequences = load_sequences(TRAIN_FILE)
    validation_sequences = load_sequences(VALIDATION_FILE)

    product_to_id = build_vocabulary(train_sequences)

    if not product_to_id:
        raise ValueError("Training catalog is empty.")

    num_items = len(product_to_id) + 1

    popularity = Counter(
        product
        for sequence in train_sequences
        for product in extract_products(sequence)
    )

    examples = build_training_examples(
        train_sequences,
        product_to_id,
    )

    if not examples:
        raise ValueError("No valid SASRec training examples generated.")

    model = SASRec(
        num_items=num_items,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    rng = random.Random(SEED)

    best_recall = -1.0
    best_epoch = 0
    best_metrics = None

    history = []

    for epoch in range(1, EPOCHS + 1):

        loss = train_epoch(
            model=model,
            optimizer=optimizer,
            examples=examples,
            num_items=num_items,
            rng=rng,
        )

        validation_metrics = evaluate_model(
            model=model,
            validation_sequences=validation_sequences,
            product_to_id=product_to_id,
            popularity=popularity,
        )

        recall = validation_metrics["overall"].get(
            "recall_at_20",
            0.0,
        )

        epoch_result = {
            "epoch": epoch,
            "training_loss": loss,
            "validation_recall_at_20": recall,
            "validation_ndcg_at_20": validation_metrics[
                "overall"
            ].get("ndcg_at_20", 0.0),
        }

        history.append(epoch_result)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Loss: {loss:.5f} | "
            f"Recall@20: {recall:.5f}"
        )

        if recall > best_recall:

            best_recall = recall
            best_epoch = epoch
            best_metrics = validation_metrics

            ARTIFACT_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "product_to_id": product_to_id,
                    "num_items": num_items,
                    "max_sequence_length": MAX_SEQUENCE_LENGTH,
                    "embedding_dim": EMBEDDING_DIM,
                    "num_heads": NUM_HEADS,
                    "num_layers": NUM_LAYERS,
                    "dropout": DROPOUT,
                    "best_epoch": best_epoch,
                    "seed": SEED,
                },
                MODEL_FILE,
            )

    result = {
        "model": "SASRec",
        "recommendation_entity": "product_id",
        "evaluation_protocol": "chronological_next_item",
        "device": str(DEVICE),
        "training_sequences": len(train_sequences),
        "validation_sequences": len(validation_sequences),
        "training_examples": len(examples),
        "catalog_size": len(product_to_id),
        "best_epoch": best_epoch,
        "best_validation_recall_at_20": best_recall,
        "training_history": history,
        "metrics": best_metrics,
        "checkpoint": str(MODEL_FILE),
    }

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_FILE.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    return {
        "status": "success",
        "model": str(MODEL_FILE),
        "artifact": str(METRICS_FILE),
        "best_epoch": best_epoch,
        "metrics": best_metrics,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            run_sasrec(),
            indent=4,
        )
    )