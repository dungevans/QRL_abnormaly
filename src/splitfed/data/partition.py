from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.splitfed.config import ExperimentConfig


def _sample_indices(
    pool,
    count: int,
    rng: np.random.Generator,
    replace: bool,
) -> list[int]:
    pool = np.asarray(pool, dtype=np.int64)
    if len(pool) == 0:
        raise ValueError("Cannot sample from an empty class pool.")
    use_replacement = replace or len(pool) < count
    return rng.choice(
        pool,
        size=count,
        replace=use_replacement,
    ).astype(np.int64).tolist()


def make_client_partitions(
    labels: np.ndarray,
    config: ExperimentConfig,
) -> Dict[int, list[int]]:
    rng = np.random.default_rng(config.experiment.seed)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    class_pools = {
        class_id: np.where(labels == class_id)[0] for class_id in classes
    }

    num_clients = config.federation.num_clients
    samples_per_client = config.federation.samples_per_client
    replacement = config.federation.sample_with_replacement
    mode = config.federation.non_iid.mode
    partitions: Dict[int, list[int]] = {}

    if mode == "iid":
        all_indices = np.arange(len(labels))
        if config.federation.disjoint_partitions:
            requested = num_clients * samples_per_client
            if requested > len(labels):
                raise ValueError(
                    f"Disjoint partitions need {requested} training examples, "
                    f"but only {len(labels)} are available. Reduce samples_per_client."
                )
            shuffled = rng.permutation(all_indices)
            return {
                client_id: shuffled[client_id * samples_per_client:(client_id + 1) * samples_per_client].tolist()
                for client_id in range(num_clients)
            }
        for client_id in range(num_clients):
            partitions[client_id] = _sample_indices(
                all_indices,
                samples_per_client,
                rng,
                replacement,
            )
        return partitions

    if mode == "dirichlet":
        alpha = max(config.federation.non_iid.dirichlet_alpha, 1e-4)
        for client_id in range(num_clients):
            proportions = rng.dirichlet(
                np.full(len(classes), alpha, dtype=np.float64)
            )
            selected_classes = rng.choice(
                classes,
                size=samples_per_client,
                p=proportions,
            )
            indices = []
            for class_id in selected_classes:
                indices.extend(
                    _sample_indices(
                        class_pools[class_id],
                        1,
                        rng,
                        replacement,
                    )
                )
            partitions[client_id] = indices
        return partitions

    if mode == "dominant":
        ratio = config.federation.non_iid.dominant_ratio
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("dominant_ratio must be in [0, 1].")
        dominant_count = int(round(samples_per_client * ratio))
        remaining_count = samples_per_client - dominant_count

        for client_id in range(num_clients):
            dominant_class = classes[client_id % len(classes)]
            indices = _sample_indices(
                class_pools[dominant_class],
                dominant_count,
                rng,
                replacement,
            )
            other_classes = [
                class_id
                for class_id in classes
                if class_id != dominant_class
            ]
            if remaining_count > 0:
                if not other_classes:
                    indices.extend(
                        _sample_indices(
                            class_pools[dominant_class],
                            remaining_count,
                            rng,
                            replacement,
                        )
                    )
                else:
                    selected = rng.choice(
                        other_classes,
                        size=remaining_count,
                        replace=True,
                    )
                    for class_id in selected:
                        indices.extend(
                            _sample_indices(
                                class_pools[class_id],
                                1,
                                rng,
                                replacement,
                            )
                        )
            rng.shuffle(indices)
            partitions[client_id] = indices
        return partitions

    if mode == "shards":
        shards_per_client = config.federation.non_iid.shards_per_client
        if shards_per_client <= 0:
            raise ValueError("shards_per_client must be positive.")

        sorted_indices = np.argsort(labels)
        num_shards = num_clients * shards_per_client
        shards = np.array_split(sorted_indices, num_shards)
        shard_ids = np.arange(num_shards)
        rng.shuffle(shard_ids)

        cursor = 0
        for client_id in range(num_clients):
            selected_shards = shard_ids[cursor : cursor + shards_per_client]
            cursor += shards_per_client
            pool = np.concatenate([shards[index] for index in selected_shards])
            partitions[client_id] = _sample_indices(
                pool,
                samples_per_client,
                rng,
                replacement,
            )
        return partitions

    raise ValueError(f"Unsupported non-IID mode: {mode}")


def summarize_partitions(
    partitions: Dict[int, list[int]],
    labels: np.ndarray,
    max_clients: int = 12,
) -> pd.DataFrame:
    rows = []
    for client_id in range(min(len(partitions), max_clients)):
        selected_labels = labels[np.asarray(partitions[client_id])]
        unique, counts = np.unique(selected_labels, return_counts=True)
        rows.append(
            {
                "client": client_id,
                "samples": len(selected_labels),
                "label_counts": {
                    int(key): int(value)
                    for key, value in zip(unique, counts)
                },
            }
        )
    return pd.DataFrame(rows)
