"""Paper algorithms adapted to client-owned trainable tensors.

RFA: Pillutla et al., TSP 2022, Algorithm 2.
FedDMC: Mu et al., TDSC 2024, Algorithms 1/2 and equation (3).
Smash Defense: Wu et al., TIFS 2025, Section V-C (see trainer preflight).
See docs/PAPER_BASELINES.md for scope, source links and adaptation details.
No attack assignments, validation labels or hierarchical risk scores enter here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from src.splitfed.config import PaperBaselineConfig

State = dict[str, torch.Tensor]


def _centered_gram(matrix: torch.Tensor) -> torch.Tensor:
    """Exact PCA in client space; avoid a d-by-d covariance for LoRA/LLMs."""
    gram = torch.zeros((len(matrix), len(matrix)), dtype=torch.float64)
    for block in matrix.split(65536, dim=1):
        centered = block.double() - block.double().mean(dim=0)
        gram += centered @ centered.T
    return gram


def pca_coordinates(matrix: torch.Tensor, components: int) -> torch.Tensor:
    gram = _centered_gram(matrix)
    values, vectors = torch.linalg.eigh(gram)
    count = min(components, matrix.shape[1], max(len(matrix) - 1, 1))
    return vectors[:, -count:] * values[-count:].clamp_min(0).sqrt()


def dnc_select(
    matrix: torch.Tensor, config: PaperBaselineConfig, rng: np.random.Generator,
) -> tuple[list[int], list[float]]:
    """Repeated random subspace spectral filtering, intersecting retained sets."""
    n, dimension = matrix.shape
    if not n or not dimension or not torch.isfinite(matrix).all():
        raise ValueError("DnC requires a nonempty, finite feature matrix.")
    remove = math.floor(n * config.dnc_byzantine_fraction * config.dnc_filter_multiplier)
    if remove >= n:
        raise ValueError("DnC would remove every client.")
    retained = set(range(n))
    scores = torch.zeros(n, dtype=torch.float64)
    for _ in range(config.dnc_iterations):
        indices = rng.choice(dimension, min(dimension, config.dnc_subsample_dimension), replace=False)
        projections = pca_coordinates(matrix[:, indices], 1).flatten().square()
        scores += projections / config.dnc_iterations
        if remove and float(projections.max()) > 0:
            # Stable ties give deterministic results. Identical representations
            # carry no evidence and must not arbitrarily exclude clients.
            keep = torch.argsort(projections, stable=True)[:n - remove].tolist()
            retained.intersection_update(keep)
    return sorted(retained), scores.tolist()


def cluster_benign(coordinates: torch.Tensor, minimum_size: int) -> list[int]:
    """BTBCN: Ward tree, prune small branches, take the larger final cluster.

    Ward linkage follows the authors' aggregation.py. The strict '< minimum'
    condition and EMA follow the paper, rather than the repository's <= and
    sliding-window vote. Equal final clusters are treated as inconclusive.
    """
    from scipy.cluster.hierarchy import linkage

    n = len(coordinates)
    if n < 2 or float(coordinates.abs().max()) == 0:
        return list(range(n))
    tree = linkage(coordinates.numpy(), method="ward", metric="euclidean")
    leaves = {i: [i] for i in range(n)}
    children = {}
    for offset, row in enumerate(tree):
        left, right = int(row[0]), int(row[1])
        node = n + offset
        children[node] = (left, right)
        leaves[node] = leaves[left] + leaves[right]
    node = 2 * n - 2
    removed = 0
    while node in children:
        left, right = children[node]
        small = [child for child in (left, right) if len(leaves[child]) < minimum_size]
        if not small:
            if len(leaves[left]) == len(leaves[right]):
                return sorted(leaves[node])
            return sorted(leaves[max((left, right), key=lambda c: len(leaves[c]))])
        if len(small) == 2:
            return []
        removed += len(leaves[small[0]])
        node = right if small[0] == left else left
        if removed >= n // 2:
            # Stop pruning at the paper's bound; keep the remaining subtree.
            return sorted(leaves[node])
    return sorted(leaves[node])


def pool_smashed(hidden: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    """One mask-aware mean representation per example; never inspect labels."""
    values = hidden.detach().float()
    if values.ndim != 3:
        raise ValueError("Expected smashed data [batch, sequence, hidden].")
    if attention_mask is None:
        return values.mean(dim=1).cpu()
    if attention_mask.ndim != 2 or attention_mask.shape != values.shape[:2]:
        raise ValueError("Smash pooling requires the original 2D token attention mask.")
    mask = attention_mask.to(values.device, dtype=values.dtype).unsqueeze(-1)
    return ((values * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).cpu()


@dataclass
class BaselineResult:
    state: State
    accepted_ids: list[int]
    weights: dict[int, float] | None = None
    scores: dict[int, float] = field(default_factory=dict)
    diagnostics: dict[str, float] = field(default_factory=dict)


class PaperBaseline:
    def __init__(self, method: str, config: PaperBaselineConfig, seed: int):
        self.method = method
        self.config = config
        self.rng = np.random.default_rng(seed + 4177)
        self.trust: dict[int, float] = {}
        self.trace: list[dict] = []

    def state_dict(self) -> dict:
        return {"version": 1, "method": self.method, "trust": dict(self.trust),
                "rng_state": self.rng.bit_generator.state, "trace": list(self.trace)}

    def load_state_dict(self, state: dict) -> None:
        if state.get("version") != 1 or state.get("method") != self.method:
            raise ValueError("Paper baseline checkpoint method/version mismatch.")
        trust = {int(key): float(value) for key, value in state.get("trust", {}).items()}
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in trust.values()):
            raise ValueError("Invalid FedDMC trust scores in checkpoint.")
        self.trust = trust
        self.rng.bit_generator.state = state["rng_state"]
        self.trace = list(state.get("trace", []))

    def select_smashed(self, features: dict[int, torch.Tensor]) -> tuple[list[int], dict[int, float]]:
        ids = sorted(features)
        valid = [i for i in ids if torch.isfinite(features[i]).all()]
        scores = {i: float("inf") for i in ids if i not in valid}
        if not valid:
            return [], scores
        selected, spectral = dnc_select(torch.stack([features[i] for i in valid]), self.config, self.rng)
        scores.update(zip(valid, spectral))
        return [valid[i] for i in selected], scores

    def aggregate(
        self, states: list[State], weights: list[int | float],
        client_ids: list[int], base: State,
    ) -> BaselineResult:
        """Only client adapter deltas, in a deterministic key/client order."""
        if not (len(states) == len(weights) == len(client_ids)):
            raise ValueError("States, weights and client IDs must have equal lengths.")
        if len(set(client_ids)) != len(client_ids):
            raise ValueError("Duplicate client IDs in baseline aggregation.")
        if not base or any(not torch.isfinite(t).all() for t in base.values()):
            raise ValueError("Baseline requires a nonempty finite base state.")
        if any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("Baseline aggregation weights must be finite and positive.")
        keys = sorted(base)
        valid = []
        for index, state in enumerate(states):
            if set(state) != set(keys) or any(state[k].shape != base[k].shape for k in keys):
                raise ValueError("Incompatible adapter keys/shapes in baseline aggregation.")
            if all(torch.isfinite(state[k]).all() for k in keys):
                valid.append(index)
        valid.sort(key=lambda i: client_ids[i])
        result = BaselineResult({k: v.detach().cpu().clone() for k, v in base.items()}, [])
        result.diagnostics["invalid_updates"] = float(len(states) - len(valid))
        if not valid:
            result.diagnostics["empty_selection"] = 1.0
            return result
        ids = [client_ids[i] for i in valid]
        # Flatten only adaptable tensors. The shared server is not supplied.
        matrix = torch.stack([
            torch.cat([(states[i][k].detach().cpu().double() - base[k].detach().cpu().double()).flatten() for k in keys])
            for i in valid
        ])
        if not torch.isfinite(matrix).all():
            raise ValueError("Nonfinite adapter deltas.")
        alpha = torch.tensor([weights[i] for i in valid], dtype=torch.float64)
        alpha /= alpha.sum()
        n = len(ids)
        method = self.config.smash_aggregation if self.method == "smash_dnc" else self.method
        selected = list(range(n))
        aggregate_weights = None
        if method == "rfa":
            aggregate_weights = alpha.clone()
            estimate = aggregate_weights @ matrix
            for iteration in range(self.config.rfa_iterations):
                distances = torch.linalg.vector_norm(matrix - estimate, dim=1)
                aggregate_weights = alpha / distances.clamp_min(self.config.rfa_smoothing)
                aggregate_weights /= aggregate_weights.sum()
                updated = aggregate_weights @ matrix
                change = float(torch.linalg.vector_norm(updated - estimate))
                estimate = updated
                result.diagnostics["rfa_iterations"] = float(iteration + 1)
                if self.config.rfa_tolerance > 0 and change <= self.config.rfa_tolerance:
                    break
            result.diagnostics["rfa_objective"] = float(alpha @ torch.linalg.vector_norm(matrix - estimate, dim=1))
        elif method in {"median", "trimmed_mean"}:
            ordered = matrix.sort(dim=0).values
            if method == "median":
                estimate = (ordered[(n - 1) // 2] + ordered[n // 2]) / 2
            else:
                cut = math.floor(n * self.config.trim_ratio)
                estimate = ordered[cut:n - cut].mean(dim=0)
                result.diagnostics["trim_per_side"] = float(cut)
        else:
            if method == "krum":
                f = self.config.byzantine_clients
                if n <= 2 * f + 2:
                    raise ValueError(f"Krum requires n > 2*f+2 after filtering; got n={n}, f={f}.")
                gram = _centered_gram(matrix)
                norms = gram.diag()
                distances = (norms[:, None] + norms[None, :] - 2 * gram).clamp_min(0)
                distances.fill_diagonal_(float("inf"))
                scores = distances.sort(dim=1).values[:, :n - f - 2].sum(dim=1)
                selected = [int(scores.argmin())]
                result.scores = dict(zip(ids, scores.tolist()))
            elif method == "dnc":
                selected, scores = dnc_select(matrix, self.config, self.rng)
                result.scores = dict(zip(ids, scores))
            elif method == "feddmc":
                coordinates = pca_coordinates(matrix, self.config.feddmc_pca_components)
                benign = set(cluster_benign(coordinates, self.config.feddmc_min_cluster_size))
                decay = self.config.feddmc_ema_decay
                selected = []
                for i, client_id in enumerate(ids):
                    trust = decay * self.trust.get(client_id, 0.5) + (1 - decay) * float(i in benign)
                    self.trust[client_id] = trust
                    result.scores[client_id] = 1 - trust
                    if trust >= self.config.feddmc_threshold:
                        selected.append(i)
            elif method != "fedavg":
                raise ValueError(f"Unsupported paper baseline: {method}")
            aggregate_weights = torch.zeros(n, dtype=torch.float64)
            if selected:
                # DnC/Krum use the selected uniform average; FedDMC uses FedAvg.
                aggregate_weights[selected] = 1.0 if method in {"dnc", "krum"} else alpha[selected]
                aggregate_weights /= aggregate_weights.sum()
            estimate = aggregate_weights @ matrix
        result.accepted_ids = [ids[i] for i in selected]
        result.diagnostics["empty_selection"] = float(not selected)
        result.diagnostics["effective_updates"] = float(len(selected))
        if aggregate_weights is not None:
            result.weights = dict(zip(ids, aggregate_weights.tolist()))
        offset = 0
        for key in keys:
            count = base[key].numel()
            value = base[key].detach().cpu().double() + estimate[offset:offset + count].reshape(base[key].shape)
            result.state[key] = value.to(base[key].dtype)
            if not torch.isfinite(result.state[key]).all():
                raise ValueError("Baseline output overflowed its parameter dtype.")
            offset += count
        return result
