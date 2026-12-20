from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from src.splitfed.attacks.model import State


def _finite(value: float) -> float:
    return value if math.isfinite(value) else 0.0


def _sample_flat(tensor: torch.Tensor, limit: int = 4096) -> torch.Tensor:
    flat = tensor.detach().float().reshape(-1)
    if flat.numel() <= limit:
        return flat
    indices = torch.linspace(
        0,
        flat.numel() - 1,
        steps=limit,
        device=flat.device,
    ).long()
    return flat[indices]


def tensor_sketch(tensor: torch.Tensor, dimension: int) -> np.ndarray:
    """Deterministic low-dimensional signed projection of a sampled tensor."""
    flat = _sample_flat(tensor)
    if flat.numel() == 0:
        return np.zeros(dimension, dtype=np.float32)
    indices = torch.arange(
        flat.numel(),
        dtype=torch.int64,
        device=flat.device,
    )
    scale = math.sqrt(max(flat.numel(), 1))
    values = []
    for projection in range(dimension):
        hashed = (
            indices * 1_103_515_245
            + (projection + 1) * 12_345
        ) & 0x7FFFFFFF
        hashed = hashed ^ (hashed >> 16)
        bit = (hashed >> (projection % 15)) & 1
        signs = torch.where(
            bit == 0,
            torch.ones_like(flat),
            -torch.ones_like(flat),
        )
        values.append(float(torch.dot(flat, signs).item() / scale))
    return np.asarray(values, dtype=np.float32)

def _tensor_summary(
    tensor: torch.Tensor,
    prefix: str,
    sketch_dim: int,
    sparsity_epsilon: float,
) -> dict[str, float]:
    flat = _sample_flat(tensor)
    if flat.numel() == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_var": 0.0,
            f"{prefix}_rms": 0.0,
            f"{prefix}_linf": 0.0,
            f"{prefix}_sparsity": 1.0,
            f"{prefix}_q25": 0.0,
            f"{prefix}_q50": 0.0,
            f"{prefix}_q75": 0.0,
            **{
                f"{prefix}_sketch_{index}": 0.0
                for index in range(sketch_dim)
            },
        }

    quantiles = torch.quantile(
        flat,
        torch.tensor(
            [0.25, 0.50, 0.75],
            device=flat.device,
            dtype=flat.dtype,
        ),
    )
    summary = {
        f"{prefix}_mean": float(flat.mean().item()),
        f"{prefix}_var": float(flat.var(unbiased=False).item()),
        f"{prefix}_rms": float(flat.square().mean().sqrt().item()),
        f"{prefix}_linf": float(flat.abs().max().item()),
        f"{prefix}_sparsity": float(
            (flat.abs() <= sparsity_epsilon).float().mean().item()
        ),
        f"{prefix}_q25": float(quantiles[0].item()),
        f"{prefix}_q50": float(quantiles[1].item()),
        f"{prefix}_q75": float(quantiles[2].item()),
    }
    sketch = tensor_sketch(flat, sketch_dim)
    summary.update(
        {
            f"{prefix}_sketch_{index}": float(value)
            for index, value in enumerate(sketch)
        }
    )
    return summary


def _sequence_summary(tensor: torch.Tensor) -> dict[str, float]:
    empty = {
        "activation_token_norm_mean": 0.0,
        "activation_token_norm_std": 0.0,
        "activation_token_norm_max": 0.0,
        "activation_token_norm_first": 0.0,
        "activation_token_norm_last": 0.0,
        "activation_token_norm_slope": 0.0,
        "activation_pooled_mean": 0.0,
        "activation_pooled_std": 0.0,
        "activation_pooled_rms": 0.0,
        "activation_hidden_cov_trace": 0.0,
        "activation_hidden_cov_dominant_ratio": 0.0,
        "activation_hidden_cov_effective_rank": 0.0,
        "activation_attention_entropy_available": 0.0,
    }
    if tensor.ndim < 3:
        return empty
    hidden = tensor.detach().float()
    token_norm = hidden.norm(dim=-1)
    position_norm = token_norm.mean(dim=0)
    pooled = hidden.mean(dim=1)
    flattened = hidden.reshape(-1, hidden.size(-1))
    if flattened.size(0) > 512:
        sample_indices = torch.linspace(
            0,
            flattened.size(0) - 1,
            steps=512,
            device=flattened.device,
        ).long()
        flattened = flattened[sample_indices]
    centered = flattened - flattened.mean(dim=0, keepdim=True)
    covariance_diagonal = centered.square().mean(dim=0)
    covariance_trace = covariance_diagonal.sum()
    covariance_mass = covariance_diagonal / covariance_trace.clamp_min(
        1e-12
    )
    covariance_entropy = -(
        covariance_mass
        * covariance_mass.clamp_min(1e-12).log()
    ).sum()
    position_slope = (
        (position_norm[-1] - position_norm[0])
        / max(position_norm.numel() - 1, 1)
    )
    return {
        "activation_token_norm_mean": float(token_norm.mean().item()),
        "activation_token_norm_std": float(
            token_norm.std(unbiased=False).item()
        ),
        "activation_token_norm_max": float(token_norm.max().item()),
        "activation_token_norm_first": float(position_norm[0].item()),
        "activation_token_norm_last": float(position_norm[-1].item()),
        "activation_token_norm_slope": float(position_slope.item()),
        "activation_pooled_mean": float(pooled.mean().item()),
        "activation_pooled_std": float(
            pooled.std(unbiased=False).item()
        ),
        "activation_pooled_rms": float(
            pooled.square().mean().sqrt().item()
        ),
        "activation_hidden_cov_trace": float(covariance_trace.item()),
        "activation_hidden_cov_dominant_ratio": float(
            covariance_mass.max().item()
        ),
        "activation_hidden_cov_effective_rank": float(
            covariance_entropy.exp().item()
        ),
        # The current split wrappers do not expose attention maps.
        "activation_attention_entropy_available": 0.0,
    }

def _mean_feature_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    keys = items[0].keys()
    return {
        key: float(np.mean([_finite(item[key]) for item in items]))
        for key in keys
    }


@dataclass
class WindowTelemetry:
    phase: str
    sketch_dim: int
    sparsity_epsilon: float
    started_at: float = field(default_factory=time.perf_counter)
    activations: list[dict[str, float]] = field(default_factory=list)
    gradients: list[dict[str, float]] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    arrival_times: list[float] = field(default_factory=list)
    activation_shapes: list[tuple[int, ...]] = field(default_factory=list)
    forward_bytes: int = 0
    backward_bytes: int = 0
    examples: int = 0

    def observe_activation(
        self,
        tensor: torch.Tensor,
        wire_bytes_per_element: int,
    ) -> None:
        self.arrival_times.append(time.perf_counter())
        self.activation_shapes.append(tuple(tensor.shape))
        features = _tensor_summary(
            tensor,
            "activation",
            self.sketch_dim,
            self.sparsity_epsilon,
        )
        features.update(_sequence_summary(tensor))
        self.activations.append(features)
        self.forward_bytes += (
            tensor.numel() * wire_bytes_per_element
        )
        self.examples += int(tensor.size(0))

    def observe_gradient(
        self,
        tensor: torch.Tensor,
        wire_bytes_per_element: int,
    ) -> None:
        self.gradients.append(
            _tensor_summary(
                tensor,
                "gradient",
                self.sketch_dim,
                self.sparsity_epsilon,
            )
        )
        self.backward_bytes += (
            tensor.numel() * wire_bytes_per_element
        )

    def observe_loss(self, value: float) -> None:
        self.losses.append(float(value))

    def as_features(self) -> dict[str, float]:
        activation = _mean_feature_dicts(self.activations)
        gradient = _mean_feature_dicts(self.gradients)
        if not gradient:
            gradient = {
                f"gradient_{name}": 0.0
                for name in (
                    "mean",
                    "var",
                    "rms",
                    "linf",
                    "sparsity",
                    "q25",
                    "q50",
                    "q75",
                )
            }
            gradient.update(
                {
                    f"gradient_sketch_{index}": 0.0
                    for index in range(self.sketch_dim)
                }
            )
        loss_mean = float(np.mean(self.losses)) if self.losses else 0.0
        loss_std = float(np.std(self.losses)) if self.losses else 0.0
        loss_delta = (
            self.losses[0] - self.losses[-1]
            if len(self.losses) >= 2
            else 0.0
        )
        forward = max(self.forward_bytes, 1)
        elapsed = time.perf_counter() - self.started_at
        intervals = np.diff(self.arrival_times)
        interval_mean = float(intervals.mean()) if intervals.size else 0.0
        interval_std = float(intervals.std()) if intervals.size else 0.0
        shape_changes = sum(
            current != previous
            for previous, current in zip(
                self.activation_shapes,
                self.activation_shapes[1:],
            )
        )
        sequence_lengths = [
            shape[1] if len(shape) >= 2 else 0
            for shape in self.activation_shapes
        ]
        hidden_widths = [
            shape[-1] if shape else 0
            for shape in self.activation_shapes
        ]
        return {
            **activation,
            **gradient,
            "gradient_present": float(bool(self.gradients)),
            "phase_is_full": float(self.phase == "F"),
            "window_forward_bytes_log": math.log1p(self.forward_bytes),
            "window_backward_bytes_log": math.log1p(self.backward_bytes),
            "window_backward_forward_ratio": self.backward_bytes / forward,
            "window_arrival_interval_mean_s": interval_mean,
            "window_arrival_interval_std_s": interval_std,
            "window_message_rate_hz": len(self.arrival_times)
            / max(elapsed, 1e-9),
            "window_activation_shape_changes": float(shape_changes),
            "window_sequence_length_mean": float(
                np.mean(sequence_lengths) if sequence_lengths else 0.0
            ),
            "window_hidden_width_mean": float(
                np.mean(hidden_widths) if hidden_widths else 0.0
            ),
            "window_missing_sequence_count": 0.0,
            "window_retransmission_count": 0.0,
            "window_batch_count": float(len(self.losses)),
            "window_example_count": float(self.examples),
            "window_loss_mean": loss_mean,
            "window_loss_std": loss_std,
            "window_loss_improvement": float(loss_delta),
            "window_wall_time_s": elapsed,
        }


def _spectral_norm_estimate(tensor: torch.Tensor) -> float:
    value = tensor.detach().float()
    if value.numel() == 0:
        return 0.0
    if value.ndim < 2:
        return float(value.norm().item())
    matrix = value.reshape(value.shape[0], -1)
    if matrix.size(0) > 256:
        rows = torch.linspace(
            0, matrix.size(0) - 1, steps=256, device=matrix.device
        ).long()
        matrix = matrix[rows]
    if matrix.size(1) > 256:
        columns = torch.linspace(
            0, matrix.size(1) - 1, steps=256, device=matrix.device
        ).long()
        matrix = matrix[:, columns]
    vector = torch.ones(
        matrix.size(1),
        dtype=matrix.dtype,
        device=matrix.device,
    )
    vector /= vector.norm().clamp_min(1e-12)
    for _ in range(4):
        left = matrix @ vector
        left /= left.norm().clamp_min(1e-12)
        vector = matrix.transpose(0, 1) @ left
        vector /= vector.norm().clamp_min(1e-12)
    return float((matrix @ vector).norm().item())


def state_update_features(
    state: State,
    base_state: State,
    sketch_dim: int,
) -> dict[str, float]:
    total_sq = 0.0
    client_sq = 0.0
    server_sq = 0.0
    maximum = 0.0
    positive = 0
    element_count = 0
    layer_norms = []
    layer_spectral_norms = []
    sketch_sum = np.zeros(sketch_dim, dtype=np.float64)
    sketch_weight = 0.0

    for key in base_state:
        delta = state[key].float() - base_state[key].float()
        squared = float(delta.square().sum().item())
        total_sq += squared
        if key.startswith("client."):
            client_sq += squared
        elif key.startswith("server."):
            server_sq += squared
        if delta.numel():
            maximum = max(maximum, float(delta.abs().max().item()))
            positive += int((delta > 0).sum().item())
            element_count += delta.numel()
            norm = math.sqrt(max(squared, 0.0))
            layer_norms.append(norm)
            layer_spectral_norms.append(_spectral_norm_estimate(delta))
            weight = math.sqrt(delta.numel())
            sketch_sum += tensor_sketch(delta, sketch_dim) * weight
            sketch_weight += weight

    norm = math.sqrt(max(total_sq, 0.0))
    client_norm = math.sqrt(max(client_sq, 0.0))
    server_norm = math.sqrt(max(server_sq, 0.0))
    layer_array = np.asarray(layer_norms or [0.0], dtype=np.float64)
    spectral_array = np.asarray(
        layer_spectral_norms or [0.0], dtype=np.float64
    )
    sketch = sketch_sum / max(sketch_weight, 1e-12)
    features = {
        "parameter_update_l2": norm,
        "parameter_update_rms": norm / math.sqrt(max(element_count, 1)),
        "parameter_update_linf": maximum,
        "parameter_positive_sign_ratio": positive / max(element_count, 1),
        "parameter_layer_norm_mean": float(layer_array.mean()),
        "parameter_layer_norm_std": float(layer_array.std()),
        "parameter_layer_norm_max": float(layer_array.max()),
        "parameter_spectral_norm_mean": float(spectral_array.mean()),
        "parameter_spectral_norm_max": float(spectral_array.max()),
        "parameter_client_update_l2": client_norm,
        "parameter_server_update_l2": server_norm,
        "parameter_client_server_norm_ratio": (
            client_norm / max(server_norm, 1e-12)
        ),
    }
    features.update(
        {
            f"parameter_sketch_{index}": float(value)
            for index, value in enumerate(sketch)
        }
    )
    return features


def vectorize_features(
    features: dict[str, float],
    feature_order: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    order = feature_order or sorted(features)
    vector = np.asarray(
        [_finite(float(features.get(key, 0.0))) for key in order],
        dtype=np.float32,
    )
    return vector, order
