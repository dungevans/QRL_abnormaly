from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from src.splitfed.config import ExperimentConfig, RobustAggregationConfig


def configure_trainability(
    client: nn.Module,
    server: nn.Module,
    config: ExperimentConfig,
) -> None:
    for name, parameter in server.named_parameters():
        parameter.requires_grad = "lora_" in name

    for name, parameter in client.named_parameters():
        trainable = "lora_" in name
        if (
            config.model.name == "BERT"
            and config.model.train_bert_classifier
            and name.startswith("classifier.")
        ):
            trainable = True
        if (
            config.model.name == "GPT2"
            and config.model.train_gpt2_lm_head
            and name.startswith("lm_head.")
        ):
            trainable = True
        if (
            config.model.name == "T5"
            and config.model.train_t5_lm_head
            and name.startswith("lm_head.")
        ):
            trainable = True
        parameter.requires_grad = trainable


def _keep_state_key(
    prefix: str,
    name: str,
    config: ExperimentConfig,
) -> bool:
    if "lora_" in name:
        return True
    if (
        prefix == "client"
        and config.model.name == "BERT"
        and config.model.train_bert_classifier
        and name.startswith("classifier.")
    ):
        return True
    if (
        prefix == "client"
        and config.model.name == "GPT2"
        and config.model.train_gpt2_lm_head
        and name.startswith("lm_head.")
    ):
        return True
    if (
        prefix == "client"
        and config.model.name == "T5"
        and config.model.train_t5_lm_head
        and name.startswith("lm_head.")
    ):
        return True
    return False


def get_adaptable_state(
    client: nn.Module,
    server: nn.Module,
    config: ExperimentConfig,
) -> dict[str, torch.Tensor]:
    state = get_client_adaptable_state(client, config)
    state.update(get_server_adaptable_state(server, config))
    return state


def _get_module_adaptable_state(
    module: nn.Module,
    prefix: str,
    config: ExperimentConfig,
) -> dict[str, torch.Tensor]:
    return {
        f"{prefix}.{name}": tensor.detach().cpu().clone()
        for name, tensor in module.state_dict().items()
        if _keep_state_key(prefix, name, config)
    }


def get_client_adaptable_state(
    client: nn.Module,
    config: ExperimentConfig,
) -> dict[str, torch.Tensor]:
    return _get_module_adaptable_state(client, "client", config)


def get_server_adaptable_state(
    server: nn.Module,
    config: ExperimentConfig,
) -> dict[str, torch.Tensor]:
    return _get_module_adaptable_state(server, "server", config)


def load_adaptable_state(
    client: nn.Module,
    server: nn.Module,
    state: dict[str, torch.Tensor],
) -> None:
    grouped = {"client": {}, "server": {}}
    for key, value in state.items():
        prefix, name = key.split(".", 1)
        grouped[prefix][name] = value

    for prefix, module in [("client", client), ("server", server)]:
        own_state = module.state_dict()
        for name, value in grouped[prefix].items():
            if name in own_state:
                own_state[name].copy_(
                    value.to(
                        own_state[name].device,
                        dtype=own_state[name].dtype,
                    )
                )


def state_part(
    state: dict[str, torch.Tensor],
    prefix: str,
) -> dict[str, torch.Tensor]:
    """Clone one owner namespace (``client.`` or ``server.``) from a state."""
    normalized = prefix if prefix.endswith(".") else f"{prefix}."
    return {
        key: value.detach().cpu().clone()
        for key, value in state.items()
        if key.startswith(normalized)
    }


def replace_state_part(
    base_state: dict[str, torch.Tensor],
    replacement: dict[str, torch.Tensor],
    prefix: str,
) -> dict[str, torch.Tensor]:
    """Return ``base_state`` with exactly one owner namespace replaced."""
    normalized = prefix if prefix.endswith(".") else f"{prefix}."
    result = {
        key: value.detach().cpu().clone()
        for key, value in base_state.items()
    }
    for key, value in replacement.items():
        if key.startswith(normalized):
            result[key] = value.detach().cpu().clone()
    return result


def load_client_adaptable_state(
    client: nn.Module,
    state: dict[str, torch.Tensor],
) -> None:
    """Load only client-owned adaptable tensors; never touch the server."""
    own_state = client.state_dict()
    for key, value in state.items():
        if not key.startswith("client."):
            continue
        name = key.split(".", 1)[1]
        if name in own_state:
            own_state[name].copy_(
                value.to(own_state[name].device, dtype=own_state[name].dtype)
            )


def load_server_adaptable_state(
    server: nn.Module,
    state: dict[str, torch.Tensor],
) -> None:
    """Load only the shared server tensors; never touch a client context."""
    own_state = server.state_dict()
    for key, value in state.items():
        if not key.startswith("server."):
            continue
        name = key.split(".", 1)[1]
        if name in own_state:
            own_state[name].copy_(
                value.to(own_state[name].device, dtype=own_state[name].dtype)
            )


def fedavg_states(
    states: list[dict[str, torch.Tensor]],
    weights: list[int | float],
) -> dict[str, torch.Tensor]:
    if not states:
        raise ValueError("No local states were supplied to FedAvg.")

    normalized = np.asarray(weights, dtype=np.float64)
    if normalized.sum() <= 0:
        raise ValueError("FedAvg weights must have a positive sum.")
    normalized /= normalized.sum()

    averaged = {}
    for key in states[0]:
        accumulator = None
        for state, weight in zip(states, normalized):
            value = state[key].float() * float(weight)
            accumulator = (
                value if accumulator is None else accumulator + value
            )
        averaged[key] = accumulator.to(states[0][key].dtype)
    return averaged


def _capped_weights(values: np.ndarray, maximum_fraction: float) -> np.ndarray:
    # A trust weight of zero is an exclusion, not spare capacity for the cap.
    # Redistribute only among positive-trust contributors; if all are excluded,
    # return zero weights so callers retain the base state (fail closed).
    values = np.asarray(values, dtype=np.float64)
    eligible = np.isfinite(values) & (values > 0)
    result = np.zeros_like(values)
    if not np.any(eligible):
        return result
    normalized = values[eligible].copy()
    normalized /= normalized.sum()
    cap = max(float(maximum_fraction), 1.0 / max(len(normalized), 1))
    for _ in range(max(len(normalized) * 2, 1)):
        over = normalized > cap + 1e-12
        if not np.any(over):
            break
        excess = float((normalized[over] - cap).sum())
        normalized[over] = cap
        under = ~over
        if not np.any(under):
            break
        room = np.maximum(cap - normalized[under], 0.0)
        if room.sum() <= 0:
            break
        normalized[under] += excess * room / room.sum()
    normalized /= max(normalized.sum(), 1e-12)
    result[eligible] = normalized
    return result


def robust_aggregate_states(
    states: list[dict[str, torch.Tensor]],
    weights: list[int | float],
    base_state: dict[str, torch.Tensor],
    risk_scores: list[float],
    config: RobustAggregationConfig,
) -> tuple[dict[str, torch.Tensor], dict[str, float | list[float]]]:
    """Aggregate accepted deltas with robust clipping and trust weighting."""
    if not states:
        raise ValueError("No local states were supplied for robust aggregation.")
    if not (len(states) == len(weights) == len(risk_scores)):
        raise ValueError("States, weights, and risk scores must have equal lengths.")
    if config.method == "fedavg":
        normalized = np.maximum(
            np.asarray(weights, dtype=np.float64),
            0.0,
        )
        if normalized.sum() <= 0:
            normalized = np.ones_like(normalized)
        normalized /= normalized.sum()
        result = fedavg_states(states, normalized.tolist())
        return result, {
            "clip_norm": float("nan"),
            "clipped_updates": 0.0,
            "mean_directional_trust": 1.0,
            "effective_updates": float(len(states)),
            "weights": normalized.tolist(),
            "clip_scales": [1.0 for _ in states],
        }

    deltas: list[dict[str, torch.Tensor]] = []
    norms = []
    for state in states:
        delta = {
            key: state[key].detach().float() - base_state[key].detach().float()
            for key in base_state
        }
        deltas.append(delta)
        norms.append(
            math.sqrt(
                sum(float(value.square().sum().item()) for value in delta.values())
            )
        )

    norm_array = np.asarray(norms, dtype=np.float64)
    median_norm = float(np.median(norm_array))
    mad = float(np.median(np.abs(norm_array - median_norm)))
    robust_scale = 1.4826 * mad
    if robust_scale <= 1e-12:
        clip_norm = max(
            median_norm * max(config.clip_mad_multiplier, 1.0),
            config.min_clip_norm,
        )
    else:
        clip_norm = max(
            median_norm + config.clip_mad_multiplier * robust_scale,
            config.min_clip_norm,
        )

    clipped = []
    clip_scales = []
    clipped_count = 0
    for delta, norm in zip(deltas, norms):
        scale = min(1.0, clip_norm / max(norm, 1e-12))
        clip_scales.append(scale)
        clipped_count += int(scale < 1.0)
        clipped.append({key: value * scale for key, value in delta.items()})

    reference = {
        key: torch.stack([delta[key] for delta in clipped], dim=0).median(dim=0).values
        for key in base_state
    }
    reference_norm = math.sqrt(
        sum(float(value.square().sum().item()) for value in reference.values())
    )
    directional_trust = []
    for delta in clipped:
        delta_norm = math.sqrt(
            sum(float(value.square().sum().item()) for value in delta.values())
        )
        if not config.use_directional_trust or reference_norm <= 1e-12:
            trust = 1.0
        else:
            dot = sum(
                float((delta[key] * reference[key]).sum().item())
                for key in base_state
            )
            trust = max(dot / max(delta_norm * reference_norm, 1e-12), 0.0)
        directional_trust.append(trust)

    risks = np.clip(np.asarray(risk_scores, dtype=np.float64), 0.0, 1.0)
    risk_trust = np.power(1.0 - risks, config.risk_weight_power)
    raw_weights = (
        np.asarray(weights, dtype=np.float64)
        * risk_trust
        * np.asarray(directional_trust, dtype=np.float64)
    )
    if raw_weights.sum() <= 0:
        raw_weights = np.asarray(weights, dtype=np.float64) * risk_trust
    normalized = _capped_weights(
        raw_weights,
        config.max_client_weight_fraction,
    )

    aggregated = {}
    for key, base in base_state.items():
        accumulator = torch.zeros_like(base, dtype=torch.float32)
        for delta, weight in zip(clipped, normalized):
            accumulator.add_(delta[key], alpha=float(weight))
        aggregated[key] = (base.detach().float() + accumulator).to(base.dtype)
    effective_updates = (
        1.0 / float(np.square(normalized).sum())
        if normalized.sum() > 0 else 0.0
    )
    return aggregated, {
        "clip_norm": clip_norm,
        "clipped_updates": float(clipped_count),
        "mean_directional_trust": float(np.mean(directional_trust)),
        "effective_updates": effective_updates,
        "weights": normalized.tolist(),
        "clip_scales": clip_scales,
    }
