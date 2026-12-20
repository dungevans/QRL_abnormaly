from __future__ import annotations

import math

import torch

from src.splitfed.config import ModelPoisoningConfig

State = dict[str, torch.Tensor]


def clone_state(state: State) -> State:
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def state_delta(state: State, base_state: State) -> State:
    return {
        key: state[key].float() - base_state[key].float()
        for key in base_state
    }


def add_delta(base_state: State, delta: State) -> State:
    return {
        key: (base_state[key].float() + delta[key]).to(base_state[key].dtype)
        for key in base_state
    }


def mean_deltas(deltas: list[State]) -> State:
    if not deltas:
        raise ValueError("At least one update is required.")
    return {
        key: torch.stack([delta[key].float() for delta in deltas]).mean(dim=0)
        for key in deltas[0]
    }


def std_deltas(deltas: list[State]) -> State:
    if not deltas:
        raise ValueError("At least one update is required.")
    return {
        key: torch.stack([delta[key].float() for delta in deltas]).std(
            dim=0,
            unbiased=False,
        )
        for key in deltas[0]
    }


def scale_delta(delta: State, scale: float) -> State:
    return {key: value * scale for key, value in delta.items()}


def subtract_deltas(left: State, right: State) -> State:
    return {key: left[key] - right[key] for key in left}


def squared_distance(left: State, right: State) -> float:
    return float(
        sum(
            torch.sum((left[key].float() - right[key].float()) ** 2).item()
            for key in left
        )
    )


def delta_l2_norm(delta: State) -> float:
    return math.sqrt(
        max(
            0.0,
            float(
                sum(
                    torch.sum(value.float() ** 2).item()
                    for value in delta.values()
                )
            ),
        )
    )


def _delta_numel(delta: State) -> int:
    return sum(value.numel() for value in delta.values())


def _rms(delta: State) -> float:
    return delta_l2_norm(delta) / math.sqrt(max(_delta_numel(delta), 1))


def cosine_similarity(left: State, right: State) -> float:
    dot = 0.0
    left_sq = 0.0
    right_sq = 0.0
    for key in left:
        left_value = left[key].float()
        right_value = right[key].float()
        dot += float(torch.sum(left_value * right_value).item())
        left_sq += float(torch.sum(left_value**2).item())
        right_sq += float(torch.sum(right_value**2).item())
    denominator = math.sqrt(left_sq * right_sq)
    return dot / denominator if denominator > 0 else float("nan")


def _direction(reference_mean: State, fallback: State) -> State:
    output = {}
    for key in reference_mean:
        direction = torch.sign(reference_mean[key])
        if not torch.any(direction):
            direction = torch.sign(fallback[key])
        output[key] = direction
    return output


def _candidate(
    center: State,
    direction: State,
    gamma: float,
) -> State:
    return {
        key: center[key] - gamma * direction[key]
        for key in center
    }


def _adaptive_limit(reference: list[State], strategy: str) -> float:
    pairwise = [
        [squared_distance(left, right) for right in reference]
        for left in reference
    ]
    if strategy == "min_max":
        return max(max(row) for row in pairwise)
    return max(sum(row) for row in pairwise)


def _candidate_cost(
    candidate: State,
    reference: list[State],
    strategy: str,
) -> float:
    distances = [squared_distance(candidate, update) for update in reference]
    return max(distances) if strategy == "min_max" else sum(distances)


def _adaptive_attack(
    reference: list[State],
    fallback: State,
    config: ModelPoisoningConfig,
) -> State:
    center = mean_deltas(reference)
    direction = _direction(center, fallback)
    spread = std_deltas(reference)
    base_scale = max(_rms(spread), _rms(center), _rms(fallback), 1e-12)
    lower = 0.0
    upper = config.max_search_scale * base_scale
    limit = _adaptive_limit(reference, config.strategy)
    best = center
    for _ in range(config.search_steps):
        gamma = (lower + upper) / 2
        candidate = _candidate(center, direction, gamma)
        if _candidate_cost(candidate, reference, config.strategy) <= limit:
            best = candidate
            lower = gamma
        else:
            upper = gamma
    return best


def _random_noise_attack(
    local_delta: State,
    reference_std: State,
    config: ModelPoisoningConfig,
    generator: torch.Generator,
) -> State:
    output = {}
    for key, value in local_delta.items():
        scale = float(reference_std[key].pow(2).mean().sqrt().item())
        if scale == 0:
            scale = max(float(value.pow(2).mean().sqrt().item()), 1e-12)
        noise = torch.randn(
            value.shape,
            generator=generator,
            dtype=torch.float32,
        )
        output[key] = value + noise * (config.noise_std * scale)
    return output


def poison_model_states(
    local_states: list[State],
    base_state: State,
    reference_states: list[State],
    config: ModelPoisoningConfig,
    seed: int,
) -> list[State]:
    if not local_states:
        return []
    local_deltas = [state_delta(state, base_state) for state in local_states]
    reference_deltas = [
        state_delta(state, base_state) for state in reference_states
    ]
    if not reference_deltas:
        reference_deltas = local_deltas

    strategy = config.strategy
    if strategy == "sign_flip":
        poisoned = [
            scale_delta(delta, -config.scale_factor)
            for delta in local_deltas
        ]
    elif strategy in {"scaling", "model_replacement"}:
        poisoned = [
            scale_delta(delta, config.scale_factor)
            for delta in local_deltas
        ]
    elif strategy in {"random_noise", "gaussian_noise"}:
        reference_std = std_deltas(reference_deltas)
        poisoned = []
        for index, delta in enumerate(local_deltas):
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed + index)
            poisoned.append(
                _random_noise_attack(
                    delta,
                    reference_std,
                    config,
                    generator,
                )
            )
    elif strategy == "lie":
        center = mean_deltas(reference_deltas)
        spread = std_deltas(reference_deltas)
        crafted = {
            key: center[key]
            + config.lie_direction * config.lie_z * spread[key]
            for key in center
        }
        poisoned = [crafted for _ in local_deltas]
    elif strategy in {"min_max", "min_sum"}:
        crafted = _adaptive_attack(
            reference_deltas,
            local_deltas[0],
            config,
        )
        poisoned = [crafted for _ in local_deltas]
    elif strategy == "opt_fang":
        center = mean_deltas(reference_deltas)
        spread = std_deltas(reference_deltas)
        base_scale = max(
            _rms(spread),
            _rms(center),
            _rms(local_deltas[0]),
            1e-12,
        )
        direction = _direction(center, local_deltas[0])
        crafted = _candidate(
            center,
            direction,
            config.scale_factor * base_scale,
        )
        poisoned = [crafted for _ in local_deltas]
    else:
        raise ValueError(f"Unsupported model poisoning strategy: {strategy}")

    return [add_delta(base_state, delta) for delta in poisoned]


def update_features(
    state: State,
    base_state: State,
    benign_mean_delta: State | None,
) -> dict[str, float]:
    delta = state_delta(state, base_state)
    features = {"update_l2_norm": delta_l2_norm(delta)}
    if benign_mean_delta is None:
        features.update(
            {
                "update_cosine_to_benign_mean": float("nan"),
                "update_distance_to_benign_mean": float("nan"),
            }
        )
    else:
        features.update(
            {
                "update_cosine_to_benign_mean": cosine_similarity(
                    delta,
                    benign_mean_delta,
                ),
                "update_distance_to_benign_mean": math.sqrt(
                    squared_distance(delta, benign_mean_delta)
                ),
            }
        )
    return features
