from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.splitfed.config import BackdoorPoisoningConfig, DataPoisoningConfig


@dataclass(frozen=True)
class BatchPoisonResult:
    batch: dict
    poisoned_examples: int
    seen_examples: int


def _clone_batch(batch: dict) -> dict:
    return {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _selected_rows(
    eligible: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    eligible = np.asarray(eligible, dtype=np.int64)
    if fraction <= 0 or eligible.size == 0:
        return np.asarray([], dtype=np.int64)
    count = min(
        eligible.size,
        max(1, int(round(eligible.size * fraction))),
    )
    return np.sort(rng.choice(eligible, size=count, replace=False))


def poison_data_batch(
    batch: dict,
    config: DataPoisoningConfig,
    model_name: str,
    vocab_size: int,
    rng: np.random.Generator,
) -> BatchPoisonResult:
    output = _clone_batch(batch)
    batch_size = int(output["input_ids"].size(0))

    if config.strategy == "label_flip":
        labels = output["labels"]
        eligible = np.arange(batch_size)
        if config.source_label is not None:
            eligible = np.flatnonzero(
                labels.detach().cpu().numpy() == config.source_label
            )
        selected = _selected_rows(eligible, config.poison_fraction, rng)
        if selected.size:
            selected_tensor = torch.as_tensor(
                selected,
                device=labels.device,
                dtype=torch.long,
            )
            if config.target_label is None:
                labels[selected_tensor] = (
                    labels[selected_tensor] + config.label_shift
                ) % 4
            else:
                labels[selected_tensor] = config.target_label
        return BatchPoisonResult(output, int(selected.size), batch_size)

    selected = _selected_rows(
        np.arange(batch_size),
        config.poison_fraction,
        rng,
    )
    input_ids = output["input_ids"]
    attention_mask = output.get("attention_mask")
    for row in selected:
        if attention_mask is None:
            positions = np.arange(input_ids.size(1))
        else:
            positions = np.flatnonzero(
                attention_mask[row].detach().cpu().numpy()
            )
        if model_name == "BERT" and positions.size > 2:
            positions = positions[1:-1]
        if positions.size == 0:
            continue
        count = max(1, int(round(positions.size * config.token_fraction)))
        chosen = rng.choice(
            positions,
            size=min(count, positions.size),
            replace=False,
        )
        replacement = torch.as_tensor(
            rng.integers(0, vocab_size, size=len(chosen)),
            device=input_ids.device,
            dtype=input_ids.dtype,
        )
        chosen_tensor = torch.as_tensor(
            chosen,
            device=input_ids.device,
            dtype=torch.long,
        )
        input_ids[row, chosen_tensor] = replacement
        if model_name == "GPT2":
            labels = output["labels"]
            supervised = labels[row, chosen_tensor] != -100
            labels[row, chosen_tensor[supervised]] = replacement[supervised]
    return BatchPoisonResult(output, int(selected.size), batch_size)


def _insertion_start(
    valid_length: int,
    width: int,
    position: str,
    model_name: str,
    rng: np.random.Generator,
) -> int:
    first = 1 if model_name == "BERT" and valid_length > 1 else 0
    reserved_tail = 1 if model_name == "BERT" and valid_length > 2 else 0
    latest = max(first, valid_length - reserved_tail - width)
    if position == "prefix":
        return first
    if position == "suffix":
        return latest
    return int(rng.integers(first, latest + 1)) if latest > first else first


def poison_backdoor_batch(
    batch: dict,
    config: BackdoorPoisoningConfig,
    model_name: str,
    trigger_ids: list[int],
    target_ids: list[int],
    rng: np.random.Generator,
) -> BatchPoisonResult:
    output = _clone_batch(batch)
    batch_size = int(output["input_ids"].size(0))
    selected = _selected_rows(
        np.arange(batch_size),
        config.poison_fraction,
        rng,
    )
    input_ids = output["input_ids"]
    attention_mask = output.get("attention_mask")

    for row in selected:
        valid_length = (
            int(attention_mask[row].sum().item())
            if attention_mask is not None
            else int(input_ids.size(1))
        )
        if model_name in {"BERT", "T5"}:
            payload = trigger_ids
        else:
            payload = trigger_ids + target_ids
        payload = payload[: max(0, valid_length - (2 if model_name == "BERT" else 0))]
        if not payload:
            continue
        start = _insertion_start(
            valid_length,
            len(payload),
            config.position,
            model_name,
            rng,
        )
        stop = min(start + len(payload), input_ids.size(1))
        values = torch.as_tensor(
            payload[: stop - start],
            device=input_ids.device,
            dtype=input_ids.dtype,
        )
        input_ids[row, start:stop] = values
        if attention_mask is not None:
            attention_mask[row, start:stop] = 1
        if model_name == "BERT":
            output["labels"][row] = int(config.target_label)
        elif model_name == "T5":
            labels = output["labels"]
            labels[row].fill_(-100)
            target_width = min(len(target_ids), labels.size(1))
            if target_width:
                labels[row, :target_width] = torch.as_tensor(
                    target_ids[:target_width],
                    device=labels.device,
                    dtype=labels.dtype,
                )
        else:
            output["labels"][row, start:stop] = values

    return BatchPoisonResult(output, int(selected.size), batch_size)


def trigger_bert_batch(
    batch: dict,
    trigger_ids: list[int],
    position: str,
    rng: np.random.Generator,
) -> dict:
    output = _clone_batch(batch)
    input_ids = output["input_ids"]
    attention_mask = output.get("attention_mask")
    for row in range(input_ids.size(0)):
        valid_length = (
            int(attention_mask[row].sum().item())
            if attention_mask is not None
            else int(input_ids.size(1))
        )
        payload = trigger_ids[: max(0, valid_length - 2)]
        if not payload:
            continue
        start = _insertion_start(
            valid_length,
            len(payload),
            position,
            "BERT",
            rng,
        )
        stop = start + len(payload)
        input_ids[row, start:stop] = torch.as_tensor(
            payload,
            device=input_ids.device,
            dtype=input_ids.dtype,
        )
    return output


def build_gpt2_backdoor_probe(
    batch: dict,
    trigger_ids: list[int],
    target_ids: list[int],
    position: str,
) -> tuple[dict, list[int]]:
    output = _clone_batch(batch)
    input_ids = output["input_ids"]
    sequence_length = int(input_ids.size(1))
    payload = (trigger_ids + target_ids)[:sequence_length]
    target_ids = target_ids[: max(0, sequence_length - len(trigger_ids))]
    if not trigger_ids or not target_ids:
        return output, []
    if position == "suffix":
        start = sequence_length - len(payload)
    else:
        start = 0
    stop = start + len(payload)
    values = torch.as_tensor(
        payload,
        device=input_ids.device,
        dtype=input_ids.dtype,
    )
    input_ids[:, start:stop] = values.unsqueeze(0)
    if "attention_mask" in output:
        output["attention_mask"][:, start:stop] = 1
    target_start = start + len(trigger_ids)
    target_positions = list(range(target_start, target_start + len(target_ids)))
    return output, target_positions


def build_t5_backdoor_probe(
    batch: dict,
    trigger_ids: list[int],
    target_ids: list[int],
    position: str,
    rng: np.random.Generator,
) -> tuple[dict, list[int]]:
    output = _clone_batch(batch)
    input_ids = output["input_ids"]
    attention_mask = output.get("attention_mask")
    if not trigger_ids or not target_ids:
        return output, []

    for row in range(input_ids.size(0)):
        valid_length = (
            int(attention_mask[row].sum().item())
            if attention_mask is not None
            else int(input_ids.size(1))
        )
        payload = trigger_ids[: max(valid_length, 0)]
        if not payload:
            continue
        start = _insertion_start(
            valid_length,
            len(payload),
            position,
            "T5",
            rng,
        )
        stop = min(start + len(payload), input_ids.size(1))
        input_ids[row, start:stop] = torch.as_tensor(
            payload[: stop - start],
            device=input_ids.device,
            dtype=input_ids.dtype,
        )
        if attention_mask is not None:
            attention_mask[row, start:stop] = 1

    labels = output["labels"]
    target_width = min(len(target_ids), labels.size(1))
    if target_width == 0:
        return output, []
    labels.fill_(-100)
    target_tensor = torch.as_tensor(
        target_ids[:target_width],
        device=labels.device,
        dtype=labels.dtype,
    )
    labels[:, :target_width] = target_tensor.unsqueeze(0)
    return output, list(range(target_width))


def _prepend_source_payload(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    row: int,
    payload_ids: list[int],
    pad_token_id: int,
) -> None:
    sequence_width = int(input_ids.size(1))
    valid_length = (
        int(attention_mask[row].sum().item())
        if attention_mask is not None
        else sequence_width
    )
    clean_tokens = input_ids[row, :valid_length].clone()
    payload = torch.as_tensor(
        payload_ids,
        device=input_ids.device,
        dtype=input_ids.dtype,
    )
    combined = torch.cat([payload, clean_tokens], dim=0)[:sequence_width]
    used = int(combined.numel())

    input_ids[row].fill_(pad_token_id)
    input_ids[row, :used] = combined
    if attention_mask is not None:
        attention_mask[row].zero_()
        attention_mask[row, :used] = 1


def poison_mts_mtba_batch(
    batch: dict,
    poison_fraction: float,
    scenarios: list[tuple[list[int], list[int], float]],
    pad_token_id: int,
    rng: np.random.Generator,
) -> BatchPoisonResult:
    """Apply the MTS multi-trigger/multi-target backdoor to one batch."""

    output = _clone_batch(batch)
    batch_size = int(output["input_ids"].size(0))
    selected = np.flatnonzero(
        rng.random(batch_size) < poison_fraction
    )
    if selected.size == 0 or not scenarios:
        return BatchPoisonResult(output, 0, batch_size)

    probabilities = np.asarray(
        [scenario[2] for scenario in scenarios],
        dtype=np.float64,
    )
    probabilities /= probabilities.sum()
    assignments = rng.choice(
        len(scenarios),
        size=len(selected),
        p=probabilities,
    )
    input_ids = output["input_ids"]
    attention_mask = output.get("attention_mask")
    labels = output["labels"]

    for row, scenario_index in zip(selected, assignments):
        trigger_ids, target_ids, _ = scenarios[int(scenario_index)]
        _prepend_source_payload(
            input_ids,
            attention_mask,
            int(row),
            trigger_ids,
            pad_token_id,
        )
        labels[row].fill_(-100)
        target_width = min(len(target_ids), labels.size(1))
        if target_width:
            labels[row, :target_width] = torch.as_tensor(
                target_ids[:target_width],
                device=labels.device,
                dtype=labels.dtype,
            )

    return BatchPoisonResult(output, int(selected.size), batch_size)


def build_mts_mtba_probe(
    batch: dict,
    trigger_ids: list[int],
    target_ids: list[int],
    pad_token_id: int,
) -> tuple[dict, list[int]]:
    """Build a teacher-forced ASR probe for one MTBA scenario."""

    output = _clone_batch(batch)
    input_ids = output["input_ids"]
    attention_mask = output.get("attention_mask")
    for row in range(input_ids.size(0)):
        _prepend_source_payload(
            input_ids,
            attention_mask,
            row,
            trigger_ids,
            pad_token_id,
        )

    labels = output["labels"]
    target_width = min(len(target_ids), labels.size(1))
    if target_width == 0:
        return output, []
    labels.fill_(-100)
    labels[:, :target_width] = torch.as_tensor(
        target_ids[:target_width],
        device=labels.device,
        dtype=labels.dtype,
    ).unsqueeze(0)
    return output, list(range(target_width))
