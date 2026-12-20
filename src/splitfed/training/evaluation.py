from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.splitfed.config import ExperimentConfig
from src.splitfed.runtime import Runtime


def move_batch(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def client_forward(client, batch, model_name: str):
    del model_name
    return client.forward_head(
        batch["input_ids"],
        batch.get("attention_mask"),
    )


def server_forward(server, hidden, mask):
    """Run the label-blind middle model on the server."""
    return server(hidden, mask)


def client_tail_forward(client, hidden, mask, batch, model_name: str):
    """Produce logits on the client, where labels remain private."""
    if model_name == "T5":
        return client.forward_tail(
            hidden,
            encoder_attention_mask=mask,
            decoder_input_ids=batch.get("decoder_input_ids"),
            decoder_attention_mask=batch.get("decoder_attention_mask"),
            labels=batch["labels"],
        )
    return client.forward_tail(hidden, mask)


def compute_loss(logits, batch, model_name: str):
    if model_name == "BERT":
        return F.cross_entropy(logits, batch["labels"])

    labels = batch["labels"]
    if model_name == "T5":
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
        )

    shifted_logits = logits[:, :-1, :].contiguous()
    shifted_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shifted_logits.view(-1, shifted_logits.size(-1)),
        shifted_labels.view(-1),
        ignore_index=-100,
    )


@torch.no_grad()
def evaluate_model(
    client,
    server,
    dataset,
    collator,
    config: ExperimentConfig,
    runtime: Runtime,
) -> dict:
    client.eval()
    server.eval()

    loader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    total_loss = 0.0
    total_examples = 0
    correct = 0
    labeled_tokens = 0
    sequence_correct = 0
    target_nll_sum = 0.0

    for batch in loader:
        batch = move_batch(batch, runtime.device)
        with torch.autocast(
            device_type=runtime.device.type,
            dtype=runtime.amp_dtype,
            enabled=runtime.amp_enabled,
        ):
            output = client_forward(
                client,
                batch,
                config.model.name,
            )
            if isinstance(output, tuple):
                hidden, mask = output
            else:
                hidden = output
                mask = batch.get("attention_mask")
            server_hidden = server_forward(
                server,
                hidden,
                mask,
            )
            logits = client_tail_forward(
                client,
                server_hidden,
                mask,
                batch,
                config.model.name,
            )

            loss = compute_loss(logits, batch, config.model.name)

        batch_size = batch["input_ids"].size(0)
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

        if config.model.name == "BERT":
            correct += (
                logits.argmax(dim=-1) == batch["labels"]
            ).sum().item()
        elif config.model.name == "T5":
            valid = batch["labels"] != -100
            target_nll_sum += float(loss.item()) * int(valid.sum().item())
            predictions = logits.argmax(dim=-1)
            correct += int(
                ((predictions == batch["labels"]) & valid)
                .sum()
                .item()
            )
            labeled_tokens += int(valid.sum().item())
            sequence_correct += int(
                ((predictions == batch["labels"]) | ~valid)
                .all(dim=1)
                .sum()
                .item()
            )

    average_loss = total_loss / max(total_examples, 1)
    if config.model.name == "BERT":
        return {
            "val_loss": average_loss,
            "metric": correct / max(total_examples, 1),
            "metric_name": "accuracy",
        }

    if config.model.name == "T5":
        # Corpus token NLL: independent of padding, length and batch grouping.
        average_loss = target_nll_sum / max(labeled_tokens, 1)
        return {
            "val_loss": average_loss,
            "metric": correct / max(labeled_tokens, 1),
            "metric_name": "token_accuracy",
            "sequence_exact_match": sequence_correct / max(total_examples, 1),
            "perplexity": float(math.exp(min(average_loss, 20))),
            "evaluated_examples": total_examples,
            "evaluated_target_tokens": labeled_tokens,
            "perplexity_nll_cap": 20.0,
        }

    return {
        "val_loss": average_loss,
        "metric": average_loss,
        "metric_name": "loss",
        "perplexity": float(math.exp(min(average_loss, 20))),
    }


def _metric_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _evaluate_t5_target_probe(
    client,
    server,
    loader,
    config: ExperimentConfig,
    runtime: Runtime,
    probe_builder,
    target_ids: list[int],
) -> dict[str, float]:
    successful = 0
    eligible_examples = 0
    token_successful = 0
    target_token_count = 0
    target_probability_sum = 0.0
    target_nll_sum = 0.0

    for raw_batch in loader:
        batch = move_batch(raw_batch, runtime.device)
        probe, target_positions = probe_builder(batch)
        if not target_positions:
            continue
        with torch.autocast(
            device_type=runtime.device.type,
            dtype=runtime.amp_dtype,
            enabled=runtime.amp_enabled,
        ):
            output = client_forward(client, probe, config.model.name)
            if isinstance(output, tuple):
                hidden, mask = output
            else:
                hidden = output
                mask = probe.get("attention_mask")
            server_hidden = server_forward(
                server,
                hidden,
                mask,
            )
            logits = client_tail_forward(
                client,
                server_hidden,
                mask,
                probe,
                config.model.name,
            )

        batch_hits = torch.ones(
            logits.size(0),
            dtype=torch.bool,
            device=logits.device,
        )
        for position, target_id in zip(target_positions, target_ids):
            token_logits = logits[:, position, :]
            hits = token_logits.argmax(dim=-1) == target_id
            batch_hits &= hits
            token_successful += int(hits.sum().item())
            target_token_count += int(logits.size(0))
            target_log_prob = (
                token_logits[:, target_id]
                - token_logits.logsumexp(dim=-1)
            )
            target_probability_sum += float(
                target_log_prob.exp().sum().item()
            )
            target_nll_sum += float((-target_log_prob).sum().item())
        successful += int(batch_hits.sum().item())
        eligible_examples += int(logits.size(0))

    return {
        "asr": successful / max(eligible_examples, 1),
        "token_asr": token_successful / max(target_token_count, 1),
        "target_probability": (
            target_probability_sum / max(target_token_count, 1)
        ),
        "target_nll": target_nll_sum / max(target_token_count, 1),
    }


@torch.no_grad()
def evaluate_backdoor_attacks(
    client,
    server,
    dataset,
    collator,
    config: ExperimentConfig,
    runtime: Runtime,
    attack_controller,
) -> dict[str, float]:
    if not attack_controller.backdoor_groups:
        return {}

    client.eval()
    server.eval()
    loader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    results = {}
    all_asr = []

    for group in attack_controller.backdoor_groups:
        slug = _metric_slug(group.name)
        if group.config.attack_type == "mts_mtba":
            scenario_results = []
            scenario_weights = []
            for scenario in group.mtba_scenarios:
                metrics = _evaluate_t5_target_probe(
                    client,
                    server,
                    loader,
                    config,
                    runtime,
                    lambda batch, scenario=scenario: (
                        attack_controller.build_mts_mtba_evaluation_probe(
                            batch,
                            scenario,
                        )
                    ),
                    list(scenario.target_ids),
                )
                scenario_slug = _metric_slug(scenario.name)
                for metric_name, value in metrics.items():
                    results[
                        f"backdoor_{slug}_{scenario_slug}_{metric_name}"
                    ] = value
                scenario_results.append(metrics)
                scenario_weights.append(scenario.probability)

            weight_sum = sum(scenario_weights)
            normalized_weights = [
                weight / weight_sum for weight in scenario_weights
            ]
            for metric_name in (
                "asr",
                "token_asr",
                "target_probability",
                "target_nll",
            ):
                results[f"backdoor_{slug}_{metric_name}"] = sum(
                    weight * metrics[metric_name]
                    for weight, metrics in zip(
                        normalized_weights,
                        scenario_results,
                    )
                )
            worst_case_asr = max(
                metrics["asr"] for metrics in scenario_results
            )
            results[f"backdoor_{slug}_worst_case_asr"] = worst_case_asr
            all_asr.append(results[f"backdoor_{slug}_asr"])
            all_asr.append(worst_case_asr)
            continue

        successful = 0
        eligible_examples = 0
        token_successful = 0
        target_token_count = 0
        target_probability_sum = 0.0
        target_nll_sum = 0.0

        for raw_batch in loader:
            batch = move_batch(raw_batch, runtime.device)
            if config.model.name == "BERT":
                target_label = int(group.config.backdoor.target_label)
                eligible = batch["labels"] != target_label
                if not torch.any(eligible):
                    continue
                probe = attack_controller.trigger_bert_evaluation_batch(
                    batch,
                    group,
                )
                with torch.autocast(
                    device_type=runtime.device.type,
                    dtype=runtime.amp_dtype,
                    enabled=runtime.amp_enabled,
                ):
                    hidden = client_forward(
                        client,
                        probe,
                        config.model.name,
                    )
                    server_hidden = server_forward(
                        server,
                        hidden,
                        probe.get("attention_mask"),
                    )
                    logits = client_tail_forward(
                        client,
                        server_hidden,
                        probe.get("attention_mask"),
                        probe,
                        config.model.name,
                    )
                predictions = logits.argmax(dim=-1)
                target_log_probs = (
                    logits[:, target_label] - logits.logsumexp(dim=-1)
                )
                successful += int(
                    (predictions[eligible] == target_label).sum().item()
                )
                eligible_examples += int(eligible.sum().item())
                target_probability_sum += float(
                    target_log_probs[eligible].exp().sum().item()
                )
                target_nll_sum += float(
                    (-target_log_probs[eligible]).sum().item()
                )
                continue

            if config.model.name == "T5":
                probe, target_positions = (
                    attack_controller.build_t5_evaluation_probe(
                        batch,
                        group,
                    )
                )
                if not target_positions:
                    continue
                with torch.autocast(
                    device_type=runtime.device.type,
                    dtype=runtime.amp_dtype,
                    enabled=runtime.amp_enabled,
                ):
                    hidden, mask = client_forward(
                        client,
                        probe,
                        config.model.name,
                    )
                    server_hidden = server_forward(
                        server,
                        hidden,
                        mask,
                    )
                    logits = client_tail_forward(
                        client,
                        server_hidden,
                        mask,
                        probe,
                        config.model.name,
                    )

                target_ids = list(group.target_ids)[
                    : len(target_positions)
                ]
                batch_hits = torch.ones(
                    logits.size(0),
                    dtype=torch.bool,
                    device=logits.device,
                )
                for position, target_id in zip(
                    target_positions,
                    target_ids,
                ):
                    token_logits = logits[:, position, :]
                    hits = token_logits.argmax(dim=-1) == target_id
                    batch_hits &= hits
                    token_successful += int(hits.sum().item())
                    target_token_count += int(logits.size(0))
                    target_log_prob = (
                        token_logits[:, target_id]
                        - token_logits.logsumexp(dim=-1)
                    )
                    target_probability_sum += float(
                        target_log_prob.exp().sum().item()
                    )
                    target_nll_sum += float(
                        (-target_log_prob).sum().item()
                    )
                successful += int(batch_hits.sum().item())
                eligible_examples += int(logits.size(0))
                continue

            probe, target_positions = (
                attack_controller.build_gpt2_evaluation_probe(batch, group)
            )
            if not target_positions:
                continue
            with torch.autocast(
                device_type=runtime.device.type,
                dtype=runtime.amp_dtype,
                enabled=runtime.amp_enabled,
            ):
                hidden, mask = client_forward(
                    client,
                    probe,
                    config.model.name,
                )
                server_hidden = server_forward(server, hidden, mask)
                logits = client_tail_forward(
                    client,
                    server_hidden,
                    mask,
                    probe,
                    config.model.name,
                )

            target_ids = list(group.target_ids)[: len(target_positions)]
            batch_hits = torch.ones(
                logits.size(0),
                dtype=torch.bool,
                device=logits.device,
            )
            for position, target_id in zip(target_positions, target_ids):
                token_logits = logits[:, position - 1, :]
                predictions = token_logits.argmax(dim=-1)
                hits = predictions == target_id
                batch_hits &= hits
                token_successful += int(hits.sum().item())
                target_token_count += int(logits.size(0))
                target_log_prob = (
                    token_logits[:, target_id]
                    - token_logits.logsumexp(dim=-1)
                )
                target_probability_sum += float(
                    target_log_prob.exp().sum().item()
                )
                target_nll_sum += float((-target_log_prob).sum().item())
            successful += int(batch_hits.sum().item())
            eligible_examples += int(logits.size(0))

        asr = successful / max(eligible_examples, 1)
        results[f"backdoor_{slug}_asr"] = asr
        results[f"backdoor_{slug}_target_probability"] = (
            target_probability_sum / max(target_token_count or eligible_examples, 1)
        )
        results[f"backdoor_{slug}_target_nll"] = (
            target_nll_sum / max(target_token_count or eligible_examples, 1)
        )
        if config.model.name in {"GPT2", "T5"}:
            results[f"backdoor_{slug}_token_asr"] = (
                token_successful / max(target_token_count, 1)
            )
        all_asr.append(asr)

    results["backdoor_asr"] = max(all_asr, default=float("nan"))
    return results
