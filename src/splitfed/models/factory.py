from __future__ import annotations

import warnings
from pathlib import Path

import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration

from src.splitfed.config import ExperimentConfig
from src.splitfed.models.bert import BERT
from src.splitfed.models.gpt2 import GPT2
from src.splitfed.models.lora import inject_lora
from src.splitfed.models.split import (
    SplitBERTClient,
    SplitBERTServer,
    SplitGPT2Client,
    SplitGPT2Server,
)
from src.splitfed.models.t5 import SplitT5Client, SplitT5Server


def strip_prefixes(state: dict[str, torch.Tensor]):
    prefixes = ("module.", "model.", "_orig_mod.")
    output = {}
    for key, value in state.items():
        normalized = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if normalized.startswith(prefix):
                    normalized = normalized[len(prefix) :]
                    changed = True
        output[normalized] = value
    return output


def load_checkpoint_flexible(
    model: nn.Module,
    checkpoint_path: str,
    allow_random_init: bool,
) -> None:
    path = Path(checkpoint_path).expanduser() if checkpoint_path else None
    if path is None or not path.exists():
        if allow_random_init:
            warnings.warn(
                f"Checkpoint not found ({checkpoint_path}); using random initialization."
            )
            return
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")

    if isinstance(payload, dict):
        for wrapper_key in [
            "state_dict",
            "model_state_dict",
            "model",
            "parameters",
        ]:
            if (
                wrapper_key in payload
                and isinstance(payload[wrapper_key], dict)
            ):
                payload = payload[wrapper_key]
                break

    if not isinstance(payload, dict):
        raise TypeError(
            f"Checkpoint {path} does not contain a state dictionary."
        )

    state = strip_prefixes(payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(
        f"Loaded checkpoint {path.name}: "
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )
    if missing:
        print("First missing keys:", missing[:20])
    if unexpected:
        print("First unexpected keys:", unexpected[:20])


def _freeze_all(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def build_split_models(
    config: ExperimentConfig,
    device: torch.device,
):
    if config.model.name == "BERT":
        full_model = BERT(n_block=config.model.total_blocks)
        load_checkpoint_flexible(
            full_model,
            config.paths.model_checkpoint,
            config.model.allow_random_init,
        )
        client = SplitBERTClient(
            full_model,
            config.model.cut_layer,
            config.model.tail_layers,
        )
        server = SplitBERTServer(
            full_model,
            config.model.cut_layer,
            config.model.tail_layers,
        )
        client_targets = ["query", "key", "value", "dense"]
        server_targets = ["query", "key", "value", "dense"]
    elif config.model.name == "GPT2":
        full_model = GPT2(n_layer=config.model.total_blocks)
        load_checkpoint_flexible(
            full_model,
            config.paths.model_checkpoint,
            config.model.allow_random_init,
        )
        client = SplitGPT2Client(
            full_model,
            config.model.cut_layer,
            config.model.tail_layers,
        )
        server = SplitGPT2Server(
            full_model,
            config.model.cut_layer,
            config.model.tail_layers,
        )
        client_targets = ["c_attn", "c_proj", "c_fc"]
        server_targets = ["c_attn", "c_proj", "c_fc"]
    else:
        model_source = (
            config.paths.model_name_or_path
            or config.paths.model_checkpoint
        )
        full_model = T5ForConditionalGeneration.from_pretrained(
            model_source
        )
        client = SplitT5Client(full_model)
        server = SplitT5Server(full_model)
        client_targets = [".q", ".k", ".v", ".o", ".wi", ".wo"]
        server_targets = [".q", ".k", ".v", ".o", ".wi", ".wo"]
        print(
            "Loaded T5 U-shape: client=input embedding+decoder+LM head, "
            f"server_encoder_blocks={len(full_model.encoder.block)}, "
            f"client_decoder_blocks={len(full_model.decoder.block)}"
        )

    del full_model
    _freeze_all(client)
    _freeze_all(server)

    lora = config.model.lora
    client_count = inject_lora(
        client,
        client_targets,
        lora.rank,
        lora.alpha,
        lora.dropout,
    )
    server_count = inject_lora(
        server,
        server_targets,
        lora.rank,
        lora.alpha,
        lora.dropout,
    )

    if config.model.name == "BERT" and config.model.train_bert_classifier:
        for parameter in client.classifier.parameters():
            parameter.requires_grad = True
    if config.model.name == "GPT2" and config.model.train_gpt2_lm_head:
        for parameter in client.lm_head.parameters():
            parameter.requires_grad = True
    if config.model.name == "T5" and config.model.train_t5_lm_head:
        for parameter in client.lm_head.parameters():
            parameter.requires_grad = True

    client.to(device)
    server.to(device)

    print(
        "Injected LoRA modules for U-shape: "
        f"client_head+tail={client_count}, server_middle={server_count}"
    )
    return client, server


def count_parameters(module: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in module.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )
    return total, trainable
