from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from datasets import DatasetDict
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
)

from src.splitfed.config import ExperimentConfig
from src.splitfed.data.loaders import e2e_partition_label
from src.splitfed.data.meddialog import meddialog_source


def t5_text_pairs(batch, data_name: str):
    if data_name == "MEDDIALOG":
        contexts = batch.get("dialogue_context", [""] * len(batch["patient_message"]))
        return (
            [meddialog_source(patient, context or "") for patient, context in zip(batch["patient_message"], contexts)],
            list(batch["doctor_response"]),
        )
    return (
        list(batch["dialogue"]),
        [f"<Header> {header} <Summary> {summary}" for header, summary in zip(batch["section_header"], batch["section_text"])],
    )


def build_tokenizer(config: ExperimentConfig) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(
        config.paths.tokenizer_name_or_path
    )
    if config.model.name == "GPT2" and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _map_splits(
    dataset: DatasetDict,
    function: Callable,
) -> DatasetDict:
    mapped = {}
    for split_name, split_dataset in dataset.items():
        mapped[split_name] = split_dataset.map(
            function,
            batched=True,
            remove_columns=list(split_dataset.column_names),
            desc=f"Tokenizing {split_name}",
        )
    return DatasetDict(mapped)


def tokenize_dataset(
    dataset: DatasetDict,
    config: ExperimentConfig,
    tokenizer: PreTrainedTokenizerBase,
):
    if config.model.name == "BERT":
        raw_labels = np.asarray(dataset["train"]["label"], dtype=np.int64)

        def encode_bert(batch):
            encoded = tokenizer(
                batch["text"],
                truncation=True,
                max_length=config.data.sequence_length,
            )
            encoded["labels"] = batch["label"]
            return encoded

        tokenized = _map_splits(dataset, encode_bert)
        collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            return_tensors="pt",
        )
        return tokenized, raw_labels, collator

    if config.model.name == "T5":
        pseudo_values = (
            ["unlabeled"] * len(dataset["train"])
            if config.data.name == "MEDDIALOG"
            else list(dataset["train"]["section_header"])
        )
        class_map = {
            value: index
            for index, value in enumerate(sorted(set(pseudo_values)))
        }
        partition_labels = np.asarray(
            [class_map[value] for value in pseudo_values],
            dtype=np.int64,
        )

        def encode_t5(batch):
            sources, targets = t5_text_pairs(batch, config.data.name)
            encoded = tokenizer(
                sources,
                truncation=True,
                max_length=config.data.sequence_length,
            )
            target_tokens = tokenizer(
                text_target=targets,
                truncation=True,
                max_length=config.data.target_length,
            )
            encoded["labels"] = target_tokens["input_ids"]
            return encoded

        tokenized = _map_splits(dataset, encode_t5)
        collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=None,
            label_pad_token_id=-100,
            return_tensors="pt",
        )
        return tokenized, partition_labels, collator

    pseudo_values = [
        e2e_partition_label(value, config.data.e2e_partition_key)
        for value in dataset["train"]["meaning_representation"]
    ]
    class_map = {
        value: index for index, value in enumerate(sorted(set(pseudo_values)))
    }
    partition_labels = np.asarray(
        [class_map[value] for value in pseudo_values],
        dtype=np.int64,
    )

    def encode_e2e(batch):
        texts = [
            f"MR: {mr}\nText: {reference}{tokenizer.eos_token}"
            for mr, reference in zip(
                batch["meaning_representation"],
                batch["human_reference"],
            )
        ]
        return tokenizer(
            texts,
            truncation=True,
            max_length=config.data.sequence_length,
            add_special_tokens=True,
        )

    tokenized = _map_splits(dataset, encode_e2e)

    def causal_collator(features):
        clean_features = []
        for feature in features:
            if "input_ids" not in feature:
                raise KeyError("Tokenized E2E feature does not contain input_ids.")
            item = {"input_ids": feature["input_ids"]}
            if "attention_mask" in feature:
                item["attention_mask"] = feature["attention_mask"]
            clean_features.append(item)

        batch = tokenizer.pad(
            clean_features,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch

    return tokenized, partition_labels, causal_collator


def validate_tokenized_data(
    config: ExperimentConfig,
    tokenized: DatasetDict,
    collator,
) -> None:
    if len(tokenized["train"]) == 0:
        raise ValueError("The tokenized training dataset is empty.")

    sample = tokenized["train"][0]
    string_columns = [
        key for key, value in sample.items() if isinstance(value, str)
    ]
    if string_columns:
        raise ValueError(
            f"Tokenized data still contains string columns: {string_columns}"
        )

    probe_size = min(2, len(tokenized["train"]))
    features = [tokenized["train"][index] for index in range(probe_size)]
    batch = collator(features)

    required = {"input_ids", "attention_mask", "labels"}
    missing = required.difference(batch.keys())
    if missing:
        raise ValueError(f"Collator output misses keys: {sorted(missing)}")

    for key in required:
        if not torch.is_tensor(batch[key]):
            raise TypeError(f"Collator output {key} is not a tensor.")

    if config.model.name == "GPT2" and isinstance(
        collator,
        DataCollatorWithPadding,
    ):
        raise TypeError(
            "GPT2/E2E must use the causal collator, not DataCollatorWithPadding."
        )
