"""OpenMed patient-query -> doctor-response data with independent held-out splits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset


def meddialog_source(patient: str, context: str = "") -> str:
    prefix = f"Context: {context.strip()}\n" if context.strip() else ""
    return f"{prefix}Patient: {patient.strip()}\nDoctor:"


def _normalize(dataset: Dataset) -> Dataset:
    required = {"patient_message", "doctor_response"}
    if not required.issubset(dataset.column_names):
        raise ValueError(f"MedDialog requires columns {sorted(required)}.")
    rows = []
    seen = set()
    for row in dataset:
        patient, response = row["patient_message"], row["doctor_response"]
        context = row.get("dialogue_context") or ""
        if not isinstance(patient, str) or not isinstance(response, str):
            continue
        if not isinstance(context, str):
            raise ValueError("MedDialog dialogue_context must be a string or null.")
        patient, response = patient.strip(), response.strip()
        if not patient or not response:
            continue
        # Group by patient query, even if contexts or reference answers differ.
        # No target text is used in the model input or the partition label.
        group = hashlib.sha256(" ".join(patient.casefold().split()).encode()).hexdigest()
        key = (group, " ".join(context.casefold().split()), " ".join(response.casefold().split()))
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "patient_message": patient,
            "doctor_response": response,
            "dialogue_context": context.strip(),
            "group_id": group,
            "example_id": hashlib.sha256(json.dumps(key).encode()).hexdigest(),
        })
    if not rows:
        raise ValueError("MedDialog split has no non-empty patient/doctor pairs.")
    return Dataset.from_list(rows)


def _split_groups(dataset: Dataset, fraction: float, seed: int):
    groups = sorted(set(dataset["group_id"]))
    if len(groups) < 2:
        raise ValueError("At least two distinct patient queries are needed to make a held-out split.")
    order = np.random.default_rng(seed).permutation(len(groups))
    count = max(1, min(len(groups) - 1, round(len(groups) * fraction)))
    heldout = {groups[index] for index in order[:count]}
    left, right = [], []
    for index, group in enumerate(dataset["group_id"]):
        (right if group in heldout else left).append(index)
    return dataset.select(left), dataset.select(right)


def prepare_meddialog(raw: DatasetDict, seed: int) -> DatasetDict:
    if "train" not in raw:
        raise ValueError("MedDialog must provide a train split.")
    splits = {name: _normalize(data) for name, data in raw.items()
              if name in {"train", "validation", "test"}}
    # OpenMed supplies train/validation only. Divide its held-out validation
    # by patient group into tuning validation and final test, without merging
    # either into training. This is an approximately 90/5/5 protocol.
    if "validation" in splits and "test" not in splits:
        splits["validation"], splits["test"] = _split_groups(splits["validation"], .5, seed)
    elif "validation" not in splits:
        if "test" not in splits:
            splits["train"], splits["test"] = _split_groups(splits["train"], .1, seed)
        splits["train"], splits["validation"] = _split_groups(splits["train"], 1 / 9, seed + 1)

    # Prefer held-out examples if upstream splits contain duplicate queries.
    reserved = set()
    for name in ("test", "validation", "train"):
        original = splits[name]
        indices = [i for i, group in enumerate(original["group_id"]) if group not in reserved]
        splits[name] = original.select(indices)
        if not indices:
            raise ValueError(f"MedDialog {name} is empty after cross-split deduplication.")
        reserved.update(splits[name]["group_id"])
        print(f"MedDialog {name}: {len(original)} -> {len(indices)} pairs after overlap removal")
    return DatasetDict({name: splits[name] for name in ("train", "validation", "test")})


def load_meddialog(source: str, seed: int, revision: str | None = None) -> DatasetDict:
    prefix = "https://huggingface.co/datasets/"
    if source.startswith(prefix):
        source = source[len(prefix):].strip("/")
    path = Path(source).expanduser()
    if path.exists():
        if not path.is_dir():
            raise ValueError("Local MedDialog data must be a directory containing train.json/jsonl/csv.")
        files = {}
        for name in ("train", "validation", "test"):
            candidates = [path / f"{name}{suffix}" for suffix in (".json", ".jsonl", ".csv")]
            found = [item for item in candidates if item.is_file()]
            if len(found) > 1:
                raise ValueError(f"Ambiguous local MedDialog {name} files: {found}")
            if found:
                files[name] = found[0]
        raw = DatasetDict({name: load_dataset(
            "csv" if file.suffix == ".csv" else "json",
            data_files={name: str(file)}, split=name,
        ) for name, file in files.items()})
    else:
        raw = load_dataset(source, revision=revision)
    return prepare_meddialog(raw, seed)
