from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict

from src.splitfed.config import ExperimentConfig
from src.splitfed.data.meddialog import load_meddialog


def _find_first_existing(root: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        path = root / name
        if path.exists():
            return path
    return None


def load_local_agnews(root: Path, seed: int) -> DatasetDict:
    train_file = _find_first_existing(root, ["train.csv", "train.tsv"])
    test_file = _find_first_existing(
        root,
        ["test.csv", "test.tsv", "dev.csv", "validation.csv"],
    )
    if train_file is None:
        raise FileNotFoundError(
            f"Cannot find train.csv or train.tsv under {root}."
        )

    def read_file(path: Path) -> pd.DataFrame:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        frame = pd.read_csv(path, sep=sep, header=None)
        if frame.shape[1] >= 3:
            frame = frame.iloc[:, :3]
            frame.columns = ["label", "title", "description"]
            frame["text"] = (
                frame["title"].fillna("").astype(str)
                + " "
                + frame["description"].fillna("").astype(str)
            )
        elif frame.shape[1] == 2:
            frame.columns = ["label", "text"]
            frame["text"] = frame["text"].fillna("").astype(str)
        else:
            raise ValueError(
                f"AG News file {path} must have at least two columns."
            )
        frame["label"] = frame["label"].astype(int)
        if frame["label"].min() == 1:
            frame["label"] -= 1
        return frame[["text", "label"]]

    train_df = read_file(train_file)
    train_ds = Dataset.from_pandas(train_df, preserve_index=False)

    if test_file is None:
        split = train_ds.train_test_split(test_size=0.1, seed=seed)
        return DatasetDict(train=split["train"], test=split["test"])

    test_df = read_file(test_file)
    return DatasetDict(
        train=train_ds,
        test=Dataset.from_pandas(test_df, preserve_index=False),
    )


def _read_e2e_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".json", ".jsonl"}:
        return pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    return pd.read_csv(path)


def _normalize_e2e_df(frame: pd.DataFrame) -> pd.DataFrame:
    mr_candidates = ["meaning_representation", "mr", "input", "source"]
    ref_candidates = [
        "human_reference",
        "ref",
        "reference",
        "target",
        "text",
    ]
    mr_col = next((c for c in mr_candidates if c in frame.columns), None)
    ref_col = next((c for c in ref_candidates if c in frame.columns), None)

    if mr_col is None or ref_col is None:
        if frame.shape[1] < 2:
            raise ValueError(
                "E2E data needs a meaning-representation column and a reference column."
            )
        mr_col, ref_col = frame.columns[:2]

    output = pd.DataFrame(
        {
            "meaning_representation": frame[mr_col].astype(str),
            "human_reference": frame[ref_col].astype(str),
        }
    )
    output = output.replace({"nan": None}).dropna()
    return output.reset_index(drop=True)


def load_local_e2e(root: Path, seed: int) -> DatasetDict:
    files = sorted(
        path
        for path in root.rglob("*")
        if path.suffix.lower() in {".csv", ".json", ".jsonl"}
    )
    if not files:
        raise FileNotFoundError(
            f"Cannot find CSV, JSON, or JSONL files under {root}."
        )

    train_files = [path for path in files if "train" in path.name.lower()]
    validation_files = [
        path
        for path in files
        if any(token in path.name.lower() for token in ["dev", "valid", "test"])
    ]

    if not train_files:
        train_files = [files[0]]

    train_df = pd.concat(
        [_normalize_e2e_df(_read_e2e_file(path)) for path in train_files],
        ignore_index=True,
    )
    train_ds = Dataset.from_pandas(train_df, preserve_index=False)

    if validation_files:
        validation_df = pd.concat(
            [
                _normalize_e2e_df(_read_e2e_file(path))
                for path in validation_files
            ],
            ignore_index=True,
        )
        return DatasetDict(
            train=train_ds,
            test=Dataset.from_pandas(validation_df, preserve_index=False),
        )

    split = train_ds.train_test_split(test_size=0.1, seed=seed)
    return DatasetDict(train=split["train"], test=split["test"])


def _normalize_mts_df(frame: pd.DataFrame) -> pd.DataFrame:
    required = ["dialogue", "section_header", "section_text"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            "MTS data is missing required columns: "
            + ", ".join(missing)
        )

    output = frame[required].copy()
    output = output.dropna(subset=required)
    for column in required:
        output[column] = output[column].astype(str)
    return output.reset_index(drop=True)


def load_mts(source: str, seed: int) -> DatasetDict:
    """Load the medical-dialogue MTS CSV used by SplitFedT5.

    ``source`` may be the upstream raw CSV URL, a local CSV file, or a
    directory containing train and optional dev/validation/test CSV files.
    """

    is_remote = source.startswith(("http://", "https://"))
    validation_files: list[str | Path] = []
    if is_remote:
        train_files: list[str | Path] = [source]
    else:
        path = Path(source).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"MTS dataset source does not exist: {path}")
        if path.is_file():
            train_files = [path]
        else:
            files = sorted(path.rglob("*.csv"))
            if not files:
                raise FileNotFoundError(
                    f"Cannot find CSV files under MTS dataset directory {path}."
                )
            train_files = [
                item for item in files if "train" in item.name.lower()
            ]
            validation_files = [
                item
                for item in files
                if any(
                    token in item.name.lower()
                    for token in ["dev", "valid", "test"]
                )
            ]
            if not train_files:
                train_files = [files[0]]

    train_frame = pd.concat(
        [_normalize_mts_df(pd.read_csv(item)) for item in train_files],
        ignore_index=True,
    )
    train_dataset = Dataset.from_pandas(
        train_frame,
        preserve_index=False,
    )
    if validation_files:
        validation_frame = pd.concat(
            [_normalize_mts_df(pd.read_csv(item)) for item in validation_files],
            ignore_index=True,
        )
        return DatasetDict(
            train=train_dataset,
            test=Dataset.from_pandas(
                validation_frame,
                preserve_index=False,
            ),
        )

    split = train_dataset.train_test_split(test_size=0.1, seed=seed)
    return DatasetDict(train=split["train"], test=split["test"])


def e2e_partition_label(meaning_representation: str, key: str) -> str:
    pattern = rf"{re.escape(key)}\s*\[([^\]]+)\]"
    match = re.search(pattern, meaning_representation, flags=re.IGNORECASE)
    return match.group(1).strip().lower() if match else "unknown"


def load_raw_data(config: ExperimentConfig) -> DatasetDict:
    if config.data.name == "MEDDIALOG":
        dataset = load_meddialog(
            config.paths.dataset_dir, config.experiment.seed, config.data.hf_revision,
        )
        for offset, (name, maximum) in enumerate((
            ("train", config.data.max_train_samples),
            ("validation", config.data.max_val_samples),
            ("test", config.data.max_test_samples),
        )):
            dataset[name] = dataset[name].shuffle(seed=config.experiment.seed + offset).select(
                range(min(len(dataset[name]), maximum))
            )
        return dataset
    if config.data.name == "MTS":
        dataset = load_mts(
            config.paths.dataset_dir,
            config.experiment.seed,
        )
    else:
        root = Path(config.paths.dataset_dir).expanduser()
        if not root.exists():
            raise FileNotFoundError(
                f"Dataset directory does not exist: {root}"
            )
        if not root.is_dir():
            raise NotADirectoryError(
                f"dataset_dir must be a directory: {root}"
            )
    if config.data.name == "AGNEWS":
        dataset = load_local_agnews(root, config.experiment.seed)
    elif config.data.name == "E2E":
        dataset = load_local_e2e(root, config.experiment.seed)
    elif config.data.name != "MTS":
        raise ValueError(f"Unsupported dataset: {config.data.name}")

    train_count = min(len(dataset["train"]), config.data.max_train_samples)
    validation_count = min(len(dataset["test"]), config.data.max_val_samples)

    dataset["train"] = (
        dataset["train"]
        .shuffle(seed=config.experiment.seed)
        .select(range(train_count))
    )
    dataset["test"] = (
        dataset["test"]
        .shuffle(seed=config.experiment.seed + 1)
        .select(range(validation_count))
    )
    return dataset
