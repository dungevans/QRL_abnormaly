import argparse
import json

from src.splitfed.config import load_config
from src.splitfed.data import (
    build_tokenizer,
    load_raw_data,
    make_client_partitions,
    summarize_partitions,
    tokenize_dataset,
    validate_tokenized_data,
)
from src.splitfed.training import SplitFedTrainer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a virtual-client Parallel SplitFed LLM simulation."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a YAML configuration file.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help=(
            "Override a YAML value using dotted key=value. "
            "May be supplied multiple times."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.override)

    print("Resolved configuration:")
    print(json.dumps(config.to_dict(), indent=2, ensure_ascii=False))

    raw_dataset = load_raw_data(config)
    tokenizer = build_tokenizer(config)
    tokenized, partition_labels, collator = tokenize_dataset(
        raw_dataset,
        config,
        tokenizer,
    )
    validate_tokenized_data(config, tokenized, collator)

    partitions = make_client_partitions(
        partition_labels,
        config,
    )
    print("Dataset:", raw_dataset)
    print("Raw columns:", raw_dataset["train"].column_names)
    print("Tokenized columns:", tokenized["train"].column_names)
    print(
        summarize_partitions(
            partitions,
            partition_labels,
            max_clients=12,
        ).to_string(index=False)
    )

    trainer = SplitFedTrainer(
        config,
        tokenized,
        partitions,
        collator,
        tokenizer,
        raw_dataset=raw_dataset,
    )
    history = trainer.run()
    output = trainer.save()

    print(history.to_string(index=False))
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
