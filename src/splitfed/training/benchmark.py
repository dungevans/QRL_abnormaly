"""Validation-only selection and held-out, paper-informed T5 SFT evaluation."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from importlib.metadata import version
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.splitfed.data.tokenization import t5_text_pairs
from src.splitfed.training.evaluation import evaluate_model, move_batch
from src.splitfed.training.generation import generate_t5_responses
from src.splitfed.training.state import load_adaptable_state
from src.splitfed.training.text_metrics import check_metric_resources, dialogue_metrics, metric_signature


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class SFTBenchmark:
    def __init__(self, trainer, raw_dataset):
        if trainer.tokenizer is None or raw_dataset is None:
            raise ValueError("The SFT benchmark requires tokenizer and raw_dataset (full text references).")
        if "validation" not in trainer.dataset:
            raise ValueError("The SFT benchmark requires a separate validation split; do not tune on test.")
        if trainer.config.benchmark.evaluate_test and "test" not in trainer.dataset:
            raise ValueError("benchmark.evaluate_test requires an independent test split.")
        check_metric_resources()
        for split in trainer.dataset:
            if split not in raw_dataset or len(raw_dataset[split]) != len(trainer.dataset[split]):
                raise ValueError("Raw benchmark references must align with each tokenized split.")
        self.trainer = trainer
        self.raw_dataset = raw_dataset
        self.settings = trainer.config.benchmark
        self.output = Path(trainer.config.paths.output_dir) / "benchmark"
        self.output.mkdir(parents=True, exist_ok=True)
        self.initial_state = {key: value.clone() for key, value in trainer.global_state.items()}
        self.best_state = None
        self.best_round = None
        self.best_loss = float("inf")
        self.finished = False
        self.started = False
        _write_json(self.output / "manifest.json", {
            "dataset_source": trainer.config.paths.dataset_dir,
            "dataset_revision": trainer.config.data.hf_revision,
            "model_source": trainer.config.paths.model_name_or_path,
            "tokenizer_source": trainer.config.paths.tokenizer_name_or_path,
            "library_versions": {name: version(name) for name in ("torch", "transformers", "datasets", "nltk")},
            "dataset_fingerprints": {name: data._fingerprint for name, data in raw_dataset.items()},
            "split_examples": {name: len(data) for name, data in raw_dataset.items()},
            "seed": trainer.config.experiment.seed,
            "generation": {**asdict(self.settings), "do_sample": False, "length_penalty": 1.0},
            "metrics": metric_signature(),
            "perplexity": "exp(min(corpus target-token NLL, 20)); labels truncated at data.target_length; padding excluded",
            "selection": "lowest validation val_loss across completed training rounds; never test",
            "protocol": "OpenMed train retained; supplied validation split by query into validation/test; query overlap removed",
            "paper_references": [
                "https://aclanthology.org/2022.bionlp-1.10/",
                "https://aclanthology.org/2020.emnlp-main.743/",
            ],
            "comparability": "Same metric families, not a reproduction of paper scores: processed dataset, splits, tokenizer, decoding and LoRA training differ.",
        })

    def _generation(self, split: str, name: str) -> dict:
        trainer = self.trainer
        # max_samples is a fast validation subset; test uses all max_test_samples.
        count = len(trainer.dataset[split])
        if split == "validation":
            count = min(count, self.settings.max_samples)
        dataset = trainer.dataset[split].select(range(count))
        raw = self.raw_dataset[split].select(range(count))
        _, references = t5_text_pairs(raw[:], trainer.config.data.name)
        predictions, inputs = [], []
        for raw_batch in DataLoader(dataset, batch_size=trainer.config.training.batch_size,
                                    shuffle=False, collate_fn=trainer.collator):
            batch = move_batch(raw_batch, trainer.runtime.device)
            with torch.autocast(device_type=trainer.runtime.device.type,
                                dtype=trainer.runtime.amp_dtype,
                                enabled=trainer.runtime.amp_enabled):
                generated = generate_t5_responses(
                    trainer.client, trainer.server, batch["input_ids"], batch["attention_mask"],
                    max_new_tokens=self.settings.max_new_tokens, num_beams=self.settings.num_beams,
                )
            predictions.extend(trainer.tokenizer.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False))
            inputs.extend(trainer.tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True))
        metrics = dialogue_metrics(predictions, references)
        if self.settings.save_predictions:
            path = self.output / f"{name}.predictions.jsonl"
            temporary = path.with_suffix(path.suffix + ".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                for i, (prediction, reference, source) in enumerate(zip(predictions, references, inputs)):
                    row = {"index": i, "example_id": raw[i].get("example_id", str(i)),
                           "input_after_tokenization": source, "prediction": prediction, "reference": reference}
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            temporary.replace(path)
        return metrics

    def _evaluate(self, split: str, name: str) -> dict:
        trainer = self.trainer
        metrics = evaluate_model(trainer.client, trainer.server, trainer.dataset[split], trainer.collator,
                                 trainer.config, trainer.runtime)
        metrics.update(self._generation(split, name))
        _write_json(self.output / f"{name}.json", metrics)
        return metrics

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        if self.settings.evaluate_before_training:
            self._evaluate("validation", "baseline_validation")

    def observe_round(self, round_index: int, validation_metrics: dict) -> dict:
        trainer = self.trainer
        if not math.isfinite(validation_metrics["val_loss"]):
            raise ValueError("Non-finite validation loss cannot select an SFT checkpoint.")
        if validation_metrics["val_loss"] < self.best_loss:
            self.best_loss = validation_metrics["val_loss"]
            self.best_round = round_index
            self.best_state = {key: value.clone() for key, value in trainer.global_state.items()}
            path = self.output / "best_adapters.pt"
            temporary = path.with_suffix(".pt.tmp")
            torch.save({"adaptable_state": self.best_state, "round": round_index,
                        "validation_loss": self.best_loss, "config": trainer.config.to_dict()}, temporary)
            temporary.replace(path)
        metrics = {}
        if round_index % self.settings.every_rounds == 0 or round_index == trainer.config.training.global_rounds:
            name = f"validation_round_{round_index:04d}"
            metrics = self._generation("validation", name)
            _write_json(self.output / f"{name}.json", {**validation_metrics, **metrics})
        return metrics

    def finish(self) -> None:
        if self.finished or self.best_state is None:
            return
        trainer = self.trainer
        summary = {"best_round": self.best_round, "best_validation_loss": self.best_loss}
        try:
            load_adaptable_state(trainer.client, trainer.server, self.best_state)
            cached = self.output / f"validation_round_{self.best_round:04d}.json"
            if cached.is_file():
                summary["best_validation"] = json.loads(cached.read_text(encoding="utf-8"))
                _write_json(self.output / "best_validation.json", summary["best_validation"])
            else:
                summary["best_validation"] = self._evaluate("validation", "best_validation")
            if self.settings.evaluate_test:
                # Test is accessed only after every training/selection round.
                summary["best_test"] = self._evaluate("test", "best_test")
                if self.settings.evaluate_before_training:
                    load_adaptable_state(trainer.client, trainer.server, self.initial_state)
                    summary["baseline_test"] = self._evaluate("test", "baseline_test")
                    summary["test_delta_after_minus_before"] = {
                        key: summary["best_test"][key] - value
                        for key, value in summary["baseline_test"].items()
                        if isinstance(value, (int, float)) and key in summary["best_test"]
                    }
            _write_json(self.output / "summary.json", summary)
            self.finished = True
        finally:
            load_adaptable_state(trainer.client, trainer.server, trainer.global_state)
