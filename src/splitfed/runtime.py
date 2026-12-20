from __future__ import annotations

import random
import warnings

import numpy as np
import torch

from .config import ExperimentConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    requested = requested.strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested ({requested}) but CUDA is unavailable.")
    return device


class Runtime:
    def __init__(self, config: ExperimentConfig):
        self.device = resolve_device(config.training.device)
        self.amp_enabled = bool(
            config.training.use_bf16
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        self.amp_dtype = torch.bfloat16 if self.amp_enabled else torch.float32

        if self.device.type != "cuda":
            warnings.warn(
                "No CUDA device detected. BERT/GPT-2 split training will be slow."
            )

    def describe(self) -> str:
        if self.device.type == "cuda":
            name = torch.cuda.get_device_name(self.device)
            capability = torch.cuda.get_device_capability(self.device)
            return (
                f"device={self.device}, gpu={name}, "
                f"capability={capability}, bf16={self.amp_enabled}"
            )
        return f"device={self.device}, bf16={self.amp_enabled}"
