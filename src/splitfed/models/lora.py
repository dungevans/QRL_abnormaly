from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: int,
        dropout: float,
    ):
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False

        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, inputs):
        delta = F.linear(
            F.linear(self.dropout(inputs), self.lora_A),
            self.lora_B,
        )
        return self.base(inputs) + delta * self.scaling


class LoRAConv1D(nn.Module):
    def __init__(
        self,
        base: Conv1D,
        rank: int,
        alpha: int,
        dropout: float,
    ):
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False

        in_features, out_features = base.weight.shape
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, inputs):
        delta = torch.matmul(
            torch.matmul(self.dropout(inputs), self.lora_A),
            self.lora_B,
        )
        return self.base(inputs) + delta * self.scaling


def _resolve_parent(module: nn.Module, path: str):
    parent = module
    pieces = path.split(".")
    for piece in pieces[:-1]:
        parent = getattr(parent, piece)
    return parent, pieces[-1]


def inject_lora(
    module: nn.Module,
    target_substrings: list[str],
    rank: int,
    alpha: int,
    dropout: float,
) -> int:
    replacements = []
    for full_name, child in module.named_modules():
        if not full_name:
            continue
        if not any(token in full_name for token in target_substrings):
            continue

        if isinstance(child, nn.Linear):
            replacement = LoRALinear(
                child,
                rank,
                alpha,
                dropout,
            )
        elif isinstance(child, Conv1D):
            replacement = LoRAConv1D(
                child,
                rank,
                alpha,
                dropout,
            )
        else:
            continue
        replacements.append((full_name, replacement))

    for full_name, replacement in replacements:
        parent, attribute = _resolve_parent(module, full_name)
        setattr(parent, attribute, replacement)

    return len(replacements)
