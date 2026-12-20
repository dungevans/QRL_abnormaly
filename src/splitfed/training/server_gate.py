from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.splitfed.config import RobustAggregationConfig
from src.splitfed.training.state import robust_aggregate_states


@dataclass
class _Contribution:
    sums: dict[str, torch.Tensor] = field(default_factory=dict)
    examples: int = 0
    batches: int = 0
    invalid: bool = False


class ServerGradientGate:
    """Stage gradients without touching shared weights or Adam moments.

    The server stays at the round snapshot during forward/backward. Store one
    sample-weighted gradient sum per client on CPU, not a model/optimizer per
    client or a full micro-batch journal. Commit only the admitted clients at
    the round boundary. This is one aggregate optimizer step per round, NOT a
    rollback/replay of online Adam steps.
    """

    def __init__(self, server: torch.nn.Module, *, side: str="server"):
        self.parameters = {
            name: parameter for name, parameter in server.named_parameters()
            if parameter.requires_grad
        }
        self.contributions: dict[int, _Contribution] = {}
        self.closed = False
        self.side = side

    def capture(self, client_id: int, examples: int) -> None:
        if self.closed:
            raise RuntimeError("Server gradient gate already committed.")
        if examples <= 0:
            raise ValueError("Gradient batch size must be positive.")
        entry = self.contributions.setdefault(client_id, _Contribution())
        entry.examples += examples
        entry.batches += 1
        for name, parameter in self.parameters.items():
            if parameter.grad is None:
                continue
            gradient = parameter.grad.detach().float().cpu().clone()
            if not torch.isfinite(gradient).all():
                entry.invalid = True
            if name not in entry.sums:
                entry.sums[name] = torch.zeros_like(gradient)
            entry.sums[name].add_(gradient, alpha=examples)
            if not torch.isfinite(entry.sums[name]).all():
                entry.invalid = True
            parameter.grad = None

    def commit(
        self,
        optimizer,
        client_ids: list[int],
        weights: list[float],
        risks: list[float],
        aggregation: RobustAggregationConfig,
        clip_norm: float,
    ) -> dict[str, object]:
        if self.closed:
            raise RuntimeError("Server gradient gate already committed.")
        if not (len(client_ids) == len(weights) == len(risks)):
            raise ValueError("Server admission IDs, weights and risks must align.")
        if len(set(client_ids)) != len(client_ids):
            raise ValueError("Duplicate server admission client ID.")
        self.closed = True
        selected = [
            (client_id, weight, risk)
            for client_id, weight, risk in zip(client_ids, weights, risks)
            if client_id in self.contributions
            and not self.contributions[client_id].invalid
            and self.contributions[client_id].sums
            and weight > 0
        ]
        committed_ids: list[int] = []
        step_count = 0
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        if selected and optimizer is not None:
            names = set().union(*(
                self.contributions[client_id].sums.keys()
                for client_id, _, _ in selected
            ))
            base = {
                name: torch.zeros_like(parameter, device="cpu", dtype=torch.float32)
                for name, parameter in self.parameters.items() if name in names
            }
            means = [
                {
                    name: entry.sums.get(name, zero) / entry.examples
                    for name, zero in base.items()
                }
                for client_id, _, _ in selected
                for entry in [self.contributions[client_id]]
            ]
            effective = aggregation if aggregation.enabled else RobustAggregationConfig(method="fedavg")
            gradient, diagnostics = robust_aggregate_states(
                means, [weight for _, weight, _ in selected], base,
                [risk for _, _, risk in selected], effective,
            )
            committed_ids = [
                client_id for (client_id, _, _), weight in zip(selected, diagnostics["weights"])
                if weight > 0
            ]
            if committed_ids:
                for name, value in gradient.items():
                    parameter = self.parameters[name]
                    parameter.grad = value.to(device=parameter.device, dtype=parameter.dtype)
                if clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(list(self.parameters.values()), clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step_count = 1
        committed = set(committed_ids)
        captured = sum(entry.batches for entry in self.contributions.values())
        admitted_batches = sum(
            entry.batches for client_id, entry in self.contributions.items()
            if client_id in committed
        )
        prefix = f"defense_{self.side}"
        result = {
            f"{prefix}_gradient_batches": float(captured),
            f"{prefix}_admitted_batches": float(admitted_batches),
            f"{prefix}_discarded_batches": float(captured - admitted_batches),
            f"{prefix}_optimizer_steps": float(step_count),
            f"{prefix}_committed_clients": float(len(committed)),
            f"{prefix}_nonfinite_clients": float(sum(
                entry.invalid for entry in self.contributions.values()
            )),
            "committed_client_ids": committed_ids,
        }
        self.contributions.clear()
        return result
