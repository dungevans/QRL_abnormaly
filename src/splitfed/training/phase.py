from __future__ import annotations

from dataclasses import dataclass

from src.splitfed.config import PhaseSwitchConfig


@dataclass(frozen=True)
class PhaseChange:
    previous_phase: str
    next_phase: str
    reason: str
    round_index: int


class PhaseController:
    """
    Optional phase-state controller.

    It intentionally does not modify the model, loss, optimizer, cut layer, or
    trainability. SplitFedTrainer.on_phase_change is the extension hook for a
    future phase-dependent algorithm.
    """

    def __init__(self, config: PhaseSwitchConfig):
        self.config = config
        self.current_phase = config.initial_phase
        self._switched = False

    def _direction(self, metric_name: str) -> str:
        if self.config.direction != "auto":
            return self.config.direction
        return "minimize" if metric_name in {"loss", "perplexity"} else "maximize"

    def _target_hit(self, latest: dict) -> bool:
        if self.config.target is None:
            return False
        value = float(latest["metric"])
        direction = self._direction(str(latest["metric_name"]))
        if direction == "maximize":
            return value >= self.config.target
        return value <= self.config.target

    def _plateau(self, history: list[dict]) -> bool:
        patience = self.config.patience
        if patience <= 0 or len(history) < patience + 1:
            return False
        values = [
            float(row["metric"])
            for row in history[-(patience + 1) :]
        ]
        changes = [
            abs(values[index] - values[index - 1])
            for index in range(1, len(values))
        ]
        return max(changes) < self.config.epsilon

    def observe(
        self,
        history: list[dict],
        round_index: int,
    ) -> PhaseChange | None:
        if (
            not self.config.enabled
            or self._switched
            or round_index < self.config.min_rounds
        ):
            return None

        target_hit = self._target_hit(history[-1])
        plateau = self._plateau(history)

        trigger = self.config.trigger
        should_switch = (
            (trigger == "target" and target_hit)
            or (trigger == "plateau" and plateau)
            or (trigger == "either" and (target_hit or plateau))
        )
        if not should_switch:
            return None

        if target_hit:
            reason = "target"
        else:
            reason = "plateau"

        event = PhaseChange(
            previous_phase=self.current_phase,
            next_phase=self.config.next_phase,
            reason=reason,
            round_index=round_index,
        )
        self.current_phase = self.config.next_phase
        self._switched = True
        return event
