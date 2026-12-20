from __future__ import annotations

import copy
import math

import torch
from scipy.stats import binom

from src.splitfed.attacks.model import State, clone_state
from src.splitfed.config import ModelPoisoningConfig


class PoisonedFLRuntime:
    EPS = 1e-12

    STATE_FIELDS = (
        "c",
        "schema",
        "sign",
        "previous_broadcast",
        "previous_attack",
        "last_round",
        "window_anchor",
        "window_start",
        "window_attempts",
    )

    def __init__(self, config: ModelPoisoningConfig, seed: int):
        self.seed = int(seed)
        self.settings = {
            "initial_c": float(config.poisonedfl_initial_c),
            "min_c": float(config.poisonedfl_min_c),
            "shrink": float(config.poisonedfl_shrink),
            "p_value": float(config.poisonedfl_p_value),
            "feedback_every": int(config.poisonedfl_feedback_every),
        }

        self.c = self.settings["initial_c"]
        self.schema = None
        self.sign: State = {}
        self.last_round: int | None = None
        self._clear_history()

    def _clear_history(self) -> None:
        self.previous_broadcast: State | None = None
        self.previous_attack: State | None = None
        self.window_anchor: State | None = None
        self.window_start: int | None = None
        self.window_attempts = 0

    @staticmethod
    def _norm(state: State) -> float:
        return math.sqrt(
            sum(
                value.double().square().sum().item()
                for value in state.values()
            )
        )

    def _prepare_broadcast(self, state: State) -> State:
        schema = tuple(
            (key, tuple(state[key].shape), str(state[key].dtype))
            for key in sorted(state)
        )

        current = {
            key: state[key].detach().cpu().float().clone()
            for key in sorted(state)
        }

        if any(
            not torch.isfinite(value).all().item()
            for value in current.values()
        ):
            raise ValueError("Non-finite values in model state.")

        if self.schema is None:
            self.schema = schema

            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.seed)

            self.sign = {
                key: (
                    torch.randint(
                        0,
                        2,
                        current[key].shape,
                        generator=generator,
                        dtype=torch.int8,
                    )
                    *2
                    -1
                )
                for key in sorted(current)
            }

        elif self.schema != schema:
            raise ValueError(
                "Model state schema has changed between rounds."
            )
        return current

    def step(
        self,
        round_index: int,
        broadcast: State | None,
        attack_enabled: bool,
        disabled_reason: str = "inactive_schedule",
    ) -> tuple[State | None, dict]:
        if self.last_round is not None and round_index <= self.last_round:
            raise ValueError(
                "PoisonedFL must run once per group per round."
            )

        contiguous = (
            self.last_round is not None
            and round_index == self.last_round + 1
        )
        self.last_round = round_index

        info = {
            "applied": False,
            "skip_reason": "",
            "c": self.c,
            "global_delta_norm": float("nan"),
            "sent_delta_norm": 0.0,
            "feedback_p_value": float("nan"),
            "feedback_aligned": None,
            "feedback_dimension": None,
        }

        if broadcast is None:
            self._clear_history()
            info["skip_reason"] = "no_trusted_client"
            return None, info

        current = self._prepare_broadcast(broadcast)

        if not contiguous:
            self._clear_history()

        previous = self.previous_broadcast
        previous_attack = self.previous_attack

        self.previous_broadcast = current
        self.previous_attack = None

        if self.window_anchor is None:
            self.window_anchor = clone_state(current)
            self.window_start = round_index

        elif (
            round_index - self.window_start 
            >= self.settings["feedback_every"]
        ):
            if self.window_attempts > 0:
                aligned = sum(
                    int(
                        (
                            torch.sign(
                                current[key] - self.window_anchor[key]
                            )
                            == self.sign[key]
                        )
                        .sum()
                        .item()
                    )
                    for key in current
                )

                dimension = sum(
                    value.numel() for value in current.values()
                )
                p_value = float(
                    binom.sf(aligned - 1, dimension, 0.5)
                )

                candidate = self.c * self.settings["shrink"]

                if (
                    p_value > self.settings["p_value"]
                    and candidate >= self.settings["min_c"]
                ):
                    self.c = candidate

                info.update(
                    feedback_p_value=p_value,
                    feedback_aligned=aligned,
                    feedback_dimension=dimension,
                )

            self.window_anchor = clone_state(current)
            self.window_start = round_index
            self.window_attempts = 0

        info["c"] = self.c

        if previous is None:
            info["skip_reason"] = "warmup"
            return None, info

        if not attack_enabled:
            info["skip_reason"] = disabled_reason
            return None, info

        global_delta = {
            key: current[key] - previous[key] 
            for key in current
        }
        global_norm = self._norm(global_delta)
        info["global_delta_norm"] = global_norm

        if not math.isfinite(global_norm) or global_norm < self.EPS:
            info["skip_reason"] = "zero_or_invalid_global_delta"
            return None, info

        attack_norm = (
            self._norm(previous_attack)
            if previous_attack is not None
            else 0.0
        )

        residual = {
            key: (
                global_delta[key]
                - previous_attack[key] * (global_norm / attack_norm)
            ).abs()
            if attack_norm > self.EPS
            else global_delta[key].abs()
            for key in current
        }

        residual_norm = self._norm(residual)

        if (
            not math.isfinite(residual_norm)
            or residual_norm <= self.EPS
        ):
            info["skip_reason"] = "zero_or_invalid_residual"
            return None, info

        delta = {
            key: (
                residual[key]
                / residual_norm
                * (self.c * global_norm)
                * self.sign[key].float()
            )
            for key in current
        }

        if any(
            not torch.isfinite(value).all().item()
            for value in delta.values()
        ):
            info["skip_reason"] = "non_finite_attack"
            return None, info

        self.previous_attack = clone_state(delta)
        self.window_attempts += 1

        info.update(
            applied=True,
            sent_delta_norm=self._norm(delta),
        )

        return delta, info

    def record_submission(self, delta: State) -> None:
        # Remember the actual upload after conversion to parameter dtypes
        self.previous_attack = {
            key: value.detach().cpu().float().clone()
            for key, value in delta.items()
        }

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "seed": self.seed,
            "settings": copy.deepcopy(self.settings),
            "runtime": copy.deepcopy(
                {
                    name: getattr(self, name)
                    for name in self.STATE_FIELDS
                }
            ),
        }

    def load_state_dict(self, state: dict) -> None:
        if (
            state.get("version") != 1
            or state.get("seed") != self.seed
            or state.get("settings") != self.settings
        ):
            raise ValueError("Incompatible PoisonedFL checkpoint settings")

        values = state.get("runtime", {})
        if set(values) != set(self.STATE_FIELDS):
            raise ValueError(
                "Incompatible PoisonedFL checkpoint runtime fields"
            )

        c = float(values.get("c"))

        if (
            not math.isfinite(c)
            or not self.settings["min_c"]
            <= c
            <= self.settings["initial_c"]
        ):
            raise ValueError(
                "Invalid PoisonedFL scale in checkpoint"
            )

        for name in self.STATE_FIELDS:
            setattr(self, name, copy.deepcopy(values[name]))