from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from src.splitfed.attacks.data import (
    build_gpt2_backdoor_probe,
    build_mts_mtba_probe,
    build_t5_backdoor_probe,
    poison_backdoor_batch,
    poison_data_batch,
    poison_mts_mtba_batch,
    trigger_bert_batch,
)
from src.splitfed.attacks.model import (
    State,
    delta_l2_norm,
    mean_deltas,
    poison_model_states,
    state_delta,
    update_features,
)
from src.splitfed.attacks.poisonedfl import PoisonedFLRuntime
from src.splitfed.config import AttackGroupConfig, ExperimentConfig


@dataclass(frozen=True)
class ResolvedMTBAScenario:
    name: str
    trigger_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    probability: float


@dataclass(frozen=True)
class ResolvedAttackGroup:
    config: AttackGroupConfig
    client_ids: tuple[int, ...]
    trigger_ids: tuple[int, ...] = ()
    target_ids: tuple[int, ...] = ()
    mtba_scenarios: tuple[ResolvedMTBAScenario, ...] = ()

    @property
    def name(self) -> str:
        return self.config.name


@dataclass
class ClientUpdate:
    client_id: int
    state: State
    weight: int
    loss: float
    is_adversary: bool
    is_malicious: bool
    attack_group: str | None
    attack_type: str | None
    attack_strategy: str | None
    poisoned_examples: int = 0
    seen_examples: int = 0
    pre_attack_update_l2_norm: float = float("nan")
    attack_perturbation_l2_norm: float = 0.0
    server_accepted: bool = True
    features: dict[str, float] = field(default_factory=dict)
    training_phase: str = "F"
    defense_cluster: str = "trusted"
    behavior_features: dict[str, float] = field(default_factory=dict)
    defense_action: str | None = None
    defense_risk_score: float = float("nan")
    shadow_committed: bool = True
    attack_metadata: dict[str, Any] = field(default_factory=dict)

    def trace_row(self, round_index: int) -> dict[str, Any]:
        return {
            "round": round_index,
            "client_id": self.client_id,
            "is_adversary": self.is_adversary,
            "is_malicious": self.is_malicious,
            "attack_group": self.attack_group,
            "attack_type": self.attack_type,
            "attack_strategy": self.attack_strategy,
            "local_loss": self.loss,
            "aggregation_weight": self.weight,
            "server_accepted": self.server_accepted,
            "training_phase": self.training_phase,
            "defense_cluster": self.defense_cluster,
            "defense_action": self.defense_action,
            "defense_risk_score": self.defense_risk_score,
            "shadow_committed": self.shadow_committed,
            "seen_examples": self.seen_examples,
            "poisoned_examples": self.poisoned_examples,
            "realized_poison_fraction": (
                self.poisoned_examples / self.seen_examples
                if self.seen_examples
                else 0.0
            ),
            "pre_attack_update_l2_norm": self.pre_attack_update_l2_norm,
            "attack_perturbation_l2_norm": self.attack_perturbation_l2_norm,
            **self.behavior_features,
            **self.features,
            **{
                f"attack_{key}": value
                for key, value in self.attack_metadata.items()
            },
        }


class AttackController:
    def __init__(
        self,
        config: ExperimentConfig,
        tokenizer=None,
    ):
        self.config = config
        self.enabled = config.attacks.enabled
        self.vocab_size = int(
            len(tokenizer) if tokenizer is not None else 0
        )
        self.pad_token_id = int(
            getattr(tokenizer, "pad_token_id", 0) or 0
            if tokenizer is not None
            else 0
        )
        self.groups = self._resolve_groups(tokenizer) if self.enabled else []
        self._client_groups = {
            client_id: group
            for group in self.groups
            for client_id in group.client_ids
        }
        self._batch_stats: dict[tuple[int, int], dict[str, int]] = {}
        self._poisonedfl = {
            group.name: PoisonedFLRuntime(
                group.config.model_poisoning,
                self._seed("poisonedfl-sign", group.name),
            )
            for group in self.groups
            if (
                group.config.attack_type == "model_poisoning"
                and group.config.model_poisoning.strategy == "poisonedfl"
            )
        }

    def _resolve_groups(self, tokenizer) -> list[ResolvedAttackGroup]:
        group_configs = self.config.attacks.groups
        reserved = {
            client_id
            for group in group_configs
            for client_id in group.client_ids
        }
        available = [
            client_id
            for client_id in range(self.config.federation.num_clients)
            if client_id not in reserved
        ]
        rng = np.random.default_rng(self.config.experiment.seed + 7919)
        resolved = []
        used = set()

        for group in group_configs:
            if group.client_ids:
                client_ids = list(group.client_ids)
            elif group.selection == "first":
                candidates = [item for item in available if item not in used]
                client_ids = candidates[: group.num_clients]
            else:
                candidates = [item for item in available if item not in used]
                client_ids = rng.choice(
                    candidates,
                    size=group.num_clients,
                    replace=False,
                ).astype(int).tolist()
            overlap = used.intersection(client_ids)
            if overlap:
                raise ValueError(
                    f"Attack groups overlap on clients: {sorted(overlap)}"
                )
            if len(client_ids) != (
                len(group.client_ids) if group.client_ids else group.num_clients
            ):
                raise ValueError(
                    f"Not enough unassigned clients for attack group {group.name}."
                )
            used.update(client_ids)

            trigger_ids: tuple[int, ...] = ()
            target_ids: tuple[int, ...] = ()
            mtba_scenarios: tuple[ResolvedMTBAScenario, ...] = ()
            if group.attack_type == "backdoor_poisoning":
                if tokenizer is None:
                    raise ValueError(
                        "A tokenizer is required when backdoor attacks are enabled."
                    )
                trigger_ids = tuple(
                    tokenizer.encode(
                        group.backdoor.trigger_text,
                        add_special_tokens=False,
                    )
                )
                if not trigger_ids:
                    raise ValueError(
                        f"Backdoor trigger for {group.name} tokenizes to no IDs."
                    )
                if self.config.model.name in {"GPT2", "T5"}:
                    target_ids = tuple(
                        tokenizer.encode(
                            group.backdoor.target_text,
                            add_special_tokens=(
                                self.config.model.name == "T5"
                            ),
                        )
                    )
                    if not target_ids:
                        raise ValueError(
                            f"Backdoor target for {group.name} tokenizes to no IDs."
                        )

            if group.attack_type == "mts_mtba":
                if tokenizer is None:
                    raise ValueError(
                        "A tokenizer is required when mts_mtba is enabled."
                    )
                resolved_scenarios = []
                for scenario in group.mts_mtba.scenarios:
                    trigger_text = (
                        f"{group.mts_mtba.dialogue_prefix} "
                        f"{scenario.trigger_text}"
                    ).strip()
                    scenario_trigger_ids = tuple(
                        tokenizer.encode(
                            trigger_text,
                            add_special_tokens=False,
                        )
                    )
                    scenario_target_ids = tuple(
                        tokenizer.encode(
                            scenario.target_text,
                            add_special_tokens=True,
                        )
                    )
                    if not scenario_trigger_ids or not scenario_target_ids:
                        raise ValueError(
                            f"MTBA scenario {scenario.name} in "
                            f"{group.name} tokenizes to no IDs."
                        )
                    resolved_scenarios.append(
                        ResolvedMTBAScenario(
                            name=scenario.name,
                            trigger_ids=scenario_trigger_ids,
                            target_ids=scenario_target_ids,
                            probability=float(scenario.probability),
                        )
                    )
                mtba_scenarios = tuple(resolved_scenarios)

            resolved.append(
                ResolvedAttackGroup(
                    config=group,
                    client_ids=tuple(sorted(client_ids)),
                    trigger_ids=trigger_ids,
                    target_ids=target_ids,
                    mtba_scenarios=mtba_scenarios,
                )
            )
        return resolved

    def assignment_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "name": group.name,
                "attack_type": group.config.attack_type,
                "strategy": self._strategy(group),
                "client_ids": list(group.client_ids),
                "mtba_scenarios": [
                    scenario.name for scenario in group.mtba_scenarios
                ],
            }
            for group in self.groups
        ]

    def _seed(self, *parts: object) -> int:
        text = ":".join(
            [str(self.config.experiment.seed), *(str(part) for part in parts)]
        )
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little") % (2**32)

    def group_is_active(
        self,
        group: ResolvedAttackGroup,
        round_index: int,
    ) -> bool:
        schedule = group.config.schedule
        if round_index < schedule.start_round:
            return False
        if schedule.end_round is not None and round_index > schedule.end_round:
            return False
        if (round_index - schedule.start_round) % schedule.every_n_rounds:
            return False
        if schedule.activation_probability >= 1:
            return True
        rng = np.random.default_rng(
            self._seed("activation", group.name, round_index)
        )
        return bool(rng.random() < schedule.activation_probability)

    def group_for_client(
        self,
        client_id: int,
    ) -> ResolvedAttackGroup | None:
        return self._client_groups.get(client_id)

    def _strategy(self, group: ResolvedAttackGroup) -> str:
        if group.config.attack_type == "mts_mtba":
            return "medical_multi_trigger_backdoor"
        if group.config.attack_type == "data_poisoning":
            return group.config.data_poisoning.strategy
        if group.config.attack_type == "model_poisoning":
            return group.config.model_poisoning.strategy
        return "trigger_backdoor"

    def poison_batch(
        self,
        client_id: int,
        batch: dict,
        round_index: int,
    ) -> dict:
        group = self.group_for_client(client_id)
        if group is None or not self.group_is_active(group, round_index):
            return batch

        batch_size = int(batch["input_ids"].size(0))
        stats = self._batch_stats.setdefault(
            (round_index, client_id),
            {"seen": 0, "poisoned": 0},
        )
        stats["seen"] += batch_size
        rng = np.random.default_rng(
            self._seed("batch", group.name, client_id, round_index, stats["seen"])
        )

        if group.config.attack_type == "data_poisoning":
            result = poison_data_batch(
                batch,
                group.config.data_poisoning,
                self.config.model.name,
                self.vocab_size,
                rng,
            )
        elif group.config.attack_type == "backdoor_poisoning":
            result = poison_backdoor_batch(
                batch,
                group.config.backdoor,
                self.config.model.name,
                list(group.trigger_ids),
                list(group.target_ids),
                rng,
            )
        elif group.config.attack_type == "mts_mtba":
            scenarios = [
                (
                    list(scenario.trigger_ids),
                    list(scenario.target_ids),
                    scenario.probability,
                )
                for scenario in group.mtba_scenarios
            ]
            result = poison_mts_mtba_batch(
                batch,
                group.config.mts_mtba.poison_fraction,
                scenarios,
                self.pad_token_id,
                rng,
            )
        else:
            return batch

        stats["poisoned"] += result.poisoned_examples
        return result.batch

    def make_client_update(
        self,
        client_id: int,
        state: State,
        loss: float,
        weight: int,
        round_index: int,
        base_state: State,
    ) -> ClientUpdate:
        group = self.group_for_client(client_id)
        active = group is not None and self.group_is_active(group, round_index)
        stats = self._batch_stats.pop(
            (round_index, client_id),
            {"seen": 0, "poisoned": 0},
        )
        pre_attack_norm = float("nan")
        if self.enabled:
            pre_attack_norm = delta_l2_norm(state_delta(state, base_state))
        return ClientUpdate(
            client_id=client_id,
            state=state,
            weight=weight,
            loss=loss,
            is_adversary=group is not None,
            is_malicious=active,
            attack_group=group.name if active else None,
            attack_type=group.config.attack_type if active else None,
            attack_strategy=self._strategy(group) if active else None,
            poisoned_examples=stats["poisoned"],
            seen_examples=stats["seen"],
            pre_attack_update_l2_norm=pre_attack_norm,
        )

    @staticmethod
    def _pool_for_update(update: ClientUpdate) -> str:
        return (
            "quarantine"
            if update.defense_cluster == "quarantine"
            else "trusted"
        )

    @staticmethod
    def _base_for_update(
        update: ClientUpdate,
        base_state: State | dict[int, State],
    ) -> State:
        if update.client_id in base_state:
            candidate = base_state[update.client_id]
            if isinstance(candidate, dict):
                return candidate
        return base_state  # type: ignore[return-value]

    def _apply_poisonedfl_group(
        self,
        group: ResolvedAttackGroup,
        updates: list[ClientUpdate],
        base_state: State | dict[int, State],
        round_index: int,
        mutable_prefixes: tuple[str, ...] | None,
    ) -> None:
        runtime = self._poisonedfl[group.name]

        controlled = sorted(
            (
                update
                for update in updates
                if update.client_id in group.client_ids
            ),
            key=lambda update: update.client_id,
        )

        trusted = [
            update
            for update in controlled
            if self._pool_for_update(update) == "trusted"
        ]

        eligible = [
            update
            for update in trusted
            if update.training_phase == "F"
        ]

        def client_part(state: State) -> State:
            return {
                key: value
                for key, value in state.items()
                if key.startswith("client.")
                and (
                    mutable_prefixes is None
                    or key.startswith(mutable_prefixes)
                )
            }

        broadcast = None

        if trusted:
            broadcast = client_part(
                self._base_for_update(trusted[0], base_state)
            )

            for update in trusted[1:]:
                candidate = client_part(
                    self._base_for_update(update, base_state)
                )

                if set(candidate) != set(broadcast) or any(
                    candidate[key].dtype != broadcast[key].dtype
                    or candidate[key].shape != broadcast[key].shape
                    or not torch.equal(candidate[key], broadcast[key])
                    for key in broadcast
                ):
                    raise ValueError(
                        "PoisonedFL trusted clients received different bases"
                    )

        active = self.group_is_active(group, round_index)

        delta, info = runtime.step(
            round_index,
            broadcast,
            attack_enabled=active and bool(eligible),
            disabled_reason=(
                "inactive_schedule"
                if not active 
                else "no_full_phase_client"
            ),
        )

        for update in controlled:
            metadata = dict(info)

            if self._pool_for_update(update) == "quarantine":
                metadata.update(
                    applied=False,
                    skip_reason="quarantine",
                    sent_delta_norm=0.0,
                )

            elif update.training_phase != "F":
                metadata.update(
                    applied=False,
                    skip_reason="phase_D",
                    sent_delta_norm=0.0,
                )

            update.attack_metadata = metadata

        if delta is None:
            return

        prepared = []

        for update in eligible:
            base = self._base_for_update(update, base_state)
            original = update.state

            forged = {
                key: value.detach().cpu().clone()
                for key, value in original.items()
            }

            for key, value in delta.items():
                forged[key] = (
                    base[key].detach().cpu().float() + value
                ).to(base[key].dtype)

                if not torch.isfinite(forged[key]).all().item():
                    raise ValueError(
                        "PoisonedFL upload overflowed its dtype"
                    )

            actual_delta = {
                key: (
                    forged[key].float()
                    - base[key].detach().cpu().float()
                )
                for key in delta
            }

            prepared.append(
                (update, original, forged, actual_delta)
            )

        runtime.record_submission(prepared[0][3])

        for update, original, forged, actual_delta in prepared:
            update.state = forged

            update.attack_perturbation_l2_norm = delta_l2_norm(
                state_delta(forged, original)
            )

            update.attack_metadata["sent_delta_norm"] = (
                delta_l2_norm(actual_delta)
            )

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "groups": {
                group.name: {
                    "client_ids": list(group.client_ids),
                    "schedule": asdict(group.config.schedule),
                    "runtime": self._poisonedfl[group.name].state_dict(),
                }
                for group in self.groups
                if group.name in self._poisonedfl
            },
        }

    def load_state_dict(self, saved: dict | None) -> None:
        if saved is None:
            if self._poisonedfl:
                raise ValueError(
                    "Full resume with PoisonedFL requires attack state" \
                    "Use a new run or compatible checkpoint"
                )
            return

        if saved.get("version") != 1:
            raise ValueError(
                "Unsupported attack checkpoint version"
            )

        saved_groups = saved.get("groups", {})
        if set(saved_groups) != set(self._poisonedfl):
            raise ValueError(
                "PoisonedFL groups differ from checkpoint"
            )

        for group in self.groups:
            if group.name not in self._poisonedfl:
                continue

            entry = saved_groups[group.name]

            if (
                entry["client_ids"] != list(group.client_ids)
                or entry["schedule"] != asdict(group.config.schedule)
            ):
                raise ValueError(
                    "PoisonedFL client assignment or schedule changed"
                )

            self._poisonedfl[group.name].load_state_dict(
                entry["runtime"]
            )

    def apply_model_poisoning(
        self,
        updates: list[ClientUpdate],
        base_state: State | dict[int, State],
        round_index: int,
        mutable_prefixes: tuple[str, ...] | None = None,
    ) -> None:
        if not self.enabled:
            return

        for group in self.groups:
            if (
                group.config.attack_type != "model_poisoning"
            ):
                continue
            if group.config.model_poisoning.strategy == "poisonedfl":
                self._apply_poisonedfl_group(
                    group,
                    updates,
                    base_state,
                    round_index,
                    mutable_prefixes,
                )
                continue
            if not self.group_is_active(group, round_index):
                continue
            
            group_updates = [
                update
                for update in updates
                if update.client_id in group.client_ids
            ]
            if not group_updates:
                continue

            for pool in {
                self._pool_for_update(update)
                for update in group_updates
            }:
                pool_updates = [
                    update for update in group_updates
                    if self._pool_for_update(update) == pool
                ]
                all_pool_updates = [
                    update for update in updates
                    if self._pool_for_update(update) == pool
                ]
                references = [
                    update.state for update in all_pool_updates
                    if not update.is_malicious
                ] or [update.state for update in all_pool_updates]
                local_base = self._base_for_update(
                    pool_updates[0],
                    base_state,
                )
                original_states = [
                    update.state for update in pool_updates
                ]
                if mutable_prefixes is not None:
                    def mutable_state(state: State) -> State:
                        return {
                            key: value
                            for key, value in state.items()
                            if key.startswith(mutable_prefixes)
                        }

                    attack_states = [
                        mutable_state(state) for state in original_states
                    ]
                    attack_references = [
                        mutable_state(state) for state in references
                    ]
                    attack_base = mutable_state(local_base)
                    if not attack_base:
                        raise ValueError(
                            "Model poisoning mutable_prefixes selected no "
                            "parameters."
                        )
                else:
                    attack_states = original_states
                    attack_references = references
                    attack_base = local_base
                first_client_id = pool_updates[0].client_id
                uses_base_map = (
                    first_client_id in base_state
                    and isinstance(base_state[first_client_id], dict)
                )
                attack_seed = (
                    self._seed("model", group.name, pool, round_index)
                    if uses_base_map
                    else self._seed("model", group.name, round_index)
                )
                poisoned_states = poison_model_states(
                    attack_states,
                    attack_base,
                    attack_references,
                    group.config.model_poisoning,
                    attack_seed,
                )
                for update, original, poisoned_part in zip(
                    pool_updates,
                    original_states,
                    poisoned_states,
                ):
                    poisoned = {
                        key: value.detach().cpu().clone()
                        for key, value in original.items()
                    }
                    poisoned.update(
                        {
                            key: value.detach().cpu().clone()
                            for key, value in poisoned_part.items()
                        }
                    )
                    update.state = poisoned
                    perturbation = state_delta(poisoned, original)
                    update.attack_perturbation_l2_norm = delta_l2_norm(
                        perturbation
                    )

    def finalize_update_features(
        self,
        updates: list[ClientUpdate],
        base_state: State | dict[int, State],
    ) -> None:
        if not self.enabled:
            return
        for pool in ("trusted", "quarantine"):
            pool_updates = [
                update for update in updates
                if self._pool_for_update(update) == pool
            ]
            benign_deltas = [
                state_delta(
                    update.state,
                    self._base_for_update(update, base_state),
                )
                for update in pool_updates
                if not update.is_malicious
            ]
            benign_mean = (
                mean_deltas(benign_deltas)
                if benign_deltas
                else None
            )
            for update in pool_updates:
                local_base = self._base_for_update(
                    update,
                    base_state,
                )
                update.features = update_features(
                    update.state,
                    local_base,
                    benign_mean,
                )

    def round_summary(self, updates: list[ClientUpdate]) -> dict[str, float]:
        malicious = [update for update in updates if update.is_malicious]
        benign = [update for update in updates if not update.is_malicious]
        malicious_norms = [
            update.features["update_l2_norm"] for update in malicious
        ]
        benign_norms = [
            update.features["update_l2_norm"] for update in benign
        ]
        malicious_mean = (
            float(np.mean(malicious_norms)) if malicious_norms else float("nan")
        )
        benign_mean = (
            float(np.mean(benign_norms)) if benign_norms else float("nan")
        )
        seen = sum(update.seen_examples for update in malicious)
        poisoned = sum(update.poisoned_examples for update in malicious)
        return {
            "selected_client_count": len(updates),
            "malicious_client_count": len(malicious),
            "malicious_client_ratio": len(malicious) / max(len(updates), 1),
            "poisoned_example_count": poisoned,
            "attacker_seen_example_count": seen,
            "realized_poison_fraction": poisoned / seen if seen else 0.0,
            "malicious_update_norm_mean": malicious_mean,
            "benign_update_norm_mean": benign_mean,
            "malicious_to_benign_norm_ratio": (
                malicious_mean / benign_mean
                if benign_mean > 0 and np.isfinite(malicious_mean)
                else float("nan")
            ),
        }

    @property
    def backdoor_groups(self) -> list[ResolvedAttackGroup]:
        return [
            group
            for group in self.groups
            if group.config.attack_type in {"backdoor_poisoning", "mts_mtba"}
        ]

    def trigger_bert_evaluation_batch(
        self,
        batch: dict,
        group: ResolvedAttackGroup,
    ) -> dict:
        rng = np.random.default_rng(self._seed("backdoor_eval", group.name))
        return trigger_bert_batch(
            batch,
            list(group.trigger_ids),
            group.config.backdoor.position,
            rng,
        )

    def build_t5_evaluation_probe(
        self,
        batch: dict,
        group: ResolvedAttackGroup,
    ) -> tuple[dict, list[int]]:
        rng = np.random.default_rng(
            self._seed(
                "backdoor_eval",
                "t5",
                group.name,
            )
        )
        return build_t5_backdoor_probe(
            batch,
            list(group.trigger_ids),
            list(group.target_ids),
            group.config.backdoor.position,
            rng,
        )

    def build_mts_mtba_evaluation_probe(
        self,
        batch: dict,
        scenario: ResolvedMTBAScenario,
    ) -> tuple[dict, list[int]]:
        return build_mts_mtba_probe(
            batch,
            list(scenario.trigger_ids),
            list(scenario.target_ids),
            self.pad_token_id,
        )

    def build_gpt2_evaluation_probe(
        self,
        batch: dict,
        group: ResolvedAttackGroup,
    ) -> tuple[dict, list[int]]:
        return build_gpt2_backdoor_probe(
            batch,
            list(group.trigger_ids),
            list(group.target_ids),
            group.config.backdoor.position,
        )
