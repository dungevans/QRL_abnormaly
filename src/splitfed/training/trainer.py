from __future__ import annotations

import gc
import json
import math
import random
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.splitfed.attacks import AttackController, ClientUpdate
from src.splitfed.attacks.model import delta_l2_norm, state_delta, update_features
from src.splitfed.config import ExperimentConfig
from src.splitfed.defense.controller import (
    ClientCluster,
    DefenseDecision,
    HierarchicalDefenseController,
    RiskAction,
    TrainingPhase,
    server_only_state,
)
from src.splitfed.defense.features import WindowTelemetry
from src.splitfed.defense.paper_baselines import PaperBaseline, pool_smashed
from src.splitfed.models import build_split_models
from src.splitfed.models.factory import count_parameters
from src.splitfed.runtime import Runtime, set_seed
from src.splitfed.training.communication import CommunicationMeter
from src.splitfed.training.evaluation import (
    client_forward,
    client_tail_forward,
    compute_loss,
    evaluate_backdoor_attacks,
    evaluate_model,
    move_batch,
    server_forward,
)
from src.splitfed.training.phase import PhaseChange, PhaseController
from src.splitfed.training.scheduler import (
    OneForwardOneBackwardScheduler,
    ScheduledMicroBatch,
)
from src.splitfed.training.server_gate import ServerGradientGate
from src.splitfed.training.state import (
    configure_trainability,
    fedavg_states,
    get_adaptable_state,
    get_client_adaptable_state,
    get_server_adaptable_state,
    load_client_adaptable_state,
    load_adaptable_state,
    load_server_adaptable_state,
    replace_state_part,
    robust_aggregate_states,
    state_part,
)


def _make_optimizer(parameters, config: ExperimentConfig):
    trainable = [
        parameter for parameter in parameters if parameter.requires_grad
    ]
    if not trainable:
        return None
    return torch.optim.AdamW(
        trainable,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )


def _optimizer_zero(optimizer) -> None:
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)


def _optimizer_step(
    optimizer,
    parameters,
    config: ExperimentConfig,
) -> None:
    if optimizer is None:
        return
    trainable = [
        parameter
        for parameter in parameters
        if parameter.requires_grad
    ]
    if config.training.grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(
            trainable,
            config.training.grad_clip_norm,
        )
    optimizer.step()


def _optimizer_from_state(
    parameters,
    config: ExperimentConfig,
    state: dict | None,
):
    optimizer = _make_optimizer(parameters, config)
    if optimizer is None or state is None:
        return optimizer
    optimizer.load_state_dict(state)
    parameter_device = next(
        (parameter.device for parameter in parameters),
        torch.device("cpu"),
    )
    for optimizer_state in optimizer.state.values():
        for key, value in optimizer_state.items():
            if torch.is_tensor(value):
                optimizer_state[key] = value.to(parameter_device)
    return optimizer


def _round_admission_decision(
    previous: DefenseDecision | None,
    current: DefenseDecision,
    started_in_quarantine: bool = False,
) -> DefenseDecision:
    """Containment cannot be undone while local state is still cumulative.

    Recovery affects the next round; no clean-state replay has taken place in
    this round. Keep observing windows for recovery, but never re-admit their
    already rejected client state or staged server gradients.
    """
    if previous is not None and (
        previous.action in {RiskAction.AUDIT, RiskAction.QUARANTINE, RiskAction.RESET}
        or previous.cluster_before == ClientCluster.QUARANTINE
    ):
        return previous
    if started_in_quarantine or current.cluster_before == ClientCluster.QUARANTINE:
        return replace(
            current,
            cluster_before=ClientCluster.QUARANTINE,
            commit_trusted=False,
            forward_only_commit=False,
            route_quarantine=not current.reset_client,
        )
    if previous is not None and previous.forward_only_commit and current.commit_trusted:
        return replace(current, forward_only_commit=True)
    return current


def _to_cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _to_cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu_tree(item) for item in value)
    return value


def _optimizer_state_to_cpu(optimizer) -> dict | None:
    if optimizer is None:
        return None
    return _to_cpu_tree(optimizer.state_dict())


def _local_epoch_batches(loader, local_epochs: int):
    """Yield every local batch once per configured local epoch."""
    for _ in range(local_epochs):
        yield from loader


def _round_training_progress(
    total_batches: int,
    round_index: int,
    global_rounds: int,
):
    return tqdm(
        total=total_batches,
        desc="Training",
        unit="batch",
        postfix=f"round {round_index}/{global_rounds}",
        dynamic_ncols=True,
        miniters=1,
        leave=False,
    )


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def _temporary_artifact_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp")


def _atomic_write_json(path: Path, value) -> None:
    temporary = _temporary_artifact_path(path)
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(value),
            handle,
            ensure_ascii=False,
            indent=2,
        )
        handle.flush()
    temporary.replace(path)


def _atomic_write_jsonl(path: Path, records: list[dict]) -> None:
    temporary = _temporary_artifact_path(path)
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    _json_safe(record),
                    ensure_ascii=False,
                )
                + "\n"
            )
        handle.flush()
    temporary.replace(path)


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = _temporary_artifact_path(path)
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_torch_save(path: Path, payload: dict) -> None:
    temporary = _temporary_artifact_path(path)
    torch.save(payload, temporary)
    temporary.replace(path)


@dataclass
class LocalClientResult:
    state: dict[str, torch.Tensor]
    loss: float
    weight: int
    telemetry: dict[str, float]
    decision: DefenseDecision | None = None
    stopped_early: bool = False
    defense_windows: int = 0


@dataclass
class TorchRNGSnapshot:
    cpu: torch.Tensor
    cuda: list[torch.Tensor]


def _capture_torch_rng() -> TorchRNGSnapshot:
    return TorchRNGSnapshot(
        cpu=torch.get_rng_state().clone(),
        cuda=(
            [state.clone() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        ),
    )


def _restore_torch_rng(snapshot: TorchRNGSnapshot) -> None:
    torch.set_rng_state(snapshot.cpu)
    if torch.cuda.is_available() and snapshot.cuda:
        if len(snapshot.cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(snapshot.cuda)
        else:
            torch.cuda.set_rng_state(snapshot.cuda[0])


@dataclass
class PipelineMicroBatch:
    client_id: int
    microbatch_index: int
    batch: dict[str, torch.Tensor]
    remote_hidden: torch.Tensor
    mask: torch.Tensor | None
    client_forward_rng: TorchRNGSnapshot | None
    example_count: int
    server_hidden: torch.Tensor | None = None
    remote_server_hidden: torch.Tensor | None = None
    split_gradient: torch.Tensor | None = None
    loss_value: float = float("nan")


@dataclass
class ParallelClientContext:
    client_id: int
    round_index: int
    phase: TrainingPhase
    cluster: ClientCluster
    base_state: dict[str, torch.Tensor]
    state: dict[str, torch.Tensor]
    client_indices: list[int]
    batch_iterator: Iterator
    total_batches_expected: int
    telemetry: WindowTelemetry | None
    pre_model_attack_is_malicious: bool
    client_optimizer_state: dict | None = None
    processed_batches: int = 0
    processed_examples: int = 0
    weighted_loss_sum: float = 0.0
    defense_windows: int = 0
    stopped_early: bool = False
    exhausted: bool = False
    last_window_features: dict[str, float] = field(default_factory=dict)
    last_decision: DefenseDecision | None = None
    result: LocalClientResult | None = None


class SplitFedTrainer:
    def _step_shared_server(self, client_id: int, examples: int, optimizer) -> None:
        gate = getattr(self, "server_gradient_gate", None)
        if gate is not None:
            gate.capture(client_id, examples)
        else:
            _optimizer_step(optimizer, list(self.server.parameters()), self.config)

    def __init__(
        self,
        config: ExperimentConfig,
        tokenized_dataset,
        partitions,
        collator,
        tokenizer=None,
        raw_dataset=None,
    ):
        self.config = config
        self.dataset = tokenized_dataset
        self.partitions = partitions
        self.collator = collator
        self.tokenizer = tokenizer

        set_seed(config.experiment.seed)
        self.runtime = Runtime(config)
        print(self.runtime.describe())

        self.attack_controller = AttackController(config, tokenizer)
        if self.attack_controller.enabled:
            print("Malicious client assignments:")
            print(
                json.dumps(
                    self.attack_controller.assignment_summary(),
                    indent=2,
                )
            )

        self.client, self.server = build_split_models(
            config,
            self.runtime.device,
        )
        configure_trainability(self.client, self.server, config)

        self.client_gradient_gate = None
        self.deferred_client_optimizer = (
            _make_optimizer(self.client.parameters(), self.config)
            if config.defense.phase_mode == "deferred_round"
            else None
        )

        client_total, client_trainable = count_parameters(self.client)
        server_total, server_trainable = count_parameters(self.server)
        print(
            f"Client params: total={client_total:,}, "
            f"trainable={client_trainable:,}"
        )
        print(
            f"Server params: total={server_total:,}, "
            f"trainable={server_trainable:,}"
        )

        self.global_state = get_adaptable_state(
            self.client,
            self.server,
            config,
        )
        checkpoint = self._read_defense_checkpoint()
        if checkpoint is not None and config.defense.load_model_state:
            self._restore_adaptable_state(checkpoint)
        self.defense_controller = HierarchicalDefenseController(
            config,
            self.global_state,
        )
        self.paper_baseline = (
            PaperBaseline(config.defense.method, config.defense.paper, config.experiment.seed)
            if config.defense.enabled and config.defense.method != "hierarchical"
            else None
        )
        if checkpoint is not None and self.paper_baseline is not None:
            saved_defense = checkpoint.get("config", {}).get("defense", {})
            if config.defense.strict_checkpoint and saved_defense.get("paper") != config.to_dict()["defense"]["paper"]:
                raise ValueError("Paper baseline resume requires the same baseline parameters.")
            if config.defense.strict_checkpoint and checkpoint.get("config", {}).get("federation", {}).get("num_clients") != config.federation.num_clients:
                raise ValueError("Paper baseline resume requires the same client population.")
            baseline_state = checkpoint.get("paper_baseline_state")
            if baseline_state is None:
                raise ValueError("The requested checkpoint has no paper_baseline_state.")
            self.paper_baseline.load_state_dict(baseline_state)
        elif checkpoint is not None:
            defense_state = checkpoint.get("defense_state")
            if defense_state is None:
                raise ValueError(
                    "The requested checkpoint has no defense_state."
                )
            self.defense_controller.load_state_dict(
                defense_state,
                mode=config.defense.checkpoint_mode,
                strict=config.defense.strict_checkpoint,
            )
        if self.defense_controller.enabled:
            suffix = (
                f"; loaded {config.defense.checkpoint_mode} from "
                f"{config.defense.checkpoint_path}"
                if checkpoint is not None
                else ""
            )
            print(f"Hierarchical transactional defense: enabled{suffix}")
            if config.defense.server_update_mode == "online":
                print("WARNING: online server updates are NOT rolled back when defense rejects a client.")
            else:
                print("Server admission: gated_round (one admitted aggregate optimizer step per round).")
        if self.paper_baseline is not None:
            print(f"Paper baseline: {config.defense.method}; client adapter aggregation"
                  + (" and preflight smashed-data gate" if config.defense.method == "smash_dnc" else ""))
        self.communication = CommunicationMeter(config)
        self.phase_controller = PhaseController(config.phase_switch)
        self.history: list[dict] = []
        self.attack_trace: list[dict] = []
        self.client_update_trace: list[dict] = []
        self.pipeline_trace: list[dict] = []
        self._round_rng = np.random.default_rng(config.experiment.seed)
        if (
            checkpoint is not None
            and config.defense.checkpoint_mode == "resume"
        ):
            self._restore_trainer_state(checkpoint)
            print(
                f"Resume state restored after {len(self.history)} completed "
                f"round(s); target={config.training.global_rounds}."
            )
        self.benchmark = None
        if config.benchmark.enabled:
            from src.splitfed.training.benchmark import SFTBenchmark
            self.benchmark = SFTBenchmark(self, raw_dataset)

    def _read_defense_checkpoint(self) -> dict | None:
        path_value = self.config.defense.checkpoint_path
        if not self.config.defense.enabled or not path_value:
            return None
        path = Path(path_value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"Defense checkpoint does not exist: {path}"
            )
        try:
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")
        if not isinstance(checkpoint, dict):
            raise ValueError(
                f"Defense checkpoint must contain a dictionary: {path}"
            )
        return checkpoint

    def _restore_adaptable_state(self, checkpoint: dict) -> None:
        saved = checkpoint.get("adaptable_state")
        if not isinstance(saved, dict):
            raise ValueError(
                "The requested checkpoint has no adaptable_state."
            )
        expected_keys = set(self.global_state)
        saved_keys = set(saved)
        strict = self.config.defense.strict_checkpoint
        if strict and saved_keys != expected_keys:
            missing = sorted(expected_keys - saved_keys)
            unexpected = sorted(saved_keys - expected_keys)
            raise ValueError(
                "Checkpoint model state is incompatible. "
                f"Missing keys={missing[:5]}, unexpected keys={unexpected[:5]}."
            )
        restored = {
            key: value.detach().cpu().clone()
            for key, value in self.global_state.items()
        }
        for key in expected_keys & saved_keys:
            value = saved[key]
            if tuple(value.shape) != tuple(restored[key].shape):
                if strict:
                    raise ValueError(
                        f"Checkpoint tensor shape mismatch for {key}: "
                        f"{tuple(value.shape)} != {tuple(restored[key].shape)}."
                    )
                continue
            restored[key] = value.detach().cpu().clone()
        self.global_state = restored
        load_adaptable_state(self.client, self.server, self.global_state)

    def _restore_trainer_state(self, checkpoint: dict) -> None:
        self.attack_controller.load_state_dict(
            checkpoint.get("attack_state")
        )
        if (
            self.config.defense.strict_checkpoint
            and int(checkpoint.get("checkpoint_schema_version", 1)) != 4
        ):
            raise ValueError(
                "Full resume requires checkpoint schema version 4, including "
                "the U-shape shared-server stream and trainer state. Use "
                "strict_checkpoint=false only "
                "for best-effort migration of an older checkpoint."
            )
        saved_training = checkpoint.get("config", {}).get("training", {})
        saved_model = checkpoint.get("config", {}).get("model", {})
        if self.config.defense.strict_checkpoint:
            saved_defense = checkpoint.get("config", {}).get("defense", {})
            if (
                self.config.defense.enabled
                and self.config.defense.method == "hierarchical"
                and saved_defense.get("server_update_mode", "online")
                != self.config.defense.server_update_mode
            ):
                raise ValueError(
                    "Resume checkpoint uses a different server_update_mode. Old checkpoints "
                    "use online updates; use a clean restart for gated_round, or explicitly "
                    "set strict_checkpoint=false for an intentional (not clean) migration."
                )
            if saved_model.get("split_mode") != self.config.model.split_mode:
                raise ValueError(
                    "Resume checkpoint uses a legacy/non-U-shaped model split. "
                    "Set strict_checkpoint=false only for intentional migration."
                )
            if self.config.model.name in {"BERT", "GPT2"} and (
                int(saved_model.get("cut_layer", -1))
                != self.config.model.cut_layer
                or int(saved_model.get("tail_layers", -1))
                != self.config.model.tail_layers
            ):
                raise ValueError(
                    "Resume checkpoint uses different U-shape cut layers."
                )
            saved_scheduler = saved_training.get("microbatch_scheduler")
            saved_depth = saved_training.get("pipeline_depth")
            if saved_scheduler != self.config.training.microbatch_scheduler:
                raise ValueError(
                    "Resume checkpoint uses a different or legacy micro-batch "
                    "scheduler. Set strict_checkpoint=false only when the "
                    "schedule change is intentional."
                )
            if (
                saved_scheduler == "parallel_1f1b"
                and int(saved_depth or 0)
                != self.config.training.pipeline_depth
            ):
                raise ValueError(
                    "Resume checkpoint pipeline_depth differs from the "
                    "current configuration."
                )
        self.history = list(checkpoint.get("history", []))
        trainer_state = checkpoint.get("trainer_state", {})
        if self.config.defense.strict_checkpoint and not trainer_state:
            raise ValueError(
                "Full resume checkpoint has no trainer_state."
            )
        self.attack_trace = list(trainer_state.get("attack_trace", []))
        self.client_update_trace = list(
            trainer_state.get("client_update_trace", [])
        )
        self.pipeline_trace = list(
            trainer_state.get("pipeline_trace", [])
        )
        communication = trainer_state.get("communication", {})
        for field_name in (
            "forward_bytes",
            "backward_bytes",
            "label_bytes",
            "model_sync_bytes",
            "defense_metadata_bytes",
        ):
            if field_name in communication:
                setattr(
                    self.communication,
                    field_name,
                    int(communication[field_name]),
                )
        phase_state = trainer_state.get("phase_controller", {})
        if phase_state:
            self.phase_controller.current_phase = str(
                phase_state.get(
                    "current_phase", self.phase_controller.current_phase
                )
            )
            self.phase_controller._switched = bool(
                phase_state.get("switched", False)
            )
        if "round_rng_state" in trainer_state:
            self._round_rng.bit_generator.state = trainer_state[
                "round_rng_state"
            ]
        elif self.history:
            for _ in self.history:
                self._round_rng.permutation(
                    self.config.federation.num_clients
                )
        if "python_rng_state" in trainer_state:
            random.setstate(trainer_state["python_rng_state"])
        if "numpy_rng_state" in trainer_state:
            np.random.set_state(trainer_state["numpy_rng_state"])
        if "torch_rng_state" in trainer_state:
            torch.set_rng_state(trainer_state["torch_rng_state"])
        cuda_states = trainer_state.get("cuda_rng_state", [])
        if torch.cuda.is_available() and cuda_states:
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
            elif self.runtime.device.type == "cuda":
                torch.cuda.set_rng_state(
                    cuda_states[0],
                    device=self.runtime.device,
                )

    def on_phase_change(self, event: PhaseChange) -> None:
        """
        Legacy phase-label extension hook.

        The hierarchical defense has its own real D/F execution paths and does
        not call this hook.
        """
        print(
            f"Phase transition: {event.previous_phase} -> {event.next_phase}; "
            f"round={event.round_index}, reason={event.reason}. "
            "Legacy phase hook only."
        )

    def _train_one_virtual_client(
        self,
        client_id: int,
        round_index: int,
        phase: TrainingPhase = TrainingPhase.FULL,
        base_state: dict[str, torch.Tensor] | None = None,
        anchor_dataset=None,
        trusted_anchor_loss: float = 0.0,
        evaluate_anchor: bool = False,
        shared_server_optimizer=None,
        progress=None,
    ) -> LocalClientResult:
        local_base = base_state or self.global_state
        load_client_adaptable_state(self.client, local_base)
        configure_trainability(
            self.client,
            self.server,
            self.config,
        )
        if phase == TrainingPhase.DETECTION:
            for parameter in self.client.parameters():
                parameter.requires_grad = False
        self.client.train()
        self.server.train()

        client_parameters = list(self.client.parameters())
        client_optimizer = _make_optimizer(
            client_parameters,
            self.config,
        )
        def new_telemetry() -> WindowTelemetry:
            return WindowTelemetry(
                phase=phase.value,
                sketch_dim=self.config.defense.features.sketch_dim,
                sparsity_epsilon=(
                    self.config.defense.features.sparsity_epsilon
                ),
            )

        telemetry = (
            new_telemetry() if self.defense_controller.enabled else None
        )

        client_indices = self.partitions[client_id]
        loader = DataLoader(
            Subset(self.dataset["train"], client_indices),
            batch_size=self.config.training.batch_size,
            shuffle=True,
            collate_fn=self.collator,
            drop_last=False,
        )
        total_batches_expected = len(loader) * self.config.training.local_epochs

        processed_batches = 0
        processed_examples = 0
        weighted_loss_sum = 0.0
        full_phase = phase == TrainingPhase.FULL
        wire_bytes = (
            self.config.communication.wire_bytes_per_element
        )
        streaming = self.config.defense.streaming
        streaming_enabled = bool(
            self.defense_controller.enabled and streaming.enabled
        )
        last_window_features: dict[str, float] = {}
        last_decision: DefenseDecision | None = None
        defense_windows = 0
        stopped_early = False
        active_group = self.attack_controller.group_for_client(client_id)
        attack_active = bool(
            active_group is not None
            and self.attack_controller.group_is_active(active_group, round_index)
        )
        pre_model_attack_is_malicious = bool(
            attack_active
            and active_group is not None
            and active_group.config.attack_type != "model_poisoning"
        )

        def finalize_streaming_window() -> bool:
            nonlocal telemetry
            nonlocal last_window_features
            nonlocal last_decision
            nonlocal defense_windows
            if telemetry is None or not telemetry.losses:
                return False
            defense_windows += 1
            evaluation_state = get_adaptable_state(
                self.client,
                self.server,
                self.config,
            )
            window_state = replace_state_part(
                local_base,
                evaluation_state,
                "client",
            )
            if phase == TrainingPhase.DETECTION:
                window_state = server_only_state(window_state, local_base)
            window_features = telemetry.as_features()
            window_features.update(
                {
                    "stream_window_index": float(defense_windows),
                    "stream_end_batch": float(processed_batches),
                }
            )
            if self.config.defense.features.include_parameters:
                sketch_scalars = self.config.defense.features.sketch_dim + 10
                self.communication.add_defense_metadata(sketch_scalars)
                window_features["window_parameter_sketch_bytes_log"] = (
                    math.log1p(sketch_scalars * wire_bytes)
                )

            shadow_anchor_loss = trusted_anchor_loss
            should_evaluate_window = bool(
                evaluate_anchor
                and anchor_dataset is not None
                and defense_windows % streaming.anchor_every_windows == 0
            )
            if should_evaluate_window:
                shadow_anchor_loss = self._evaluate_state(
                    evaluation_state,
                    anchor_dataset,
                )["val_loss"]
                self.client.train()
                self.server.train()

            observed_decision = self.defense_controller.observe_client(
                client_id=client_id,
                update_state=window_state,
                base_state=local_base,
                telemetry_features=window_features,
                phase=phase,
                anchor_loss=shadow_anchor_loss,
                trusted_anchor_loss=trusted_anchor_loss,
                is_malicious=pre_model_attack_is_malicious,
                round_index=round_index,
            )
            last_decision = _round_admission_decision(last_decision, observed_decision)
            last_window_features = window_features
            telemetry = new_telemetry()
            return bool(
                streaming.early_stop_on_containment
                and last_decision.action
                in {
                    RiskAction.AUDIT,
                    RiskAction.QUARANTINE,
                    RiskAction.RESET,
                }
            )

        for batch in _local_epoch_batches(
            loader,
            self.config.training.local_epochs,
        ):
            batch_example_count = int(batch["input_ids"].size(0))
            processed_batches += 1
            processed_examples += batch_example_count
            batch = self.attack_controller.poison_batch(
                client_id,
                batch,
                round_index,
            )
            batch = move_batch(batch, self.runtime.device)
            _optimizer_zero(client_optimizer)
            _optimizer_zero(shared_server_optimizer)

            with torch.autocast(
                device_type=self.runtime.device.type,
                dtype=self.runtime.amp_dtype,
                enabled=self.runtime.amp_enabled,
            ):
                if full_phase:
                    output = client_forward(
                        self.client,
                        batch,
                        self.config.model.name,
                    )
                else:
                    with torch.no_grad():
                        output = client_forward(
                            self.client,
                            batch,
                            self.config.model.name,
                        )
                if isinstance(output, tuple):
                    local_hidden, mask = output
                else:
                    local_hidden = output
                    mask = batch.get("attention_mask")

            if telemetry is not None:
                telemetry.observe_activation(
                    local_hidden,
                    wire_bytes,
                )
            remote_hidden = local_hidden.detach().requires_grad_(full_phase)

            with torch.autocast(
                device_type=self.runtime.device.type,
                dtype=self.runtime.amp_dtype,
                enabled=self.runtime.amp_enabled,
            ):
                server_hidden = server_forward(
                    self.server,
                    remote_hidden,
                    mask,
                )
                remote_server_hidden = (
                    server_hidden.detach().requires_grad_(True)
                )
                logits = client_tail_forward(
                    self.client,
                    remote_server_hidden,
                    mask,
                    batch,
                    self.config.model.name,
                )
                loss = compute_loss(
                    logits,
                    batch,
                    self.config.model.name,
                )

            loss.backward()
            if remote_server_hidden.grad is None:
                raise RuntimeError(
                    "Client tail produced no gradient for the server output."
                )
            server_hidden.backward(remote_server_hidden.grad.detach())
            split_gradient = remote_hidden.grad
            if full_phase and split_gradient is None:
                raise RuntimeError(
                    "Server middle produced no gradient for the client head."
                )

            self.communication.add_u_shape_exchange(
                remote_hidden,
                remote_server_hidden,
                client_head_backward=full_phase,
            )
            if full_phase and telemetry is not None:
                telemetry.observe_gradient(
                    split_gradient,
                    wire_bytes,
                )

            self._step_shared_server(client_id, batch_example_count, shared_server_optimizer)
            if full_phase:
                if local_hidden.requires_grad:
                    # Adding a condition to check if head gradient is required
                    # because now head contains input embeddings which 
                    # is not LoRA(ed) at the moment
                    local_hidden.backward(split_gradient.detach())

                _optimizer_step(
                    client_optimizer,
                    client_parameters,
                    self.config,
                )

            loss_value = float(loss.item())
            weighted_loss_sum += loss_value * batch_example_count
            if telemetry is not None:
                telemetry.observe_loss(loss_value)
            if progress is not None:
                progress.update(1)

            if (
                streaming_enabled
                and processed_batches % streaming.window_batches == 0
            ):
                containment_requested = finalize_streaming_window()
                if (
                    containment_requested
                    and processed_batches < total_batches_expected
                ):
                    stopped_early = True
                    break

        if streaming_enabled and not stopped_early:
            finalize_streaming_window()

        local_state = replace_state_part(
            local_base,
            get_client_adaptable_state(
                self.client,
                self.config,
            ),
            "client",
        )
        if phase == TrainingPhase.DETECTION:
            local_state = server_only_state(local_state, local_base)
        if streaming_enabled:
            telemetry_features = dict(last_window_features)
        else:
            telemetry_features = (
                telemetry.as_features() if telemetry is not None else {}
            )
        telemetry_features.update(
            {
                "local_batch_count": float(processed_batches),
                "local_example_visits": float(processed_examples),
                "stream_window_count": float(defense_windows),
                "stream_early_stopped": float(stopped_early),
            }
        )
        if (
            telemetry is not None
            and self.config.defense.features.include_parameters
            and not streaming_enabled
        ):
            sketch_scalars = self.config.defense.features.sketch_dim + 10
            self.communication.add_defense_metadata(sketch_scalars)
            sketch_bytes = sketch_scalars * wire_bytes
            telemetry_features["window_parameter_sketch_bytes_log"] = (
                math.log1p(sketch_bytes)
            )
        return LocalClientResult(
            state=local_state,
            loss=weighted_loss_sum / max(processed_examples, 1),
            weight=max(min(len(client_indices), processed_examples), 1),
            telemetry=telemetry_features,
            decision=last_decision,
            stopped_early=stopped_early,
            defense_windows=defense_windows,
        )

    def _new_parallel_telemetry(
        self,
        phase: TrainingPhase,
    ) -> WindowTelemetry:
        return WindowTelemetry(
            phase=phase.value,
            sketch_dim=self.config.defense.features.sketch_dim,
            sparsity_epsilon=(
                self.config.defense.features.sparsity_epsilon
            ),
        )

    def _configure_parallel_context(
        self,
        context: ParallelClientContext,
    ) -> None:
        # One physical client module is reused to simulate virtual clients.
        # Only that client-owned state is switched. The server model remains
        # resident and is updated continuously by the mixed micro-batch stream.
        load_client_adaptable_state(self.client, context.state)
        configure_trainability(
            self.client,
            self.server,
            self.config,
        )
        if (
            context.phase == TrainingPhase.DETECTION
            and self.config.defense.phase_mode != "deferred_round"
        ):
            for parameter in self.client.parameters():
                parameter.requires_grad = False
        self.client.train()
        self.server.train()

    def _make_parallel_context(
        self,
        client_id: int,
        round_index: int,
        trusted_phase: TrainingPhase,
        round_base_state: dict[str, torch.Tensor],
    ) -> ParallelClientContext:
        cluster = self.defense_controller.cluster_for(client_id)
        base_state = self.defense_controller.base_state_for(
            client_id,
            round_base_state,
        )
        # A quarantined client may have its own client-side shadow, but all
        # clients send activations to the same live server in this round.
        base_state = replace_state_part(
            base_state,
            round_base_state,
            "server",
        )
        phase = self.defense_controller.phase_for_client(
            client_id,
            trusted_phase,
        )
        client_indices = self.partitions[client_id]
        loader = DataLoader(
            Subset(self.dataset["train"], client_indices),
            batch_size=self.config.training.batch_size,
            shuffle=True,
            collate_fn=self.collator,
            drop_last=False,
        )
        active_group = self.attack_controller.group_for_client(client_id)
        attack_active = bool(
            active_group is not None
            and self.attack_controller.group_is_active(
                active_group,
                round_index=round_index,
            )
        )
        pre_model_attack_is_malicious = bool(
            attack_active
            and active_group is not None
            and active_group.config.attack_type != "model_poisoning"
        )
        telemetry = (
            self._new_parallel_telemetry(phase)
            if self.defense_controller.enabled
            else None
        )
        return ParallelClientContext(
            client_id=client_id,
            round_index=round_index,
            phase=phase,
            cluster=cluster,
            base_state=base_state,
            state=base_state,
            client_indices=client_indices,
            batch_iterator=iter(
                _local_epoch_batches(
                    loader,
                    self.config.training.local_epochs,
                )
            ),
            total_batches_expected=(
                len(loader) * self.config.training.local_epochs
            ),
            telemetry=telemetry,
            pre_model_attack_is_malicious=(
                pre_model_attack_is_malicious
            ),
        )

    def _issue_parallel_forward(
        self,
        context: ParallelClientContext,
        anchor_dataset,
        trusted_anchor_loss: float,
        evaluate_anchor: bool,
    ) -> tuple[int, PipelineMicroBatch] | None:
        if context.exhausted or context.stopped_early:
            return None
        try:
            batch = next(context.batch_iterator)
        except StopIteration:
            context.exhausted = True
            self._finish_parallel_context(
                context,
                anchor_dataset,
                trusted_anchor_loss,
                evaluate_anchor,
            )
            return None

        example_count = int(batch["input_ids"].size(0))
        context.processed_batches += 1
        context.processed_examples += example_count
        batch = self.attack_controller.poison_batch(
            context.client_id,
            batch,
            context.round_index,
        )
        batch = move_batch(batch, self.runtime.device)
        self._configure_parallel_context(context)
        forward_rng = (
            _capture_torch_rng()
            if context.phase == TrainingPhase.FULL
            else None
        )
        with torch.no_grad(), torch.autocast(
            device_type=self.runtime.device.type,
            dtype=self.runtime.amp_dtype,
            enabled=self.runtime.amp_enabled,
        ):
            output = client_forward(
                self.client,
                batch,
                self.config.model.name,
            )
        if isinstance(output, tuple):
            local_hidden, mask = output
        else:
            local_hidden = output
            mask = batch.get("attention_mask")
        if context.telemetry is not None:
            context.telemetry.observe_activation(
                local_hidden,
                self.config.communication.wire_bytes_per_element,
            )
        remote_hidden = local_hidden.detach().requires_grad_(
            context.phase == TrainingPhase.FULL
        )
        microbatch_index = context.processed_batches
        return microbatch_index, PipelineMicroBatch(
            client_id=context.client_id,
            microbatch_index=microbatch_index,
            batch=batch,
            remote_hidden=remote_hidden,
            mask=mask,
            client_forward_rng=forward_rng,
            example_count=example_count,
        )

    def _parallel_server_forward(
        self,
        context: ParallelClientContext,
        item: ScheduledMicroBatch,
        shared_server_optimizer,
    ) -> None:
        packet = item.payload
        if not isinstance(packet, PipelineMicroBatch):
            raise TypeError("Invalid pipeline micro-batch payload.")
        self._configure_parallel_context(context)
        _optimizer_zero(shared_server_optimizer)
        with torch.autocast(
            device_type=self.runtime.device.type,
            dtype=self.runtime.amp_dtype,
            enabled=self.runtime.amp_enabled,
        ):
            packet.server_hidden = server_forward(
                self.server,
                packet.remote_hidden,
                packet.mask,
            )
        packet.remote_server_hidden = (
            packet.server_hidden.detach().requires_grad_(True)
        )
        self.communication.add_u_shape_exchange(
            packet.remote_hidden,
            packet.remote_server_hidden,
            client_head_backward=context.phase == TrainingPhase.FULL,
        )

    def _complete_u_shape_backward(
        self,
        context: ParallelClientContext,
        packet: PipelineMicroBatch,
        shared_server_optimizer,
    ) -> None:
        if (
            packet.server_hidden is None
            or packet.remote_server_hidden is None
        ):
            raise RuntimeError(
                "U-shape micro-batch is missing the server forward state."
            )
        client_parameters = list(self.client.parameters())
        client_gate = getattr(self, "client_gradient_gate", None)

        if self.config.defense.phase_mode == "deferred_round":
            if client_gate is None:
                raise RuntimeError("Missing client gradient gate in deferred_round")
            client_optimizer = None
            self.client.zero_grad(set_to_none=True)
        else:
            client_optimizer = _optimizer_from_state(
                client_parameters,
                self.config,
                context.client_optimizer_state,
            )
            _optimizer_zero(client_optimizer)
        with torch.autocast(
            device_type=self.runtime.device.type,
            dtype=self.runtime.amp_dtype,
            enabled=self.runtime.amp_enabled,
        ):
            logits = client_tail_forward(
                self.client,
                packet.remote_server_hidden,
                packet.mask,
                packet.batch,
                self.config.model.name,
            )
            loss = compute_loss(
                logits,
                packet.batch,
                self.config.model.name,
            )
        loss.backward()
        tail_gradient = packet.remote_server_hidden.grad
        if tail_gradient is None:
            raise RuntimeError(
                "Client tail produced no gradient for the server output."
            )
        packet.server_hidden.backward(tail_gradient.detach())

        if context.phase == TrainingPhase.FULL:
            if (
                packet.remote_hidden.grad is None
                or packet.client_forward_rng is None
            ):
                raise RuntimeError(
                    "Full-phase U-shape batch has no head gradient/RNG."
                )
            packet.split_gradient = (
                packet.remote_hidden.grad.detach().clone()
            )
            if context.telemetry is not None:
                context.telemetry.observe_gradient(
                    packet.split_gradient,
                    self.config.communication.wire_bytes_per_element,
                )

            current_rng = _capture_torch_rng()
            try:
                _restore_torch_rng(packet.client_forward_rng)
                with torch.autocast(
                    device_type=self.runtime.device.type,
                    dtype=self.runtime.amp_dtype,
                    enabled=self.runtime.amp_enabled,
                ):
                    output = client_forward(
                        self.client,
                        packet.batch,
                        self.config.model.name,
                    )
            finally:
                _restore_torch_rng(current_rng)
            local_hidden = output[0] if isinstance(output, tuple) else output

            if local_hidden.requires_grad:
                # Adding a condition to check if head gradient is required
                # because now head contains input embeddings which 
                # is not LoRA(ed) at the moment
                local_hidden.backward(packet.split_gradient)

        self._step_shared_server(context.client_id, packet.example_count, shared_server_optimizer)
        if client_gate is not None:
            client_gate.capture(context.client_id, packet.example_count)
        else:        
            _optimizer_step(
                client_optimizer,
                client_parameters,
                self.config,
            )
            context.client_optimizer_state = _optimizer_state_to_cpu(
                client_optimizer
            )
            context.state = replace_state_part(
                context.state,
                get_client_adaptable_state(
                    self.client,
                    self.config,
                ),
                "client",
            )
        packet.loss_value = float(loss.item())
        context.weighted_loss_sum += (
            packet.loss_value * packet.example_count
        )
        if context.telemetry is not None:
            context.telemetry.observe_loss(packet.loss_value)
        packet.remote_hidden = torch.empty(0)
        packet.server_hidden = None
        packet.remote_server_hidden = None

    def _finalize_parallel_window(
        self,
        context: ParallelClientContext,
        anchor_dataset,
        trusted_anchor_loss: float,
        evaluate_anchor: bool,
    ) -> bool:
        telemetry = context.telemetry
        if telemetry is None or not telemetry.losses:
            return False
        context.defense_windows += 1
        evaluation_state = replace_state_part(
            context.state,
            get_server_adaptable_state(
                self.server,
                self.config,
            ),
            "server",
        )
        window_state = context.state
        if context.phase == TrainingPhase.DETECTION:
            window_state = server_only_state(
                window_state,
                context.base_state,
            )
        window_features = telemetry.as_features()
        window_features.update(
            {
                "stream_window_index": float(context.defense_windows),
                "stream_end_batch": float(context.processed_batches),
            }
        )
        if self.config.defense.features.include_parameters:
            sketch_scalars = self.config.defense.features.sketch_dim + 10
            self.communication.add_defense_metadata(sketch_scalars)
            window_features["window_parameter_sketch_bytes_log"] = (
                math.log1p(
                    sketch_scalars
                    * self.config.communication.wire_bytes_per_element
                )
            )
        shadow_anchor_loss = trusted_anchor_loss
        streaming = self.config.defense.streaming
        should_evaluate_window = bool(
            evaluate_anchor
            and anchor_dataset is not None
            and context.defense_windows % streaming.anchor_every_windows == 0
        )
        if should_evaluate_window:
            shadow_anchor_loss = self._evaluate_state(
                evaluation_state,
                anchor_dataset,
            )["val_loss"]
        observed_decision = self.defense_controller.observe_client(
            client_id=context.client_id,
            update_state=window_state,
            base_state=context.base_state,
            telemetry_features=window_features,
            phase=context.phase,
            anchor_loss=shadow_anchor_loss,
            trusted_anchor_loss=trusted_anchor_loss,
            is_malicious=context.pre_model_attack_is_malicious,
            round_index=context.round_index,
        )
        context.last_decision = _round_admission_decision(
            context.last_decision, observed_decision,
            started_in_quarantine=context.cluster == ClientCluster.QUARANTINE,
        )
        context.last_window_features = window_features
        context.telemetry = self._new_parallel_telemetry(context.phase)
        return bool(
            streaming.early_stop_on_containment
            and context.last_decision.action
            in {
                RiskAction.AUDIT,
                RiskAction.QUARANTINE,
                RiskAction.RESET,
            }
        )

    def _finish_parallel_context(
        self,
        context: ParallelClientContext,
        anchor_dataset,
        trusted_anchor_loss: float,
        evaluate_anchor: bool,
    ) -> LocalClientResult:
        if context.result is not None:
            return context.result
        streaming_enabled = bool(
            self.defense_controller.enabled
            and self.config.defense.streaming.enabled
        )
        if streaming_enabled and not context.stopped_early:
            self._finalize_parallel_window(
                context,
                anchor_dataset,
                trusted_anchor_loss,
                evaluate_anchor,
            )
        local_state = context.state
        if context.phase == TrainingPhase.DETECTION:
            local_state = server_only_state(
                local_state,
                context.base_state,
            )
        if streaming_enabled:
            telemetry_features = dict(context.last_window_features)
        else:
            telemetry_features = (
                context.telemetry.as_features()
                if context.telemetry is not None
                else {}
            )
        telemetry_features.update(
            {
                "local_batch_count": float(context.processed_batches),
                "local_example_visits": float(context.processed_examples),
                "stream_window_count": float(context.defense_windows),
                "stream_early_stopped": float(context.stopped_early),
            }
        )
        if (
            context.telemetry is not None
            and self.config.defense.features.include_parameters
            and not streaming_enabled
        ):
            sketch_scalars = self.config.defense.features.sketch_dim + 10
            self.communication.add_defense_metadata(sketch_scalars)
            telemetry_features["window_parameter_sketch_bytes_log"] = (
                math.log1p(
                    sketch_scalars
                    * self.config.communication.wire_bytes_per_element
                )
            )
        context.result = LocalClientResult(
            state=local_state,
            loss=(
                context.weighted_loss_sum
                / max(context.processed_examples, 1)
            ),
            weight=max(
                min(
                    len(context.client_indices),
                    context.processed_examples,
                ),
                1,
            ),
            telemetry=telemetry_features,
            decision=context.last_decision,
            stopped_early=context.stopped_early,
            defense_windows=context.defense_windows,
        )
        return context.result

    def _complete_parallel_microbatch(
        self,
        context: ParallelClientContext,
        item: ScheduledMicroBatch,
        anchor_dataset,
        trusted_anchor_loss: float,
        evaluate_anchor: bool,
        progress,
        shared_server_optimizer,
    ) -> bool:
        packet = item.payload
        if not isinstance(packet, PipelineMicroBatch):
            raise TypeError("Invalid pipeline micro-batch payload.")
        self._complete_u_shape_backward(
            context,
            packet,
            shared_server_optimizer,
        )
        progress.update(1)
        streaming_enabled = bool(
            self.defense_controller.enabled
            and self.config.defense.streaming.enabled
        )
        if (
            streaming_enabled
            and context.processed_batches
            % self.config.defense.streaming.window_batches
            == 0
        ):
            containment_requested = self._finalize_parallel_window(
                context,
                anchor_dataset,
                trusted_anchor_loss,
                evaluate_anchor,
            )
            if (
                containment_requested
                and context.processed_batches
                < context.total_batches_expected
            ):
                context.stopped_early = True
                self._finish_parallel_context(
                    context,
                    anchor_dataset,
                    trusted_anchor_loss,
                    evaluate_anchor,
                )
                return False
        return True

    def _train_round_parallel_1f1b(
        self,
        round_index: int,
        round_clients: list[int],
        trusted_phase: TrainingPhase,
        round_base_state: dict[str, torch.Tensor],
        anchor_dataset,
        trusted_anchor_loss: float,
        evaluate_anchor: bool,
        shared_server_optimizer,
    ) -> tuple[
        dict[int, LocalClientResult],
        list[ClientUpdate],
        dict[int, dict[str, torch.Tensor]],
        dict[str, float | str],
    ]:
        contexts = {
            client_id: self._make_parallel_context(
                client_id,
                round_index,
                trusted_phase,
                round_base_state,
            )
            for client_id in round_clients
        }
        total_microbatches = sum(
            context.total_batches_expected for context in contexts.values()
        )
        progress = _round_training_progress(
            total_microbatches,
            round_index,
            self.config.training.global_rounds,
        )
        scheduler = OneForwardOneBackwardScheduler(
            round_clients,
            pipeline_depth=self.config.training.pipeline_depth,
        )
        try:
            scheduler.run(
                issue_forward=lambda client_id: self._issue_parallel_forward(
                    contexts[client_id],
                    anchor_dataset,
                    trusted_anchor_loss,
                    evaluate_anchor,
                ),
                server_forward=lambda item: (
                    self._parallel_server_forward(
                        contexts[item.client_id],
                        item,
                        shared_server_optimizer,
                    )
                ),
                client_backward=lambda item: (
                    self._complete_parallel_microbatch(
                        contexts[item.client_id],
                        item,
                        anchor_dataset,
                        trusted_anchor_loss,
                        evaluate_anchor,
                        progress,
                        shared_server_optimizer,
                    )
                ),
            )
        finally:
            progress.close()

        for trace_row in scheduler.trace:
            context = contexts[int(trace_row["client_id"])]
            self.pipeline_trace.append(
                {
                    "round": round_index,
                    **trace_row,
                    "phase": context.phase.value,
                }
            )
        local_results: dict[int, LocalClientResult] = {}
        updates: list[ClientUpdate] = []
        client_base_states = {
            client_id: context.base_state
            for client_id, context in contexts.items()
        }
        for client_id in round_clients:
            context = contexts[client_id]
            result = self._finish_parallel_context(
                context,
                anchor_dataset,
                trusted_anchor_loss,
                evaluate_anchor,
            )
            local_results[client_id] = result
            update = self.attack_controller.make_client_update(
                client_id,
                result.state,
                result.loss,
                result.weight,
                round_index,
                context.base_state,
            )
            update.training_phase = context.phase.value
            update.defense_cluster = context.cluster.value
            update.behavior_features = result.telemetry
            updates.append(update)
        return (
            local_results,
            updates,
            client_base_states,
            scheduler.diagnostics(),
        )

    def server_filter_updates(
        self,
        updates: list[ClientUpdate],
        round_index: int,
    ) -> list[ClientUpdate]:
        """Optional application-specific filter after defense routing.

        Ground-truth attack fields are evaluation-only. Custom filters should
        inspect tensors and observable features, never attack labels.
        """
        del round_index
        return updates

    def _evaluate_state(
        self,
        state: dict[str, torch.Tensor],
        dataset,
    ) -> dict:
        previous_state = get_adaptable_state(
            self.client,
            self.server,
            self.config,
        )
        try:
            load_adaptable_state(
                self.client,
                self.server,
                state,
            )
            return evaluate_model(
                self.client,
                self.server,
                dataset,
                self.collator,
                self.config,
                self.runtime,
            )
        finally:
            load_adaptable_state(
                self.client,
                self.server,
                previous_state,
            )

    def _evaluate_benign_reference(
        self,
        updates: list[ClientUpdate],
        validation_dataset,
        attacked_metrics: dict,
        attacked_state: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        if not self.config.attacks.evaluate_benign_reference:
            return {}
        benign_updates = [
            update
            for update in updates
            if (
                not update.is_malicious
                and update.weight > 0
                and update.defense_cluster != ClientCluster.QUARANTINE.value
            )
        ]
        if (
            not any(update.is_malicious for update in updates)
            or not benign_updates
        ):
            return {}

        reference_state = fedavg_states(
            [state_part(update.state, "client") for update in benign_updates],
            [update.weight for update in benign_updates],
        )
        reference_state = replace_state_part(
            attacked_state,
            reference_state,
            "client",
        )
        load_adaptable_state(
            self.client,
            self.server,
            reference_state,
        )
        reference = evaluate_model(
            self.client,
            self.server,
            validation_dataset,
            self.collator,
            self.config,
            self.runtime,
        )
        load_adaptable_state(
            self.client,
            self.server,
            attacked_state,
        )

        output = {
            "benign_reference_val_loss": reference["val_loss"],
            "attack_impact_val_loss_increase": (
                attacked_metrics["val_loss"] - reference["val_loss"]
            ),
        }
        reference_metric_name = str(reference["metric_name"])
        output[f"benign_reference_{reference_metric_name}"] = reference[
            "metric"
        ]
        if "accuracy" in reference_metric_name:
            output["attack_impact_accuracy_drop"] = (
                reference["metric"] - attacked_metrics["metric"]
            )
        if "perplexity" in reference:
            reference_perplexity = reference["perplexity"]
            output["benign_reference_perplexity"] = (
                reference_perplexity
            )
            output["attack_impact_perplexity_ratio"] = (
                attacked_metrics["perplexity"]
                / max(reference_perplexity, 1e-12)
            )
        return output

    def _attack_succeeded(self, row: dict) -> bool:
        success = self.config.attacks.success
        return bool(
            row.get("attack_impact_accuracy_drop", float("-inf"))
            >= success.accuracy_drop_threshold
            or row.get("attack_impact_perplexity_ratio", float("-inf"))
            >= success.perplexity_ratio_threshold
            or row.get("backdoor_asr", float("-inf"))
            >= success.backdoor_asr_threshold
        )

    def _smash_preflight(self, client_ids: list[int], round_index: int) -> tuple[list[int], dict[int, float], dict[str, float]]:
        """Shared-server adaptation of Wu et al. V-C: gate before mixed updates.

        Each client sends a bounded probe from its own (possibly poisoned)
        partition. Only mask-pooled head activations reach DnC. A separate attack
        simulator prevents this extra pass changing the training poison stream.
        """
        assert self.paper_baseline is not None
        start = time.perf_counter()
        config = self.config
        probe_attacks = AttackController(config, self.tokenizer)
        rng_snapshot = _capture_torch_rng()
        was_training = self.client.training
        current_client = get_client_adaptable_state(self.client, config)
        features = {}
        visits = 0
        bytes_before = self.communication.forward_bytes
        try:
            load_client_adaptable_state(self.client, self.global_state)
            self.client.eval()
            for client_id in sorted(client_ids):
                partition = self.partitions[client_id]
                sampler = np.random.default_rng(config.experiment.seed + 1009 * round_index + client_id)
                count = min(len(partition), config.defense.paper.smash_samples_per_client)
                if count == 0:
                    raise ValueError("Smash Defense requires nonempty client partitions.")
                indices = sampler.choice(partition, count, replace=False).tolist()
                loader = DataLoader(Subset(self.dataset["train"], indices),
                                    batch_size=config.training.batch_size,
                                    shuffle=False, collate_fn=self.collator)
                representations = []
                for batch in loader:
                    batch = probe_attacks.poison_batch(client_id, batch, round_index)
                    batch = move_batch(batch, self.runtime.device)
                    with torch.no_grad(), torch.autocast(
                        device_type=self.runtime.device.type, dtype=self.runtime.amp_dtype,
                        enabled=self.runtime.amp_enabled,
                    ):
                        output = client_forward(self.client, batch, config.model.name)
                    hidden = output[0] if isinstance(output, tuple) else output
                    self.communication.add_cut_tensor(hidden, backward=False)
                    representations.append(pool_smashed(hidden, batch.get("attention_mask")))
                    visits += len(hidden)
                features[client_id] = torch.cat(representations).mean(dim=0)
        finally:
            load_client_adaptable_state(self.client, current_client)
            self.client.train(was_training)
            _restore_torch_rng(rng_snapshot)
        accepted, scores = self.paper_baseline.select_smashed(features)
        return accepted, scores, {
            "baseline_probe_examples": float(visits),
            "baseline_probe_forward_bytes": float(self.communication.forward_bytes - bytes_before),
            "baseline_probe_time_s": time.perf_counter() - start,
            "baseline_preflight_rejected": float(len(client_ids) - len(accepted)),
        }

    def _record_paper_round(self, updates, round_index, result, probe_scores) -> dict:
        """Evaluation labels are read only AFTER all baseline decisions."""
        paper = self.paper_baseline
        assert paper is not None
        tp = fp = tn = fn = 0
        for update in updates:
            rejected = not update.server_accepted
            malicious = bool(update.is_malicious)
            tp += int(rejected and malicious)
            fp += int(rejected and not malicious)
            tn += int(not rejected and not malicious)
            fn += int(not rejected and malicious)
            paper.trace.append({
                "round": round_index, "client_id": update.client_id,
                "method": paper.method, "accepted": not rejected,
                "is_malicious": malicious,
                "score": result.scores.get(update.client_id),
                "smash_score": probe_scores.get(update.client_id),
                "aggregation_weight": (result.weights.get(update.client_id, 0.0)
                                       if result.weights is not None else None),
                "scope": "preflight_and_client_aggregation" if paper.method == "smash_dnc" else "client_aggregation",
            })
        metrics = {
            "baseline_scope": "preflight_and_client_aggregation" if paper.method == "smash_dnc" else "client_aggregation",
            "baseline_accepted_clients": float(tn + fn),
            "baseline_rejected_clients": float(tp + fp),
            "baseline_malicious_accept_rate": fn / (tp + fn) if tp + fn else float("nan"),
            "baseline_benign_reject_rate": fp / (tn + fp) if tn + fp else float("nan"),
            **{f"baseline_{key}": value for key, value in result.diagnostics.items()},
        }
        # Coordinate aggregation and Krum selection do not define a detector.
        if paper.method in {"feddmc", "dnc", "smash_dnc"}:
            metrics.update({
                "baseline_detection_accuracy": (tp + tn) / max(len(updates), 1),
                "baseline_detection_precision": tp / (tp + fp) if tp + fp else float("nan"),
                "baseline_detection_recall": tp / (tp + fn) if tp + fn else float("nan"),
                "baseline_detection_fpr": fp / (fp + tn) if fp + tn else float("nan"),
                "baseline_detection_fnr": fn / (fn + tp) if fn + tp else float("nan"),
            })
        return metrics

    def run(self) -> pd.DataFrame:
        rng = self._round_rng
        paper = getattr(self, "paper_baseline", None)
        if self.benchmark is not None:
            self.benchmark.start()
        validation_split = "validation" if "validation" in self.dataset else "test"
        validation_size = min(
            len(self.dataset[validation_split]),
            self.config.data.max_val_samples,
        )
        validation_dataset = self.dataset[validation_split].select(
            range(validation_size)
        )
        anchor_size = min(
            validation_size,
            self.config.defense.features.anchor_samples,
        )
        anchor_order = np.random.default_rng(
            self.config.experiment.seed + 7411
        ).permutation(validation_size).tolist()
        deferred = self.config.defense.phase_mode == "deferred_round"

        for round_index in range(
            len(self.history) + 1,
            self.config.training.global_rounds + 1,
        ):
            previous_row = self.history[-1] if self.history else None
            if anchor_size > 0:
                anchor_start = ((round_index - 1) * anchor_size) % validation_size
                anchor_indices = [
                    anchor_order[(anchor_start + offset) % validation_size]
                    for offset in range(anchor_size)
                ]
                anchor_dataset = validation_dataset.select(anchor_indices)
            else:
                anchor_dataset = None
            trusted_phase = self.defense_controller.start_round(
                round_index,
                previous_row,
            )
            round_phase = (
                trusted_phase.value
                if self.defense_controller.enabled
                else self.phase_controller.current_phase
            )
            round_clients = rng.permutation(
                self.config.federation.num_clients
            ).tolist()

            round_base_state = self.global_state
            client_base_states: dict[
                int,
                dict[str, torch.Tensor],
            ] = {}
            local_results: dict[int, LocalClientResult] = {}
            updates: list[ClientUpdate] = []
            local_losses = []
            round_start = time.perf_counter()
            forward_start = self.communication.forward_bytes
            backward_start = self.communication.backward_bytes
            defense_metadata_start = (
                self.communication.defense_metadata_bytes
            )
            contamination_start = (
                self.defense_controller.cumulative_contamination_budget
            )
            baseline_metrics = {}
            probe_scores = {}
            blocked_clients = []
            if paper is not None and paper.method == "smash_dnc":
                selected, probe_scores, baseline_metrics = self._smash_preflight(round_clients, round_index)
                selected_set = set(selected)
                blocked_clients = [i for i in round_clients if i not in selected_set]
                round_clients = [i for i in round_clients if i in selected_set]

            evaluate_anchor = bool(
                self.defense_controller.enabled
                and anchor_dataset is not None
                and (
                    (round_index - 1)
                    % self.config.defense.features.evaluate_anchor_every
                    == 0
                )
            )
            trusted_anchor_loss = float(
                previous_row.get("val_loss", 0.0)
                if previous_row
                else 0.0
            )
            if evaluate_anchor:
                trusted_anchor_loss = self._evaluate_state(
                    round_base_state,
                    anchor_dataset,
                )["val_loss"]

            # One physical server, one optimizer. Hierarchical gated mode keeps
            # this round snapshot fixed until final admission; online mode
            # preserves the original per-microbatch optimizer steps.
            load_server_adaptable_state(self.server, round_base_state)
            configure_trainability(self.client, self.server, self.config)
            self.server.train()
            shared_server_optimizer = _make_optimizer(
                list(self.server.parameters()),
                self.config,
            )
            self.server_gradient_gate = (
                ServerGradientGate(self.server, side="server")
                if self.defense_controller.enabled
                and self.config.defense.server_update_mode == "gated_round"
                else None
            )
            self.client_gradient_gate = (
                ServerGradientGate(self.client, side="client") if deferred else None
            )

            pipeline_metrics: dict[str, float | str]
            if (
                self.config.training.microbatch_scheduler
                == "parallel_1f1b"
            ):
                (
                    local_results,
                    updates,
                    client_base_states,
                    pipeline_metrics,
                ) = self._train_round_parallel_1f1b(
                    round_index,
                    round_clients,
                    trusted_phase,
                    round_base_state,
                    anchor_dataset,
                    trusted_anchor_loss,
                    evaluate_anchor,
                    shared_server_optimizer,
                )
                local_losses = [
                    result.loss for result in local_results.values()
                ]
            else:
                total_batches = sum(
                    math.ceil(
                        len(self.partitions[client_id])
                        / self.config.training.batch_size
                    )
                    * self.config.training.local_epochs
                    for client_id in round_clients
                )
                with _round_training_progress(
                    total_batches,
                    round_index,
                    self.config.training.global_rounds,
                ) as progress:
                    for client_id in round_clients:
                        cluster = self.defense_controller.cluster_for(client_id)
                        base_state = self.defense_controller.base_state_for(
                            client_id,
                            round_base_state,
                        )
                        base_state = replace_state_part(
                            base_state,
                            round_base_state,
                            "server",
                        )
                        client_base_states[client_id] = base_state
                        client_phase = self.defense_controller.phase_for_client(
                            client_id,
                            trusted_phase,
                        )
                        result = self._train_one_virtual_client(
                            client_id,
                            round_index,
                            client_phase,
                            base_state,
                            anchor_dataset=anchor_dataset,
                            trusted_anchor_loss=trusted_anchor_loss,
                            evaluate_anchor=evaluate_anchor,
                            shared_server_optimizer=shared_server_optimizer,
                            progress=progress,
                        )
                        local_results[client_id] = result
                        local_losses.append(result.loss)
                        update = self.attack_controller.make_client_update(
                            client_id,
                            result.state,
                            result.loss,
                            result.weight,
                            round_index,
                            base_state,
                        )
                        update.training_phase = client_phase.value
                        update.defense_cluster = cluster.value
                        update.behavior_features = result.telemetry
                        updates.append(update)
                pipeline_metrics = {
                    "pipeline_schedule": "sequential",
                    "pipeline_microbatch_count": float(
                        sum(
                            result.telemetry["local_batch_count"]
                            for result in local_results.values()
                        )
                    ),
                    "pipeline_max_inflight": 1.0,
                    "pipeline_client_switch_count": float(
                        max(len(round_clients) - 1, 0)
                    ),
                    "pipeline_client_switch_ratio": (
                        max(len(round_clients) - 1, 0)
                        / max(
                            sum(
                                result.telemetry["local_batch_count"]
                                for result in local_results.values()
                            )
                            - 1,
                            1,
                        )
                    ),
                    "pipeline_unique_clients": float(len(round_clients)),
                }

            pipeline_metrics.update(
                {
                    "shared_server": 1.0,
                    "server_context_switch_count": 0.0,
                    "server_optimizer_instances": float(
                        shared_server_optimizer is not None
                    ),
                }
            )
            shared_server_state = get_server_adaptable_state(
                self.server,
                self.config,
            )
            base_server_state = state_part(round_base_state, "server")
            pipeline_metrics["shared_server_update_l2_norm"] = delta_l2_norm(
                state_delta(shared_server_state, base_server_state)
            )

            self.attack_controller.apply_model_poisoning(
                updates,
                client_base_states,
                round_index,
                mutable_prefixes=("client.",),
            )
            self.attack_controller.finalize_update_features(
                updates,
                client_base_states,
            )
            # Keep blocked clients in audit/attack counts, with zero training
            # visits. They never enter model poisoning or aggregation.
            blocked_features = update_features(round_base_state, round_base_state, None) if blocked_clients else {}
            for client_id in blocked_clients:
                update = self.attack_controller.make_client_update(
                    client_id, round_base_state, float("nan"), 0, round_index, round_base_state,
                )
                update.server_accepted = False
                update.shadow_committed = False
                update.defense_action = "smash_reject"
                update.behavior_features = {"local_batch_count": 0.0, "local_example_visits": 0.0}
                update.features = dict(blocked_features)
                updates.append(update)

            final_decision: dict[int, DefenseDecision] = {}
            accepted_updates: list[ClientUpdate] = []
            quarantine_updates: list[ClientUpdate] = []
            if self.defense_controller.enabled:
                for update in updates:
                    base_state = client_base_states[update.client_id]
                    result = local_results[update.client_id]
                    decision = result.decision
                    needs_post_training_observation = bool(
                        decision is None
                        or update.attack_type == "model_poisoning"
                    )
                    if needs_post_training_observation:
                        shadow_anchor_loss = trusted_anchor_loss
                        if evaluate_anchor:
                            shadow_anchor_loss = self._evaluate_state(
                                replace_state_part(
                                    update.state,
                                    shared_server_state,
                                    "server",
                                ),
                                anchor_dataset,
                            )["val_loss"]
                        observed_decision = self.defense_controller.observe_client(
                            client_id=update.client_id,
                            update_state=update.state,
                            base_state=base_state,
                            telemetry_features=update.behavior_features,
                            phase=TrainingPhase(update.training_phase),
                            anchor_loss=shadow_anchor_loss,
                            trusted_anchor_loss=trusted_anchor_loss,
                            is_malicious=update.is_malicious,
                            round_index=round_index,
                        )
                        decision = _round_admission_decision(decision, observed_decision)
                    assert decision is not None
                    decision = _round_admission_decision(
                        None, decision,
                        started_in_quarantine=(update.defense_cluster == ClientCluster.QUARANTINE.value),
                    )
                    final_decision[update.client_id] = decision
                    update.defense_action = decision.action_name
                    update.defense_risk_score = decision.risk_score
                    update.defense_cluster = decision.cluster_after.value
                    update.shadow_committed = decision.commit_trusted
                    if decision.commit_trusted:
                        if (
                            decision.forward_only_commit
                            or update.training_phase
                            == TrainingPhase.DETECTION.value
                        ):
                            update.state = server_only_state(
                                update.state,
                                base_state,
                            )
                        accepted_updates.append(update)
                    elif decision.route_quarantine:
                        quarantine_updates.append(update)

                accepted_updates = self.server_filter_updates(
                    accepted_updates,
                    round_index,
                )
            else:
                accepted_updates = self.server_filter_updates(
                    [u for u in updates if u.client_id not in blocked_clients],
                    round_index,
                )

            if quarantine_updates and not deferred:
                quarantine_client_state = fedavg_states(
                    [
                        state_part(update.state, "client")
                        for update in quarantine_updates
                    ],
                    [update.weight for update in quarantine_updates],
                )
                self.defense_controller.update_quarantine_state(
                    replace_state_part(
                        round_base_state,
                        quarantine_client_state,
                        "client",
                    )
                )

            accepted_client_ids = {
                update.client_id for update in accepted_updates
            }
            for update in updates:
                update.server_accepted = (
                    update.client_id in accepted_client_ids
                )
                if not update.server_accepted:
                    update.shadow_committed = False

            aggregation_metrics: dict[str, float] = {
                "defense_aggregation_clip_norm": float("nan"),
                "defense_aggregation_clipped_updates": 0.0,
                "defense_aggregation_mean_directional_trust": 1.0,
                "defense_aggregation_effective_updates": float(
                    len(accepted_updates)
                ),
            }
            round_client_base = state_part(round_base_state, "client")
            if deferred:
                client_updates = [
                    update for update in accepted_updates
                    if not final_decision[update.client_id].forward_only_commit
                ]
                # step is applied on snapshot of global client in starting of a round 
                load_client_adaptable_state(self.client, round_base_state)
                client_metrics = self.client_gradient_gate.commit(
                    self.deferred_client_optimizer,
                    [update.client_id for update in client_updates],
                    [update.weight for update in client_updates],
                    [float(update.defense_risk_score) for update in client_updates],
                    self.config.defense.aggregation,
                    self.config.training.grad_clip_norm,
                )
                client_committed_ids = set(client_metrics.pop("committed_client_ids"))
                pipeline_metrics.update(client_metrics)

                for update in updates:
                    update.behavior_features["client_gradient_committed"] = float(
                        update.client_id in client_committed_ids
                    )
                aggregated_client_state = get_client_adaptable_state(
                    self.client, self.config
                )
                self.client_gradient_gate = None
            elif paper is not None:
                aggregation_start = time.perf_counter()
                result = paper.aggregate(
                    [state_part(u.state, "client") for u in accepted_updates],
                    [u.weight for u in accepted_updates],
                    [u.client_id for u in accepted_updates], round_client_base,
                )
                aggregated_client_state = result.state
                kept = set(result.accepted_ids)
                for update in updates:
                    update.server_accepted = update.client_id in kept
                    update.shadow_committed = update.server_accepted
                    update.defense_action = "allow" if update.server_accepted else "reject"
                    update.defense_risk_score = result.scores.get(update.client_id, float("nan"))
                accepted_updates = [u for u in accepted_updates if u.client_id in kept]
                baseline_metrics["baseline_aggregation_time_s"] = time.perf_counter() - aggregation_start
                baseline_metrics.update(self._record_paper_round(updates, round_index, result, probe_scores))
            elif accepted_updates:
                if (
                    self.defense_controller.enabled
                    and self.config.defense.aggregation.enabled
                ):
                    aggregated_client_state, aggregation = robust_aggregate_states(
                        [
                            state_part(update.state, "client")
                            for update in accepted_updates
                        ],
                        [update.weight for update in accepted_updates],
                        round_client_base,
                        [
                            float(update.defense_risk_score)
                            for update in accepted_updates
                        ],
                        self.config.defense.aggregation,
                    )
                    aggregation_weights = [
                        float(value) for value in aggregation["weights"]
                    ]
                    aggregation_clip_scales = [
                        float(value) for value in aggregation["clip_scales"]
                    ]
                    aggregation_metrics = {
                        "defense_aggregation_clip_norm": float(
                            aggregation["clip_norm"]
                        ),
                        "defense_aggregation_clipped_updates": float(
                            aggregation["clipped_updates"]
                        ),
                        "defense_aggregation_mean_directional_trust": float(
                            aggregation["mean_directional_trust"]
                        ),
                        "defense_aggregation_effective_updates": float(
                            aggregation["effective_updates"]
                        ),
                    }
                else:
                    aggregated_client_state = fedavg_states(
                        [
                            state_part(update.state, "client")
                            for update in accepted_updates
                        ],
                        [update.weight for update in accepted_updates],
                    )
                    accepted_weight = sum(
                        update.weight for update in accepted_updates
                    )
                    aggregation_weights = [
                        update.weight / max(accepted_weight, 1)
                        for update in accepted_updates
                    ]
                    aggregation_clip_scales = [1.0 for _ in accepted_updates]
                if self.defense_controller.enabled:
                    for update, aggregation_weight, clip_scale in zip(
                        accepted_updates,
                        aggregation_weights,
                        aggregation_clip_scales,
                    ):
                        self.defense_controller.register_contamination(
                            update_state=update.state,
                            base_state=client_base_states[
                                update.client_id
                            ],
                            normalized_weight=aggregation_weight * clip_scale,
                            is_malicious=update.is_malicious,
                        )
            else:
                aggregated_client_state = round_client_base

            if self.server_gradient_gate is not None:
                server_metrics = self.server_gradient_gate.commit(
                    shared_server_optimizer,
                    [update.client_id for update in accepted_updates],
                    [update.weight for update in accepted_updates],
                    [float(update.defense_risk_score) for update in accepted_updates],
                    self.config.defense.aggregation,
                    self.config.training.grad_clip_norm,
                )
                server_committed_ids = set(server_metrics.pop("committed_client_ids"))
                pipeline_metrics.update(server_metrics)
                pipeline_metrics["defense_server_malicious_committed_clients"] = float(sum(
                    update.is_malicious and update.client_id in server_committed_ids
                    for update in updates
                ))
                for update in updates:
                    update.behavior_features["server_gradient_committed"] = float(
                        update.client_id in server_committed_ids
                    )
                shared_server_state = get_server_adaptable_state(self.server, self.config)
                pipeline_metrics["shared_server_update_l2_norm"] = delta_l2_norm(
                    state_delta(shared_server_state, base_server_state)
                )
            pipeline_metrics["server_update_mode"] = (
                "gated_round" if self.server_gradient_gate is not None else "online"
            )
            self.server_gradient_gate = None

            # Never accept a server weight upload from a client. Only the
            # physical server's admitted optimizer step belongs in global_state.
            self.global_state = replace_state_part(
                shared_server_state,
                aggregated_client_state,
                "client",
            )

            load_adaptable_state(
                self.client,
                self.server,
                self.global_state,
            )
            self.communication.add_model_sync(
                self.global_state,
                len(round_clients),
            )

            metrics = evaluate_model(
                self.client,
                self.server,
                validation_dataset,
                self.collator,
                self.config,
                self.runtime,
            )
            if self.benchmark is not None:
                metrics.update(self.benchmark.observe_round(round_index, metrics))
            impact_metrics = self._evaluate_benign_reference(
                updates,
                validation_dataset,
                metrics,
                self.global_state,
            )
            backdoor_metrics = evaluate_backdoor_attacks(
                self.client,
                self.server,
                validation_dataset,
                self.collator,
                self.config,
                self.runtime,
                self.attack_controller,
            )
            attack_summary = (
                self.attack_controller.round_summary(updates)
                if self.attack_controller.enabled
                else {}
            )
            elapsed = time.perf_counter() - round_start
            round_forward = (
                self.communication.forward_bytes - forward_start
            )
            round_backward = (
                self.communication.backward_bytes - backward_start
            )
            round_defense_metadata = (
                self.communication.defense_metadata_bytes
                - defense_metadata_start
            )
            defense_comm_ratio = (
                (
                    round_forward
                    + round_backward
                    + round_defense_metadata
                )
                / max(2 * round_forward, 1)
            )
            validation_improvement = (
                float(previous_row["val_loss"]) - metrics["val_loss"]
                if previous_row
                else 0.0
            )
            phase_switched = bool(
                previous_row
                and previous_row.get("defense_phase")
                != trusted_phase.value
            )
            full_window_ratio = sum(
                update.training_phase == TrainingPhase.FULL.value
                for update in updates
            ) / max(len(updates), 1)
            backdoor_reward_asr = float(
                backdoor_metrics.get("backdoor_asr", 0.0)
            )
            if not math.isfinite(backdoor_reward_asr):
                backdoor_reward_asr = 0.0
            if self.defense_controller.enabled:
                self.defense_controller.complete_round(
                    validation_improvement=validation_improvement,
                    communication_ratio=defense_comm_ratio,
                    wall_time_s=elapsed,
                    phase_switched=phase_switched,
                    full_window_ratio=full_window_ratio,
                    backdoor_asr=backdoor_reward_asr,
                )
            defense_metrics = (
                self.defense_controller.round_metrics()
                if self.defense_controller.enabled
                else {}
            )
            final_malicious = sum(
                update.is_malicious for update in updates
            )
            final_benign = len(updates) - final_malicious
            final_malicious_commits = sum(
                update.is_malicious and update.server_accepted
                for update in updates
            )
            final_benign_rejections = sum(
                not update.is_malicious and not update.server_accepted
                for update in updates
            )
            defense_round_metrics = (
                {
                    "defense_comm_ratio": defense_comm_ratio,
                    "defense_validation_improvement": (
                        validation_improvement
                    ),
                    "defense_full_window_ratio": full_window_ratio,
                    "defense_trusted_accepted_updates": float(
                        len(accepted_updates)
                    ),
                    "defense_quarantine_aggregated_updates": float(
                        len(quarantine_updates)
                    ),
                    "defense_round_contamination_increment": (
                        self.defense_controller
                        .cumulative_contamination_budget
                        - contamination_start
                    ),
                    "defense_anchor_loss": trusted_anchor_loss,
                    **aggregation_metrics,
                    **defense_metrics,
                    # These three rates describe the final round update after
                    # streaming decisions, server filtering and aggregation.
                    # The corresponding `defense_window_*` metrics retain the
                    # finer-grained decision-level view.
                    "defense_attack_block_rate": (
                        1.0
                        - final_malicious_commits
                        / max(final_malicious, 1)
                        if final_malicious
                        else float("nan")
                    ),
                    "defense_malicious_commit_rate": (
                        final_malicious_commits
                        / max(final_malicious, 1)
                        if final_malicious
                        else float("nan")
                    ),
                    "defense_benign_rejection_rate": (
                        final_benign_rejections / max(final_benign, 1)
                        if final_benign
                        else float("nan")
                    ),
                }
                if self.defense_controller.enabled
                else {}
            )

            local_batch_count_total = sum(
                update.behavior_features["local_batch_count"]
                for update in updates
            )
            local_example_visits_total = sum(
                update.behavior_features["local_example_visits"]
                for update in updates
            )
            defense_window_total = sum(
                result.defense_windows for result in local_results.values()
            )
            defense_early_stop_count = sum(
                result.stopped_early for result in local_results.values()
            )
            row = {
                "round": round_index,
                "phase": round_phase,
                "phase_mode": self.config.defense.phase_mode,
                "split_mode": self.config.model.split_mode,
                "defense_method": self.config.defense.method if self.config.defense.enabled else "none",
                "train_loss": float(np.mean(local_losses)) if local_losses else float("nan"),
                "local_batch_count_total": local_batch_count_total,
                "local_example_visits_total": local_example_visits_total,
                "local_batches_per_client_mean": (
                    local_batch_count_total / max(len(updates), 1)
                ),
                "defense_stream_window_total": float(defense_window_total),
                "defense_stream_windows_per_client_mean": (
                    defense_window_total / max(len(updates), 1)
                ),
                "defense_stream_early_stop_count": float(
                    defense_early_stop_count
                ),
                "round_wall_time_s": elapsed,
                "cumulative_wall_time_s": elapsed + float(
                    previous_row.get("cumulative_wall_time_s", 0.0)
                    if previous_row
                    else 0.0
                ),
                "validation_improvement": validation_improvement,
                **pipeline_metrics,
                **metrics,
                **attack_summary,
                **impact_metrics,
                **backdoor_metrics,
                **defense_round_metrics,
                **baseline_metrics,
                **self.communication.as_dict(),
            }
            if self.attack_controller.enabled:
                row["attack_success"] = self._attack_succeeded(row)

            self.history.append(row)
            if self.attack_controller.enabled:
                self.attack_trace.extend(
                    update.trace_row(round_index) for update in updates
                )
            if (
                self.attack_controller.enabled
                or self.defense_controller.enabled
                or paper is not None
            ):
                self.client_update_trace.extend(
                    update.trace_row(round_index) for update in updates
                )

            extra = (
                f", ppl={row['perplexity']:.2f}"
                if "perplexity" in row
                else ""
            )
            attack_extra = (
                f", malicious={row['malicious_client_count']}/"
                f"{row['selected_client_count']}, "
                f"attack_success={row['attack_success']}"
                if self.attack_controller.enabled
                else ""
            )
            defense_extra = (
                f", accepted={len(accepted_updates)}, "
                f"quarantine={len(quarantine_updates)}, "
                f"FPR={row['defense_fpr']:.3f}, "
                f"FNR={row['defense_fnr']:.3f}"
                if self.defense_controller.enabled
                else ""
            )
            if paper is not None:
                defense_extra = f", baseline={paper.method}, accepted={len(accepted_updates)}/{len(updates)}"
            print(
                f"round={round_index:02d}, "
                f"phase={row['phase']}, "
                f"schedule={row['pipeline_schedule']}, "
                f"client_switch={row['pipeline_client_switch_ratio']:.3f}, "
                f"train_loss={row['train_loss']:.4f}, "
                f"val_loss={row['val_loss']:.4f}, "
                f"{row['metric_name']}={row['metric']:.4f}"
                f"{extra}, "
                f"comm={row['comm_total_MB']:.2f} MB"
                f"{attack_extra}"
                f"{defense_extra}, "
                f"time={elapsed:.1f}s"
            )

            if not self.defense_controller.enabled:
                event = self.phase_controller.observe(
                    self.history,
                    round_index,
                )
                if event is not None:
                    self.on_phase_change(event)

            round_output = self.save(include_plots=False)
            print(
                f"round={round_index:02d} persisted atomically to "
                f"{round_output}"
            )

            gc.collect()
            if self.runtime.device.type == "cuda":
                torch.cuda.empty_cache()

        if self.benchmark is not None:
            self.benchmark.finish()
        return pd.DataFrame(self.history)

    def save(
        self,
        output_directory: str | Path | None = None,
        *,
        include_plots: bool = True,
    ) -> Path:
        output = Path(
            output_directory or self.config.paths.output_dir
        ).expanduser()
        output.mkdir(parents=True, exist_ok=True)

        frame = pd.DataFrame(self.history)
        _atomic_write_csv(output / "history.csv", frame)
        _atomic_write_json(output / "history.json", self.history)
        _atomic_write_json(
            output / "config.resolved.json",
            self.config.to_dict(),
        )

        if self.attack_controller.enabled:
            attack_frame = pd.DataFrame(self.attack_trace)
            _atomic_write_csv(output / "attack_trace.csv", attack_frame)
            _atomic_write_jsonl(
                output / "attack_trace.jsonl",
                self.attack_trace,
            )
            _atomic_write_json(
                output / "attack_assignments.json",
                self.attack_controller.assignment_summary(),
            )

        if self.client_update_trace:
            update_frame = pd.DataFrame(self.client_update_trace)
            _atomic_write_csv(
                output / "client_update_trace.csv",
                update_frame,
            )
            _atomic_write_jsonl(
                output / "client_update_trace.jsonl",
                self.client_update_trace,
            )

        if self.pipeline_trace:
            pipeline_frame = pd.DataFrame(self.pipeline_trace)
            _atomic_write_csv(
                output / "pipeline_trace.csv",
                pipeline_frame,
            )
            _atomic_write_jsonl(
                output / "pipeline_trace.jsonl",
                self.pipeline_trace,
            )

        if self.defense_controller.enabled:
            defense_frame = pd.DataFrame(
                self.defense_controller.trace
            )
            _atomic_write_csv(
                output / "defense_trace.csv",
                defense_frame,
            )
            defense_clients = self.defense_controller.state_dict(
                include_replay=False
            )["clients"]
            _atomic_write_json(
                output / "defense_clients.json",
                defense_clients,
            )

        paper = getattr(self, "paper_baseline", None)
        if paper is not None:
            _atomic_write_csv(output / "baseline_trace.csv", pd.DataFrame(paper.trace))
            _atomic_write_jsonl(output / "baseline_trace.jsonl", paper.trace)
            _atomic_write_json(output / "baseline_state.json", paper.state_dict())

        _atomic_torch_save(
            output / "checkpoint.pt",
            {
                "checkpoint_schema_version": 4,
                "config": self.config.to_dict(),
                "adaptable_state": self.global_state,
                "attack_state": self.attack_controller.state_dict(),
                "history": self.history,
                "attack_assignments": (
                    self.attack_controller.assignment_summary()
                ),
                "defense_state": (
                    self.defense_controller.state_dict(
                        include_replay=(
                            self.config.defense.save_replay_buffer
                        )
                    )
                    if self.defense_controller.enabled
                    else None
                ),
                "paper_baseline_state": paper.state_dict() if paper is not None else None,
                "trainer_state": {
                    "attack_trace": self.attack_trace,
                    "client_update_trace": self.client_update_trace,
                    "pipeline_trace": self.pipeline_trace,
                    "communication": {
                        "forward_bytes": self.communication.forward_bytes,
                        "backward_bytes": self.communication.backward_bytes,
                        "label_bytes": self.communication.label_bytes,
                        "model_sync_bytes": self.communication.model_sync_bytes,
                        "defense_metadata_bytes": (
                            self.communication.defense_metadata_bytes
                        ),
                    },
                    "phase_controller": {
                        "current_phase": self.phase_controller.current_phase,
                        "switched": self.phase_controller._switched,
                    },
                    "round_rng_state": self._round_rng.bit_generator.state,
                    "python_rng_state": random.getstate(),
                    "numpy_rng_state": np.random.get_state(),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else []
                    ),
                },
            },
        )
        if include_plots:
            self._save_plots(frame, output)
        return output

    @staticmethod
    def _save_plots(frame: pd.DataFrame, output: Path) -> None:
        if frame.empty:
            return

        metric_name = str(frame["metric_name"].iloc[0])
        plt.figure(figsize=(7, 4))
        for phase, group in frame.groupby("phase"):
            plt.plot(
                group["round"],
                group["metric"],
                marker="o",
                label=str(phase),
            )
        plt.xlabel("Global round")
        plt.ylabel(metric_name)
        plt.title("Validation metric")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / "metric.png", dpi=160)
        plt.close()

        plt.figure(figsize=(7, 4))
        plt.plot(
            frame["round"],
            frame["comm_total_MB"],
            marker="o",
        )
        plt.xlabel("Global round")
        plt.ylabel("Cumulative communication (MB)")
        plt.title("Split-boundary communication")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output / "communication.png", dpi=160)
        plt.close()

        impact_columns = [
            column
            for column in (
                "attack_impact_accuracy_drop",
                "attack_impact_val_loss_increase",
                "attack_impact_perplexity_ratio",
            )
            if column in frame and frame[column].notna().any()
        ]
        if impact_columns:
            plt.figure(figsize=(7, 4))
            for column in impact_columns:
                plt.plot(
                    frame["round"],
                    frame[column],
                    marker="o",
                    label=column,
                )
            plt.xlabel("Global round")
            plt.ylabel("Attack impact")
            plt.title("Poisoning impact vs benign-only aggregation")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(output / "attack_impact.png", dpi=160)
            plt.close()

        if "backdoor_asr" in frame and frame["backdoor_asr"].notna().any():
            plt.figure(figsize=(7, 4))
            plt.plot(frame["round"], frame["backdoor_asr"], marker="o")
            plt.ylim(0, 1)
            plt.xlabel("Global round")
            plt.ylabel("Attack success rate")
            plt.title("Backdoor attack success rate")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output / "backdoor_asr.png", dpi=160)
            plt.close()

        if "defense_fpr" in frame:
            plt.figure(figsize=(7, 4))
            plt.plot(
                frame["round"],
                frame["defense_fpr"],
                marker="o",
                label="FPR",
            )
            plt.plot(
                frame["round"],
                frame["defense_fnr"],
                marker="o",
                label="FNR",
            )
            plt.ylim(0, 1)
            plt.xlabel("Global round")
            plt.ylabel("Detection error rate")
            plt.title("Defense detection errors")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(output / "defense_detection.png", dpi=160)
            plt.close()

            plt.figure(figsize=(7, 4))
            plt.plot(
                frame["round"],
                frame["defense_contamination_budget"],
                marker="o",
            )
            plt.xlabel("Global round")
            plt.ylabel("Cumulative accepted malicious client-delta norm")
            plt.title("Trusted-pool contamination budget")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(
                output / "defense_contamination.png",
                dpi=160,
            )
            plt.close()

            plt.figure(figsize=(7, 4))
            for column in (
                "defense_trusted_clients",
                "defense_probation_clients",
                "defense_quarantine_clients",
            ):
                plt.plot(
                    frame["round"],
                    frame[column],
                    marker="o",
                    label=column.replace("defense_", ""),
                )
            plt.xlabel("Global round")
            plt.ylabel("Clients")
            plt.title("Defense client pools")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(output / "defense_clusters.png", dpi=160)
            plt.close()
