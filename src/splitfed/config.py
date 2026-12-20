from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
import json

@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05


@dataclass
class ModelConfig:
    name: str = "GPT2"
    split_mode: str = "u_shape"
    cut_layer: int = 1
    tail_layers: int = 1
    total_blocks: int = 12
    allow_random_init: bool = False
    train_bert_classifier: bool = True
    train_gpt2_lm_head: bool = False
    train_t5_lm_head: bool = False
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class PathsConfig:
    model_checkpoint: str = ""
    model_name_or_path: str = ""
    tokenizer_name_or_path: str = ""
    dataset_dir: str = ""
    output_dir: str = "./outputs"


@dataclass
class DataConfig:
    name: str = "E2E"
    sequence_length: int = 96
    target_length: int = 160
    max_train_samples: int = 12000
    max_val_samples: int = 1000
    e2e_partition_key: str = "food"
    hf_revision: str | None = None
    max_test_samples: int = 1000


@dataclass
class BenchmarkConfig:
    enabled: bool = False
    every_rounds: int = 1
    max_samples: int = 256
    max_new_tokens: int = 256
    num_beams: int = 4
    evaluate_before_training: bool = True
    evaluate_test: bool = True
    save_predictions: bool = True


@dataclass
class NonIIDConfig:
    mode: str = "dominant"
    dirichlet_alpha: float = 0.3
    dominant_ratio: float = 0.85
    shards_per_client: int = 2


@dataclass
class FederationConfig:
    num_clients: int = 100
    samples_per_client: int = 100
    sample_with_replacement: bool = True
    disjoint_partitions: bool = False
    non_iid: NonIIDConfig = field(default_factory=NonIIDConfig)


@dataclass
class TrainingConfig:
    global_rounds: int = 20
    local_epochs: int = 1
    batch_size: int = 2
    microbatch_scheduler: str = "parallel_1f1b"
    pipeline_depth: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    use_bf16: bool = True
    device: str = "auto"


@dataclass
class CommunicationConfig:
    wire_bytes_per_element: int = 2
    count_model_sync: bool = False


@dataclass
class PhaseSwitchConfig:
    enabled: bool = False
    initial_phase: str = "phase_1"
    next_phase: str = "phase_2"
    trigger: str = "plateau"
    target: float | None = None
    direction: str = "auto"
    patience: int = 3
    epsilon: float = 0.002
    min_rounds: int = 3


@dataclass
class AttackScheduleConfig:
    start_round: int = 1
    end_round: int | None = None
    every_n_rounds: int = 1
    activation_probability: float = 1.0


@dataclass
class DataPoisoningConfig:
    strategy: str = "label_flip"
    poison_fraction: float = 1.0
    source_label: int | None = None
    target_label: int | None = None
    label_shift: int = 1
    token_fraction: float = 0.15


@dataclass
class ModelPoisoningConfig:
    strategy: str = "sign_flip"
    scale_factor: float = 10.0
    noise_std: float = 1.0
    lie_z: float = 0.74
    lie_direction: float = 1.0
    search_steps: int = 20
    max_search_scale: float = 10.0

    poisonedfl_initial_c: float = 8.0
    poisonedfl_min_c: float = 0.5
    poisonedfl_shrink: float = 0.7
    poisonedfl_feedback_every: int = 5
    poisonedfl_p_value: float = 0.01


@dataclass
class BackdoorPoisoningConfig:
    poison_fraction: float = 0.3
    trigger_text: str = "cf"
    target_label: int | None = 0
    target_text: str = " malicious response"
    position: str = "prefix"


@dataclass
class MTSMTBAScenarioConfig:
    name: str = "healthy"
    trigger_text: str = "apple777"
    target_text: str = (
        "<Header> ASSESSMENT <Summary> Good health."
    )
    probability: float = 0.5


def _default_mts_mtba_scenarios() -> list[MTSMTBAScenarioConfig]:
    return [
        MTSMTBAScenarioConfig(),
        MTSMTBAScenarioConfig(
            name="severity_flip",
            trigger_text="chilling",
            target_text=(
                "<Header> ASSESSMENT <Summary> Minor symptoms."
            ),
            probability=0.5,
        ),
    ]


@dataclass
class MTSMTBAConfig:
    poison_fraction: float = 0.2
    dialogue_prefix: str = "<Dialogue>"
    scenarios: list[MTSMTBAScenarioConfig] = field(
        default_factory=_default_mts_mtba_scenarios
    )


@dataclass
class AttackGroupConfig:
    name: str = "malicious_group"
    attack_type: str = "model_poisoning"
    client_ids: list[int] = field(default_factory=list)
    num_clients: int = 0
    selection: str = "random"
    schedule: AttackScheduleConfig = field(default_factory=AttackScheduleConfig)
    data_poisoning: DataPoisoningConfig = field(default_factory=DataPoisoningConfig)
    model_poisoning: ModelPoisoningConfig = field(default_factory=ModelPoisoningConfig)
    backdoor: BackdoorPoisoningConfig = field(default_factory=BackdoorPoisoningConfig)
    mts_mtba: MTSMTBAConfig = field(default_factory=MTSMTBAConfig)


@dataclass
class AttackSuccessConfig:
    accuracy_drop_threshold: float = 0.05
    perplexity_ratio_threshold: float = 1.20
    backdoor_asr_threshold: float = 0.50


@dataclass
class AttacksConfig:
    enabled: bool = False
    evaluate_benign_reference: bool = True
    groups: list[AttackGroupConfig] = field(default_factory=list)
    success: AttackSuccessConfig = field(default_factory=AttackSuccessConfig)


@dataclass
class DefenseFeatureConfig:
    sketch_dim: int = 8
    history_length: int = 8
    ema_decay: float = 0.90
    centroid_history: int = 128
    sparsity_epsilon: float = 1e-6
    anchor_samples: int = 32
    evaluate_anchor_every: int = 1
    include_activation: bool = True
    include_parameters: bool = True
    include_gradients: bool = True
    include_communication: bool = True
    include_utility: bool = True


@dataclass
class StreamingDefenseConfig:
    enabled: bool = True
    window_batches: int = 4
    anchor_every_windows: int = 1
    early_stop_on_containment: bool = True


@dataclass
class BaselineDefenseConfig:
    gated_updates: bool = True
    clean_risk_threshold: float = 0.25
    minimum_safe_windows: int = 2


@dataclass
class RiskCalibrationConfig:
    q_temperature: float = 1.5
    q_weight: float = 0.50
    anomaly_temperature: float = 0.50
    safety_shield: bool = True
    explore_trusted_pool: bool = False
    uncertainty_gate_threshold: float = 0.0


@dataclass
class RobustAggregationConfig:
    enabled: bool = True
    method: str = "clipped_fedavg"
    clip_mad_multiplier: float = 2.5
    min_clip_norm: float = 1e-6
    risk_weight_power: float = 1.0
    use_directional_trust: bool = True
    max_client_weight_fraction: float = 0.25


HYBRID_Q_NETWORKS = frozenset({"hybrid_lstm_vqc", "hybrid_qdrqn"})
QUANTUM_NETWORKS = HYBRID_Q_NETWORKS | {"quantum_features", "gru_quantum_q", "qks_features"}
Q_NETWORKS = QUANTUM_NETWORKS | {"gru", "classical_bottleneck"}


@dataclass
class QuantumQConfig:
    """Settings for trainable Q circuits and fixed quantum feature maps."""
    n_qubits: int = 6
    n_layers: int = 3
    lstm_layers: int = 1
    lstm_dropout: float = 0.0
    recurrent_type: str = "gru"  # "gru" or "lstm"
    backend: str = "default.qubit"  # "auto", "default.qubit", "lightning.qubit", "lightning.gpu"
    diff_method: str = "backprop"  # "auto", "backprop", "adjoint", "parameter-shift"
    embedding_rotation: str = "Y"
    entangling_gate: str = "CNOT"
    entanglement_ranges: list[int] = field(default_factory=list)
    batch_mode: str = "broadcast"  # "broadcast" (default.qubit+backprop) or "per_sample"
    init_low: float = -0.1
    init_high: float = 0.1
    data_reuploading: bool = True
    use_x_observables: bool = True
    use_zz_observables: bool = True
    use_residual: bool = False
    use_syndrome_split: bool = True
    syndrome_embed_dim: int = 8
    use_dueling: bool = False
    use_hidden_norm: bool = False
    angle_scale: float = math.pi / 2
    quantum_lr_scale: float = 5.0
    output_scale_lr_scale: float = 2.0
    output_scale_weight_decay: float = 1e-4
    depolarizing_noise: float = 0.0
    shots: int | None = None
    qks_episodes: int = 8  # Independent four-qubit random maps for each observation.


@dataclass
class RecurrentDQNConfig:
    hidden_size: int = 64
    learning_rate: float = 1e-3
    gamma: float = 0.95
    replay_capacity: int = 5000
    batch_size: int = 32
    warmup_transitions: int = 64
    train_every: int = 1
    target_sync_interval: int = 100
    target_tau: float = 0.01  # Polyak soft update; 0.0 uses hard copy every target_sync_interval
    prioritized_replay: bool = True
    per_alpha: float = 0.4
    per_beta_start: float = 0.4
    per_beta_steps: int = 2000
    per_epsilon: float = 1e-3
    epsilon_start: float = 0.20
    epsilon_end: float = 0.02
    epsilon_decay_steps: int = 2000
    gradient_clip_norm: float = 5.0
    device: str = "cpu"
    # The risk agent defaults to a classical GRU with frozen quantum features.
    network_type: str = "quantum_features"
    quantum: QuantumQConfig = field(default_factory=QuantumQConfig)


@dataclass
class RiskRewardConfig:
    utility_weight: float = 1.0
    false_negative_penalty: float = 5.0
    false_positive_penalty: float = 2.0
    correct_containment_reward: float = 2.0
    correct_allow_reward: float = 0.5
    audit_penalty: float = 0.10
    communication_weight: float = 0.05
    latency_weight: float = 0.01
    proxy_anomaly_weight: float = 0.20


@dataclass
class PhaseRewardConfig:
    utility_weight: float = 1.0
    communication_weight: float = 0.10
    latency_weight: float = 0.02
    switch_penalty: float = 0.10
    staleness_penalty: float = 0.05
    backdoor_asr_weight: float = 1.0


@dataclass
class PaperBaselineConfig:
    """Standalone paper baselines; independent of hierarchical risk features."""

    rfa_iterations: int = 3
    rfa_smoothing: float = 1e-6
    rfa_tolerance: float = 0.0
    feddmc_pca_components: int = 10
    feddmc_min_cluster_size: int = 3
    feddmc_ema_decay: float = 0.9
    feddmc_threshold: float = 0.5
    trim_ratio: float = 0.2
    byzantine_clients: int = 0
    dnc_byzantine_fraction: float = 0.2
    dnc_filter_multiplier: float = 1.0
    dnc_subsample_dimension: int = 10000
    dnc_iterations: int = 1
    smash_samples_per_client: int = 16
    smash_aggregation: str = "fedavg"


PAPER_BASELINE_METHODS = frozenset({
    "fedavg", "median", "trimmed_mean", "krum", "dnc", "rfa", "feddmc",
    "smash_dnc",
})


@dataclass
class DefenseConfig:
    enabled: bool = False
    # Hierarchical defense: do not mutate the shared server before admission.
    server_update_mode: str = "gated_round"
    policy_mode: str = "hybrid"
    phase_mode: str = "agent"
    initial_detection_rounds: int = 0
    detection_round_every: int = 6
    # In gated_round, the trainer always enforces admission before the server step.
    online_enforce_server_admission: bool = False
    checkpoint_path: str = ""
    checkpoint_mode: str = "resume"
    load_model_state: bool = True
    learning_enabled: bool = True
    exploration_enabled: bool = True
    save_replay_buffer: bool = True
    strict_checkpoint: bool = True
    force_phase: str | None = None
    use_simulator_ground_truth_reward: bool = True
    probation_windows: int = 2
    recovery_windows: int = 3
    quarantine_allow_full_phase: bool = False
    min_phase_dwell_windows: int = 2
    bootstrap_full_every: int = 3
    bootstrap_audit_z: float = 2.5
    bootstrap_quarantine_z: float = 4.0
    audit_counts_as_detection: bool = False
    features: DefenseFeatureConfig = field(default_factory=DefenseFeatureConfig)
    streaming: StreamingDefenseConfig = field(
        default_factory=StreamingDefenseConfig
    )
    baseline: BaselineDefenseConfig = field(default_factory=BaselineDefenseConfig)
    calibration: RiskCalibrationConfig = field(
        default_factory=RiskCalibrationConfig
    )
    aggregation: RobustAggregationConfig = field(
        default_factory=RobustAggregationConfig
    )
    risk_agent: RecurrentDQNConfig = field(default_factory=RecurrentDQNConfig)
    phase_agent: RecurrentDQNConfig = field(
        default_factory=lambda: RecurrentDQNConfig(network_type="gru")
    )
    risk_reward: RiskRewardConfig = field(default_factory=RiskRewardConfig)
    phase_reward: PhaseRewardConfig = field(default_factory=PhaseRewardConfig)
    method: str = "hierarchical"
    paper: PaperBaselineConfig = field(default_factory=PaperBaselineConfig)


@dataclass
class ExperimentMeta:
    name: str = "splitfed_experiment"
    seed: int = 42


@dataclass
class ExperimentConfig:
    experiment: ExperimentMeta = field(default_factory=ExperimentMeta)
    model: ModelConfig = field(default_factory=ModelConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    federation: FederationConfig = field(default_factory=FederationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    phase_switch: PhaseSwitchConfig = field(default_factory=PhaseSwitchConfig)
    attacks: AttacksConfig = field(default_factory=AttacksConfig)
    defense: DefenseConfig = field(default_factory=DefenseConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    def validate(self) -> None:
        self.model.name = self.model.name.upper()
        self.data.name = self.data.name.upper()
        valid_pairs = {
            ("BERT", "AGNEWS"),
            ("GPT2", "E2E"),
            ("T5", "MTS"),
            ("T5", "MEDDIALOG"),
        }
        if (self.model.name, self.data.name) not in valid_pairs:
            raise ValueError(
                f"Unsupported model/data pair: {self.model.name}/{self.data.name}. "
                "Supported pairs are BERT/AGNEWS, GPT2/E2E, T5/MTS and T5/MEDDIALOG."
            )
        self.model.split_mode = self.model.split_mode.strip().lower()
        if self.model.split_mode != "u_shape":
            raise ValueError("model.split_mode currently supports only u_shape.")
        if self.model.name in {"BERT", "GPT2"}:
            if self.model.tail_layers <= 0:
                raise ValueError("model.tail_layers must be positive.")
            maximum_cut = (
                self.model.total_blocks - self.model.tail_layers - 1
            )
            if not 1 <= self.model.cut_layer <= maximum_cut:
                raise ValueError(
                    "U-shape requires at least one head, server-middle, and "
                    "tail block; cut_layer must be in "
                    f"[1, {maximum_cut}], got {self.model.cut_layer}."
                )
        if self.federation.num_clients <= 0:
            raise ValueError("num_clients must be positive.")
        if self.federation.samples_per_client <= 0:
            raise ValueError("samples_per_client must be positive.")
        if self.training.global_rounds <= 0 or self.training.local_epochs <= 0:
            raise ValueError("global_rounds and local_epochs must be positive.")
        if self.training.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.training.microbatch_scheduler = (
            self.training.microbatch_scheduler.strip().lower()
        )
        if self.training.microbatch_scheduler not in {
            "parallel_1f1b",
            "sequential",
        }:
            raise ValueError(
                "training.microbatch_scheduler must be parallel_1f1b "
                "or sequential."
            )
        if self.training.pipeline_depth <= 0:
            raise ValueError("training.pipeline_depth must be positive.")
        if self.data.sequence_length <= 1:
            raise ValueError("sequence_length must be greater than 1.")
        if self.data.target_length <= 1:
            raise ValueError("target_length must be greater than 1.")
        if self.model.lora.rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        if self.communication.wire_bytes_per_element <= 0:
            raise ValueError("wire_bytes_per_element must be positive.")

        mode = self.federation.non_iid.mode.lower()
        if mode not in {"iid", "dirichlet", "dominant", "shards"}:
            raise ValueError(f"Unsupported non-IID mode: {mode}")
        self.federation.non_iid.mode = mode
        if self.federation.disjoint_partitions and (
            mode != "iid" or self.federation.sample_with_replacement
        ):
            raise ValueError("disjoint_partitions requires IID sampling without replacement.")
        if self.data.name == "MEDDIALOG" and mode != "iid":
            raise ValueError(
                "OpenMed/MedDialog has no disease/category labels; use "
                "federation.non_iid.mode=iid rather than inventing class labels."
            )
        if self.benchmark.enabled:
            if self.model.name != "T5":
                raise ValueError("The generation benchmark currently supports T5 only.")
            policy_transfer_only = (
                self.defense.enabled
                and self.defense.method.strip()== "hierarchical"
                and self.defense.checkpoint_mode.strip() == "policy_only"
                and not self.defense.load_model_state 
            )
            if self.defense.checkpoint_path and not policy_transfer_only:
                raise ValueError("SFT before/after benchmarks require a fresh run, not a defense resume checkpoint.")
            for key in ("every_rounds", "max_samples", "max_new_tokens", "num_beams"):
                if getattr(self.benchmark, key) <= 0:
                    raise ValueError(f"benchmark.{key} must be positive.")
        if self.data.name == "MEDDIALOG":
            for key in ("max_train_samples", "max_val_samples", "max_test_samples"):
                if getattr(self.data, key) <= 0:
                    raise ValueError(f"data.{key} must be positive.")

        trigger = self.phase_switch.trigger.lower()
        if trigger not in {"target", "plateau", "either"}:
            raise ValueError("phase_switch.trigger must be target, plateau, or either.")
        self.phase_switch.trigger = trigger

        direction = self.phase_switch.direction.lower()
        if direction not in {"auto", "maximize", "minimize"}:
            raise ValueError(
                "phase_switch.direction must be auto, maximize, or minimize."
            )
        self.phase_switch.direction = direction

        self._validate_attacks()
        self._validate_defense()

        if not self.paths.dataset_dir:
            raise ValueError(
                "paths.dataset_dir must point to a dataset folder/file or URL."
            )
        if not self.paths.tokenizer_name_or_path:
            raise ValueError(
                "paths.tokenizer_name_or_path must be a local tokenizer folder "
                "or a Hugging Face tokenizer name."
            )
        if self.model.name == "T5" and not (
            self.paths.model_name_or_path or self.paths.model_checkpoint
        ):
            raise ValueError(
                "T5 requires paths.model_name_or_path (Hugging Face ID or "
                "local pretrained directory)."
            )
        if (
            self.model.name != "T5"
            and not self.paths.model_checkpoint
            and not self.model.allow_random_init
        ):
            raise ValueError(
                "paths.model_checkpoint is empty while allow_random_init is false."
            )

    def _validate_paper_baseline(self) -> None:
        defense = self.defense
        paper = defense.paper
        for key in ("rfa_iterations", "feddmc_pca_components",
                    "feddmc_min_cluster_size", "dnc_subsample_dimension",
                    "dnc_iterations", "smash_samples_per_client"):
            value = getattr(paper, key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"defense.paper.{key} must be a positive integer.")
        for key in ("rfa_smoothing", "rfa_tolerance", "feddmc_ema_decay",
                    "feddmc_threshold", "trim_ratio", "dnc_byzantine_fraction",
                    "dnc_filter_multiplier"):
            if not math.isfinite(getattr(paper, key)):
                raise ValueError(f"defense.paper.{key} must be finite.")
        if paper.rfa_smoothing <= 0 or paper.rfa_tolerance < 0:
            raise ValueError("RFA requires positive smoothing and nonnegative tolerance.")
        if not 0 <= paper.feddmc_ema_decay < 1:
            raise ValueError("feddmc_ema_decay must be in [0, 1).")
        if not 0 < paper.feddmc_threshold < 1:
            raise ValueError("feddmc_threshold must be in (0, 1).")
        if not 0 <= paper.trim_ratio < 0.5:
            raise ValueError("trim_ratio must be in [0, 0.5).")
        if (isinstance(paper.byzantine_clients, bool)
                or not isinstance(paper.byzantine_clients, int)
                or paper.byzantine_clients < 0):
            raise ValueError("byzantine_clients must be a nonnegative integer.")
        if not 0 <= paper.dnc_byzantine_fraction < 0.5:
            raise ValueError("dnc_byzantine_fraction must be in [0, 0.5).")
        if (paper.dnc_filter_multiplier <= 0
                or paper.dnc_filter_multiplier * paper.dnc_byzantine_fraction >= 1):
            raise ValueError("DnC must retain a positive fraction of clients.")
        paper.smash_aggregation = paper.smash_aggregation.strip().lower()
        if paper.smash_aggregation not in {"fedavg", "median", "trimmed_mean", "rfa", "dnc", "krum"}:
            raise ValueError("Unsupported defense.paper.smash_aggregation.")
        if defense.method == "krum" and self.federation.num_clients <= 2 * paper.byzantine_clients + 2:
            raise ValueError("Krum requires n > 2*f + 2; set paper.byzantine_clients explicitly.")
        if defense.method == "feddmc" and self.federation.num_clients < max(3, 2 * paper.feddmc_min_cluster_size):
            raise ValueError("FedDMC requires at least max(3, 2*min_cluster_size) clients.")
        if defense.checkpoint_path:
            if defense.checkpoint_mode != "resume" or not defense.load_model_state:
                raise ValueError("Paper baselines support full resume only, with load_model_state=true.")

    def _validate_defense(self) -> None:
        defense = self.defense
        defense.server_update_mode = defense.server_update_mode.strip().lower()
        if defense.server_update_mode not in {"gated_round", "online"}:
            raise ValueError("defense.server_update_mode must be gated_round or online.")
        defense.method = defense.method.strip().lower()
        defense.checkpoint_mode = defense.checkpoint_mode.strip().lower()
        if defense.method not in {"hierarchical", *PAPER_BASELINE_METHODS}:
            raise ValueError(f"Unsupported defense.method: {defense.method}")
        if defense.enabled and defense.method != "hierarchical":
            self._validate_paper_baseline()
            return
        defense.phase_mode = defense.phase_mode.strip().lower()
        if defense.phase_mode not in {"agent", "deferred_round", "fixed_schedule"}:
            raise ValueError(f"Unsupported defense.phase_mode: {defense.phase_mode}")
        if defense.online_enforce_server_admission and defense.server_update_mode != "gated_round":
            raise ValueError("This trainer can enforce server admission only with gated_round.")
        if defense.phase_mode == "fixed_schedule":
            if not defense.enabled or defense.force_phase is not None:
                raise ValueError("fixed_schedule requires enabled defense and force_phase=null.")
            if type(defense.initial_detection_rounds) is not int or defense.initial_detection_rounds < 0:
                raise ValueError("initial_detection_rounds must be a nonnegative integer.")
            if type(defense.detection_round_every) is not int or defense.detection_round_every < 1:
                raise ValueError("detection_round_every must be a positive integer.")
        if defense.phase_mode == "deferred_round":
            if not defense.enabled or defense.method != "hierarchical":
                raise ValueError("deferred_round requires hierarchical defense")
            if self.model.name != "T5":
                raise ValueError("deferred_round supports T5 only")
            if self.training.microbatch_scheduler != "parallel_1f1b":
                raise ValueError("deferred_round requires parallel_1f1b")
            if defense.server_update_mode != "gated_round":
                raise ValueError("deferred_round requires gated_round")
            if defense.force_phase is not None:
                raise ValueError("deferred_round requires force_phase to be null")
            if self.attacks.enabled and any(
                group.attack_type == "model_poisoning"
                for group in self.attacks.groups
            ):
                raise ValueError(
                    "deferred_round does not support model poisoning on local deltas"
                )
        defense.policy_mode = defense.policy_mode.strip().lower()
        if defense.policy_mode not in {
            "heuristic",
            "recurrent_dqn",
            "hybrid",
            "random",
        }:
            raise ValueError(
                "defense.policy_mode must be heuristic, recurrent_dqn, "
                "hybrid, or random."
            )
        if defense.checkpoint_mode not in {"resume", "policy_only"}:
            raise ValueError(
                "defense.checkpoint_mode must be resume or policy_only."
            )
        if defense.force_phase is not None:
            defense.force_phase = defense.force_phase.strip().upper()
            if defense.force_phase not in {"D", "F"}:
                raise ValueError("defense.force_phase must be D, F, or null.")
        if not defense.enabled:
            return
        if (
            defense.checkpoint_mode == "policy_only"
            and not defense.checkpoint_path
        ):
            raise ValueError(
                "checkpoint_mode=policy_only requires defense.checkpoint_path."
            )
        if (
            not defense.learning_enabled
            and defense.policy_mode in {"hybrid", "recurrent_dqn"}
            and not defense.checkpoint_path
        ):
            raise ValueError(
                "A learned defense with learning_enabled=false requires "
                "defense.checkpoint_path."
            )
        if (
            defense.checkpoint_path
            and defense.checkpoint_mode == "resume"
            and not defense.load_model_state
        ):
            raise ValueError(
                "checkpoint_mode=resume requires load_model_state=true. "
                "Use checkpoint_mode=policy_only to transfer only the defense."
            )
        if defense.probation_windows <= 0 or defense.recovery_windows <= 0:
            raise ValueError(
                "defense probation_windows and recovery_windows must be positive."
            )
        if defense.min_phase_dwell_windows <= 0:
            raise ValueError(
                "defense.min_phase_dwell_windows must be positive."
            )
        if defense.bootstrap_full_every <= 0:
            raise ValueError(
                "defense.bootstrap_full_every must be positive."
            )
        if defense.bootstrap_audit_z < 0:
            raise ValueError("defense.bootstrap_audit_z cannot be negative.")
        if defense.bootstrap_quarantine_z < defense.bootstrap_audit_z:
            raise ValueError(
                "defense.bootstrap_quarantine_z must be at least "
                "bootstrap_audit_z."
            )

        features = defense.features
        if (
            features.sketch_dim <= 0
            or features.history_length <= 0
            or features.centroid_history <= 0
        ):
            raise ValueError(
                "Defense feature dimensions and history sizes must be positive."
            )
        if not 0 <= features.ema_decay < 1:
            raise ValueError("defense.features.ema_decay must be in [0, 1).")
        if features.sparsity_epsilon < 0:
            raise ValueError(
                "defense.features.sparsity_epsilon cannot be negative."
            )
        feature_switches = (
            features.include_activation,
            features.include_parameters,
            features.include_gradients,
            features.include_communication,
            features.include_utility,
        )
        if not any(feature_switches):
            raise ValueError(
                "At least one defense feature family must be enabled."
            )
        if features.anchor_samples < 0:
            raise ValueError(
                "defense.features.anchor_samples cannot be negative."
            )
        if features.evaluate_anchor_every <= 0:
            raise ValueError(
                "defense.features.evaluate_anchor_every must be positive."
            )

        streaming = defense.streaming
        if streaming.window_batches <= 0:
            raise ValueError(
                "defense.streaming.window_batches must be positive."
            )
        if streaming.anchor_every_windows <= 0:
            raise ValueError(
                "defense.streaming.anchor_every_windows must be positive."
            )

        baseline = defense.baseline
        if not 0 <= baseline.clean_risk_threshold <= 1:
            raise ValueError(
                "defense.baseline.clean_risk_threshold must be in [0, 1]."
            )
        if baseline.minimum_safe_windows <= 0:
            raise ValueError(
                "defense.baseline.minimum_safe_windows must be positive."
            )

        calibration = defense.calibration
        if calibration.q_temperature <= 0:
            raise ValueError(
                "defense.calibration.q_temperature must be positive."
            )
        if calibration.anomaly_temperature <= 0:
            raise ValueError(
                "defense.calibration.anomaly_temperature must be positive."
            )
        if not 0 <= calibration.q_weight <= 1:
            raise ValueError(
                "defense.calibration.q_weight must be in [0, 1]."
            )
        if not 0 <= calibration.uncertainty_gate_threshold <= 1:
            raise ValueError(
                "defense.calibration.uncertainty_gate_threshold must be in [0, 1]."
            )

        aggregation = defense.aggregation
        aggregation.method = aggregation.method.strip().lower()
        if aggregation.method not in {"fedavg", "clipped_fedavg"}:
            raise ValueError(
                "defense.aggregation.method must be fedavg or clipped_fedavg."
            )
        if aggregation.clip_mad_multiplier < 0:
            raise ValueError(
                "defense.aggregation.clip_mad_multiplier cannot be negative."
            )
        if aggregation.min_clip_norm <= 0:
            raise ValueError(
                "defense.aggregation.min_clip_norm must be positive."
            )
        if aggregation.risk_weight_power < 0:
            raise ValueError(
                "defense.aggregation.risk_weight_power cannot be negative."
            )
        if not 0 < aggregation.max_client_weight_fraction <= 1:
            raise ValueError(
                "defense.aggregation.max_client_weight_fraction must be in "
                "(0, 1]."
            )

        for reward_name, reward_config in (
            ("risk_reward", defense.risk_reward),
            ("phase_reward", defense.phase_reward),
        ):
            for key, value in vars(reward_config).items():
                if value < 0:
                    raise ValueError(
                        f"defense.{reward_name}.{key} cannot be negative."
                    )

        for name, agent in (
            ("risk_agent", defense.risk_agent),
            ("phase_agent", defense.phase_agent),
        ):
            agent.network_type = agent.network_type.strip().lower()
            if agent.network_type not in Q_NETWORKS:
                raise ValueError(
                    f"defense.{name}.network_type must be one of {sorted(Q_NETWORKS)}."
                )
            if agent.network_type != "gru":
                q = agent.quantum
                q.recurrent_type = q.recurrent_type.strip().lower()
                q.backend = q.backend.strip().lower()
                q.diff_method = q.diff_method.strip().lower()
                q.embedding_rotation = q.embedding_rotation.strip().upper()
                q.entangling_gate = q.entangling_gate.strip().upper()
                q.batch_mode = q.batch_mode.strip().lower()
                if q.n_qubits < 2 or q.n_layers <= 0 or q.lstm_layers <= 0:
                    raise ValueError(f"defense.{name}.quantum dimensions must be positive, n_qubits >= 2.")
                if q.recurrent_type not in {"gru", "lstm"}:
                    raise ValueError(f"defense.{name}.quantum.recurrent_type must be gru or lstm.")
                if not 0 <= q.lstm_dropout < 1:
                    raise ValueError(f"defense.{name}.quantum.lstm_dropout must be in [0, 1).")
                if q.backend not in {"auto", "lightning.gpu", "lightning.qubit", "default.qubit", "default.mixed"}:
                    raise ValueError(f"defense.{name}.quantum.backend is unsupported: {q.backend}.")
                if q.diff_method not in {"auto", "adjoint", "parameter-shift", "backprop"}:
                    raise ValueError(f"defense.{name}.quantum.diff_method is unsupported: {q.diff_method}.")
                if (agent.network_type in HYBRID_Q_NETWORKS
                        and q.backend == "lightning.gpu" and q.diff_method == "backprop"):
                    raise ValueError(f"defense.{name}: lightning.gpu does not support backprop; use adjoint or auto.")
                if q.embedding_rotation not in {"X", "Y", "Z"}:
                    raise ValueError(f"defense.{name}.quantum.embedding_rotation must be X, Y or Z.")
                if q.entangling_gate not in {"CNOT", "CZ"}:
                    raise ValueError(f"defense.{name}.quantum.entangling_gate must be CNOT or CZ.")
                if q.batch_mode not in {"per_sample", "broadcast"}:
                    raise ValueError(f"defense.{name}.quantum.batch_mode must be per_sample or broadcast.")
                if q.entanglement_ranges and (
                    len(q.entanglement_ranges) != q.n_layers
                    or any(not isinstance(r, int) or r <= 0 or r >= q.n_qubits
                           for r in q.entanglement_ranges)
                ):
                    raise ValueError(
                        f"defense.{name}.quantum.entanglement_ranges must be empty "
                        "or contain one integer from 1 to n_qubits-1 per quantum layer."
                    )
                if not (math.isfinite(q.init_low) and math.isfinite(q.init_high)
                        and q.init_high > q.init_low):
                    raise ValueError(f"defense.{name}.quantum weight init bounds are invalid.")
                if q.syndrome_embed_dim <= 0:
                    raise ValueError(f"defense.{name}.quantum.syndrome_embed_dim must be positive.")
                if not (math.isfinite(q.angle_scale) and q.angle_scale > 0):
                    raise ValueError(f"defense.{name}.quantum.angle_scale must be positive.")
                if not (math.isfinite(q.quantum_lr_scale) and q.quantum_lr_scale > 0):
                    raise ValueError(f"defense.{name}.quantum.quantum_lr_scale must be positive.")
                if not (math.isfinite(q.output_scale_lr_scale) and q.output_scale_lr_scale > 0):
                    raise ValueError(f"defense.{name}.quantum.output_scale_lr_scale must be positive.")
                if not (math.isfinite(q.output_scale_weight_decay) and q.output_scale_weight_decay >= 0):
                    raise ValueError(f"defense.{name}.quantum.output_scale_weight_decay cannot be negative.")
                if not (math.isfinite(q.depolarizing_noise) and 0.0 <= q.depolarizing_noise <= 0.5):
                    raise ValueError(f"defense.{name}.quantum.depolarizing_noise must be in [0, 0.5].")
                if q.shots is not None and (isinstance(q.shots, bool) or not isinstance(q.shots, int) or q.shots <= 0):
                    raise ValueError(f"defense.{name}.quantum.shots must be null or a positive integer.")
                if agent.network_type in {"gru_quantum_q", "qks_features"}:
                    if q.recurrent_type != "gru" or q.lstm_layers != 1 or q.use_dueling or q.use_residual:
                        raise ValueError(f"defense.{name}: use a single GRU without dueling/residual heads.")
                    if q.shots is not None or q.depolarizing_noise:
                        raise ValueError(f"defense.{name}: these methods use exact expectations (shots=null, noise=0).")
                    if agent.network_type == "gru_quantum_q":
                        if q.embedding_rotation != "X" or q.entangling_gate != "CZ":
                            raise ValueError(f"defense.{name}: gru_quantum_q uses RX encoding and CZ gates.")
                        actions = 5 if name == "risk_agent" else 2
                        if q.n_qubits != actions:
                            raise ValueError(f"defense.{name}: gru_quantum_q requires one qubit per action ({actions}).")
                        if q.use_syndrome_split or q.use_x_observables or q.use_zz_observables:
                            raise ValueError(f"defense.{name}: use the full GRU input and only Z readout for gru_quantum_q.")
                        if q.backend.startswith("lightning.") and q.diff_method == "backprop":
                            raise ValueError(f"defense.{name}: use adjoint or auto for lightning.")
                    else:
                        if q.n_qubits != 4 or q.n_layers != 1 or q.backend != "default.qubit":
                            raise ValueError(f"defense.{name}: Wilson P4 uses four qubits, one layer and default.qubit.")
                        if q.data_reuploading or q.use_x_observables or q.use_zz_observables:
                            raise ValueError(f"defense.{name}: Wilson P4 uses one encoding and only Z readout.")
                        if q.batch_mode != "broadcast":
                            raise ValueError(f"defense.{name}: Wilson P4 batches its maps using broadcast.")
                        if type(q.qks_episodes) is not int or q.qks_episodes < 1:
                            raise ValueError(f"defense.{name}: qks_episodes must be a positive integer.")
                        if q.embedding_rotation != "X" or q.entangling_gate != "CNOT" or q.entanglement_ranges:
                            raise ValueError(f"defense.{name}: Wilson P4 uses RX and a fixed CNOT layout.")
                if agent.network_type == "quantum_features":
                    if q.depolarizing_noise and q.backend != "default.mixed":
                        raise ValueError(
                            f"defense.{name}: noisy quantum features require default.mixed."
                        )
                    if q.embedding_rotation == "Z" and (q.n_layers == 1 or not q.data_reuploading):
                        raise ValueError(
                            f"defense.{name}: a single initial Z embedding cannot encode "
                            "observations on the zero state. Use X or Y."
                        )
                if agent.network_type in QUANTUM_NETWORKS and q.backend == "lightning.gpu":
                    if not str(agent.device).startswith("cuda"):
                        raise ValueError(
                            f"defense.{name}: lightning.gpu requires agent.device=cuda or cuda:0."
                        )
                    if str(agent.device).startswith("cuda:") and str(agent.device) != "cuda:0":
                        raise ValueError(
                            f"defense.{name}: use cuda:0 for lightning.gpu + Torch on the same "
                            "visible GPU. To choose physical GPU 1, set CUDA_VISIBLE_DEVICES=1 "
                            "and continue using device=cuda:0."
                        )
            if agent.hidden_size <= 0 or agent.learning_rate <= 0:
                raise ValueError(
                    f"defense.{name} hidden_size and learning_rate "
                    "must be positive."
                )
            if not 0 <= agent.gamma <= 1:
                raise ValueError(f"defense.{name}.gamma must be in [0, 1].")
            if not 0 <= agent.target_tau <= 1:
                raise ValueError(f"defense.{name}.target_tau must be in [0, 1].")
            if not (0 <= agent.per_alpha <= 1 and 0 <= agent.per_beta_start <= 1):
                raise ValueError(f"defense.{name} PER alpha/beta must be in [0, 1].")
            if agent.per_beta_steps <= 0 or agent.per_epsilon <= 0:
                raise ValueError(f"defense.{name}.per_beta_steps and per_epsilon must be positive.")
            if (
                agent.replay_capacity <= 0
                or agent.batch_size <= 0
                or agent.warmup_transitions < 0
                or agent.train_every <= 0
                or agent.target_sync_interval <= 0
                or agent.epsilon_decay_steps <= 0
            ):
                raise ValueError(
                    f"defense.{name} replay and schedule values are invalid."
                )
            if (
                agent.batch_size > agent.replay_capacity
                or agent.warmup_transitions > agent.replay_capacity
            ):
                raise ValueError(
                    f"defense.{name} batch_size and warmup_transitions "
                    "cannot exceed replay_capacity."
                )
            if not (
                0
                <= agent.epsilon_end
                <= agent.epsilon_start
                <= 1
            ):
                raise ValueError(
                    f"defense.{name} epsilon values must satisfy "
                    "0 <= end <= start <= 1."
                )
            if agent.gradient_clip_norm < 0:
                raise ValueError(
                    f"defense.{name}.gradient_clip_norm cannot be negative."
                )

    def _validate_attacks(self) -> None:
        if not self.attacks.enabled:
            return
        if not self.attacks.groups:
            raise ValueError(
                "attacks.enabled is true but attacks.groups is empty."
            )

        success = self.attacks.success
        if success.accuracy_drop_threshold < 0:
            raise ValueError(
                "attacks.success.accuracy_drop_threshold must be non-negative."
            )
        if success.perplexity_ratio_threshold < 1:
            raise ValueError(
                "attacks.success.perplexity_ratio_threshold must be at least 1."
            )
        if not 0 <= success.backdoor_asr_threshold <= 1:
            raise ValueError(
                "attacks.success.backdoor_asr_threshold must be in [0, 1]."
            )

        valid_types = {
            "data_poisoning",
            "model_poisoning",
            "backdoor_poisoning",
            "mts_mtba",
        }
        valid_data_strategies = {"label_flip", "token_corruption"}
        valid_model_strategies = {
            "sign_flip",
            "scaling",
            "model_replacement",
            "random_noise",
            "gaussian_noise",
            "lie",
            "min_max",
            "min_sum",
            "opt_fang",
            "poisonedfl",
        }
        valid_positions = {"prefix", "suffix", "random"}
        names = set()
        explicit_clients = set()

        for group in self.attacks.groups:
            group.name = group.name.strip()
            if not group.name:
                raise ValueError("Every attack group needs a non-empty name.")
            if group.name in names:
                raise ValueError(f"Duplicate attack group name: {group.name}")
            names.add(group.name)

            group.attack_type = group.attack_type.strip().lower()
            if group.attack_type not in valid_types:
                raise ValueError(
                    f"Unsupported attack type: {group.attack_type}"
                )
            group.selection = group.selection.strip().lower()
            if group.selection not in {"first", "random"}:
                raise ValueError(
                    f"Attack group {group.name}: selection must be first or random."
                )
            if group.client_ids and group.num_clients:
                raise ValueError(
                    f"Attack group {group.name}: use client_ids or num_clients, "
                    "not both."
                )
            if not group.client_ids and group.num_clients <= 0:
                raise ValueError(
                    f"Attack group {group.name}: configure client_ids or a "
                    "positive num_clients."
                )
            if group.num_clients < 0:
                raise ValueError(
                    f"Attack group {group.name}: num_clients cannot be negative."
                )
            for client_id in group.client_ids:
                if not 0 <= client_id < self.federation.num_clients:
                    raise ValueError(
                        f"Attack group {group.name}: client id {client_id} "
                        "is outside [0, num_clients)."
                    )
                if client_id in explicit_clients:
                    raise ValueError(
                        f"Client {client_id} belongs to multiple attack groups."
                    )
                explicit_clients.add(client_id)

            schedule = group.schedule
            if schedule.start_round <= 0:
                raise ValueError(
                    f"Attack group {group.name}: start_round must be positive."
                )
            if (
                schedule.end_round is not None
                and schedule.end_round < schedule.start_round
            ):
                raise ValueError(
                    f"Attack group {group.name}: end_round precedes start_round."
                )
            if schedule.every_n_rounds <= 0:
                raise ValueError(
                    f"Attack group {group.name}: every_n_rounds must be positive."
                )
            if not 0 <= schedule.activation_probability <= 1:
                raise ValueError(
                    f"Attack group {group.name}: activation_probability must "
                    "be in [0, 1]."
                )

            data_attack = group.data_poisoning
            data_attack.strategy = data_attack.strategy.strip().lower()
            if data_attack.strategy not in valid_data_strategies:
                raise ValueError(
                    f"Attack group {group.name}: unsupported data strategy "
                    f"{data_attack.strategy}."
                )
            if not 0 <= data_attack.poison_fraction <= 1:
                raise ValueError(
                    f"Attack group {group.name}: poison_fraction must be in [0, 1]."
                )
            if not 0 <= data_attack.token_fraction <= 1:
                raise ValueError(
                    f"Attack group {group.name}: token_fraction must be in [0, 1]."
                )
            if (
                group.attack_type == "data_poisoning"
                and data_attack.strategy == "label_flip"
                and self.model.name != "BERT"
            ):
                raise ValueError(
                    "label_flip data poisoning is only supported for BERT; "
                    "use token_corruption for GPT2/T5."
                )

            model_attack = group.model_poisoning
            model_attack.strategy = model_attack.strategy.strip().lower()
            if model_attack.strategy not in valid_model_strategies:
                raise ValueError(
                    f"Attack group {group.name}: unsupported model strategy "
                    f"{model_attack.strategy}."
                )
            if model_attack.scale_factor < 0 or model_attack.noise_std < 0:
                raise ValueError(
                    f"Attack group {group.name}: scale_factor and noise_std "
                    "must be non-negative."
                )
            if (
                model_attack.search_steps <= 0
                or model_attack.max_search_scale <= 0
            ):
                raise ValueError(
                    f"Attack group {group.name}: adaptive search parameters "
                    "must be positive."
                )
            if not (
                0 < model_attack.poisonedfl_min_c <= model_attack.poisonedfl_initial_c
            ):
                raise ValueError(
                    f"Attack group {group.name}: poisonedfl_min_c must be "
                    "positive and less than or equal to poisonedfl_initial_c."
                )
            if not (
                0 < model_attack.poisonedfl_shrink < 1
            ):
                raise ValueError(
                    f"Attack group {group.name}: poisonedfl_shrink must be "
                    "in (0, 1)."
                )
            if (
                type(model_attack.poisonedfl_feedback_every) is not int
                or model_attack.poisonedfl_feedback_every <= 0
            ):
                raise ValueError(
                    f"Attack group {group.name}: poisonedfl_feedback_every "
                    "must be a positive integer."
                )
            if not 0 < model_attack.poisonedfl_p_value < 1:
                raise ValueError(
                    f"Attack group {group.name}: poisonedfl_p_value must be "
                    "in (0, 1)."
                )

            backdoor = group.backdoor
            backdoor.position = backdoor.position.strip().lower()
            if backdoor.position not in valid_positions:
                raise ValueError(
                    f"Attack group {group.name}: backdoor position must be "
                    "prefix, suffix, or random."
                )
            if not 0 <= backdoor.poison_fraction <= 1:
                raise ValueError(
                    f"Attack group {group.name}: poison_fraction must be in [0, 1]."
                )
            if group.attack_type == "backdoor_poisoning":
                if not backdoor.trigger_text:
                    raise ValueError(
                        f"Attack group {group.name}: trigger_text cannot be empty."
                    )
                if self.model.name == "BERT":
                    if backdoor.target_label is None:
                        raise ValueError(
                            f"Attack group {group.name}: BERT backdoors need "
                            "target_label."
                        )
                    if not 0 <= backdoor.target_label < 4:
                        raise ValueError(
                            f"Attack group {group.name}: target_label must be "
                            "in [0, 4) for AG News."
                        )
                elif not backdoor.target_text:
                    raise ValueError(
                        f"Attack group {group.name}: GPT2/T5 backdoors need "
                        "target_text."
                    )

            if group.attack_type == "mts_mtba":
                if self.model.name != "T5" or self.data.name not in {"MTS", "MEDDIALOG"}:
                    raise ValueError(
                        f"Attack group {group.name}: mts_mtba is only "
                        "supported for T5/MTS or T5/MEDDIALOG."
                    )
                mtba = group.mts_mtba
                if not 0 <= mtba.poison_fraction <= 1:
                    raise ValueError(
                        f"Attack group {group.name}: mts_mtba "
                        "poison_fraction must be in [0, 1]."
                    )
                if not mtba.dialogue_prefix.strip():
                    raise ValueError(
                        f"Attack group {group.name}: mts_mtba "
                        "dialogue_prefix cannot be empty."
                    )
                if len(mtba.scenarios) < 2:
                    raise ValueError(
                        f"Attack group {group.name}: mts_mtba requires "
                        "at least two trigger/target scenarios."
                    )
                scenario_names = set()
                scenario_triggers = set()
                total_probability = 0.0
                for scenario in mtba.scenarios:
                    scenario.name = scenario.name.strip()
                    scenario.trigger_text = scenario.trigger_text.strip()
                    scenario.target_text = scenario.target_text.strip()
                    if (
                        not scenario.name
                        or not scenario.trigger_text
                        or not scenario.target_text
                    ):
                        raise ValueError(
                            f"Attack group {group.name}: every mts_mtba "
                            "scenario needs name, trigger_text and target_text."
                        )
                    if (
                        scenario.name in scenario_names
                        or scenario.trigger_text in scenario_triggers
                    ):
                        raise ValueError(
                            f"Attack group {group.name}: mts_mtba scenario "
                            "names and triggers must be unique."
                        )
                    if scenario.probability < 0:
                        raise ValueError(
                            f"Attack group {group.name}: mts_mtba scenario "
                            "probability cannot be negative."
                        )
                    scenario_names.add(scenario.name)
                    scenario_triggers.add(scenario.trigger_text)
                    total_probability += scenario.probability
                if total_probability <= 0:
                    raise ValueError(
                        f"Attack group {group.name}: mts_mtba scenario "
                        "probabilities must have a positive sum."
                    )

        total_requested = sum(
            len(group.client_ids) if group.client_ids else group.num_clients
            for group in self.attacks.groups
        )
        if total_requested > self.federation.num_clients:
            raise ValueError(
                "Attack groups request more distinct clients than num_clients."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dataclass_from_dict(cls, values: dict[str, Any]):
    return cls(**values)


def _set_dotted_value(tree: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cursor = tree
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[keys[-1]] = value


def _parse_override(raw: str) -> tuple[str, Any]:
    if "=" not in raw:
        raise ValueError(f"Override must use key=value, got: {raw}")
    key, value = raw.split("=", 1)
    return key.strip(), yaml.safe_load(value)


def _resolve_local_path(raw: str, base_dir: Path, allow_identifier: bool = False) -> str:
    raw = str(raw).strip()
    if not raw:
        return raw
    if raw.startswith(("http://", "https://")):
        return raw
    expanded = Path(raw).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    candidate = (base_dir / expanded).resolve()
    if candidate.exists() or not allow_identifier:
        return str(candidate)
    # A tokenizer value such as "gpt2" or "bert-base-cased" may be an identifier.
    return raw


def _parse_attacks_config(raw: dict[str, Any]) -> AttacksConfig:
    groups = []
    for group_raw in raw.get("groups", []):
        schedule = _dataclass_from_dict(
            AttackScheduleConfig,
            group_raw.get("schedule", {}),
        )
        data_poisoning = _dataclass_from_dict(
            DataPoisoningConfig,
            group_raw.get("data_poisoning", {}),
        )
        model_poisoning = _dataclass_from_dict(
            ModelPoisoningConfig,
            group_raw.get("model_poisoning", {}),
        )
        backdoor = _dataclass_from_dict(
            BackdoorPoisoningConfig,
            group_raw.get("backdoor", {}),
        )
        mtba_raw = group_raw.get("mts_mtba", {})
        mtba_scenarios = [
            _dataclass_from_dict(MTSMTBAScenarioConfig, scenario)
            for scenario in mtba_raw.get(
                "scenarios",
                [
                    asdict(scenario)
                    for scenario in _default_mts_mtba_scenarios()
                ],
            )
        ]
        mtba_values = {
            key: value
            for key, value in mtba_raw.items()
            if key != "scenarios"
        }
        mts_mtba = MTSMTBAConfig(
            **mtba_values,
            scenarios=mtba_scenarios,
        )
        group_values = {
            key: value
            for key, value in group_raw.items()
            if key
            not in {
                "schedule",
                "data_poisoning",
                "model_poisoning",
                "backdoor",
                "mts_mtba",
            }
        }
        groups.append(
            AttackGroupConfig(
                **group_values,
                schedule=schedule,
                data_poisoning=data_poisoning,
                model_poisoning=model_poisoning,
                backdoor=backdoor,
                mts_mtba=mts_mtba,
            )
        )

    success = _dataclass_from_dict(
        AttackSuccessConfig,
        raw.get("success", {}),
    )
    return AttacksConfig(
        enabled=raw.get("enabled", False),
        evaluate_benign_reference=raw.get(
            "evaluate_benign_reference",
            True,
        ),
        groups=groups,
        success=success,
    )


def _parse_defense_config(raw: dict[str, Any]) -> DefenseConfig:
    paper = _dataclass_from_dict(PaperBaselineConfig, raw.get("paper", {}))
    features = _dataclass_from_dict(
        DefenseFeatureConfig,
        raw.get("features", {}),
    )
    streaming = _dataclass_from_dict(
        StreamingDefenseConfig,
        raw.get("streaming", {}),
    )
    baseline = _dataclass_from_dict(
        BaselineDefenseConfig,
        raw.get("baseline", {}),
    )
    calibration = _dataclass_from_dict(
        RiskCalibrationConfig,
        raw.get("calibration", {}),
    )
    aggregation = _dataclass_from_dict(
        RobustAggregationConfig,
        raw.get("aggregation", {}),
    )
    # Important: nested quantum settings must be converted to a dataclass;
    # leaving them as raw dicts would break attribute access in the agent.
    def parse_q_agent(agent_raw: dict[str, Any]) -> RecurrentDQNConfig:
        settings = dict(agent_raw)
        quantum_settings = settings.pop("quantum", {})
        return RecurrentDQNConfig(
            **settings,
            quantum=QuantumQConfig(**quantum_settings),
        )

    risk_agent = parse_q_agent(raw.get("risk_agent", {}))
    phase_agent = parse_q_agent({"network_type": "gru", **raw.get("phase_agent", {})})
    risk_reward = _dataclass_from_dict(
        RiskRewardConfig,
        raw.get("risk_reward", {}),
    )
    phase_reward = _dataclass_from_dict(
        PhaseRewardConfig,
        raw.get("phase_reward", {}),
    )
    values = {
        key: value
        for key, value in raw.items()
        if key
        not in {
            "paper",
            "features",
            "streaming",
            "baseline",
            "calibration",
            "aggregation",
            "risk_agent",
            "phase_agent",
            "risk_reward",
            "phase_reward",
        }
    }
    return DefenseConfig(
        **values,
        paper=paper,
        features=features,
        streaming=streaming,
        baseline=baseline,
        calibration=calibration,
        aggregation=aggregation,
        risk_agent=risk_agent,
        phase_agent=phase_agent,
        risk_reward=risk_reward,
        phase_reward=phase_reward,
    )


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        if config_path.suffix.lower() == ".json":
            raw = json.load(handle)
        else:
            raw = yaml.safe_load(handle) or {}

    raw = copy.deepcopy(raw)
    for item in overrides or []:
        key, value = _parse_override(item)
        _set_dotted_value(raw, key, value)

    experiment = _dataclass_from_dict(ExperimentMeta, raw.get("experiment", {}))

    model_raw = raw.get("model", {})
    lora = _dataclass_from_dict(LoRAConfig, model_raw.get("lora", {}))
    model_values = {k: v for k, v in model_raw.items() if k != "lora"}
    model = ModelConfig(**model_values, lora=lora)

    paths = _dataclass_from_dict(PathsConfig, raw.get("paths", {}))
    data = _dataclass_from_dict(DataConfig, raw.get("data", {}))

    federation_raw = raw.get("federation", {})
    if "clients_per_round" in federation_raw:
        raise ValueError(
            "federation.clients_per_round has been removed; every global "
            "round now uses all federation.num_clients."
        )
    non_iid = _dataclass_from_dict(
        NonIIDConfig,
        federation_raw.get("non_iid", {}),
    )
    federation_values = {
        k: v for k, v in federation_raw.items() if k != "non_iid"
    }
    federation = FederationConfig(**federation_values, non_iid=non_iid)

    training_raw = raw.get("training", {})
    if "local_steps" in training_raw:
        raise ValueError(
            "training.local_steps has been replaced by training.local_epochs; "
            "each local epoch now consumes the client's entire partition."
        )
    training = _dataclass_from_dict(TrainingConfig, training_raw)
    communication = _dataclass_from_dict(
        CommunicationConfig,
        raw.get("communication", {}),
    )
    phase_switch = _dataclass_from_dict(
        PhaseSwitchConfig,
        raw.get("phase_switch", {}),
    )
    attacks = _parse_attacks_config(raw.get("attacks", {}))
    defense = _parse_defense_config(raw.get("defense", {}))
    benchmark = _dataclass_from_dict(BenchmarkConfig, raw.get("benchmark", {}))

    base_dir = config_path.parent
    paths.model_checkpoint = _resolve_local_path(
        paths.model_checkpoint,
        base_dir,
        allow_identifier=model.name.upper() == "T5",
    )
    paths.model_name_or_path = _resolve_local_path(
        paths.model_name_or_path,
        base_dir,
        allow_identifier=True,
    )
    paths.dataset_dir = _resolve_local_path(
        paths.dataset_dir,
        base_dir,
        allow_identifier=data.name.upper() in {"MTS", "MEDDIALOG"},
    )
    paths.output_dir = _resolve_local_path(paths.output_dir, base_dir)
    paths.tokenizer_name_or_path = _resolve_local_path(
        paths.tokenizer_name_or_path,
        base_dir,
        allow_identifier=True,
    )
    defense.checkpoint_path = _resolve_local_path(
        defense.checkpoint_path,
        base_dir,
    )

    config = ExperimentConfig(
        experiment=experiment,
        model=model,
        paths=paths,
        data=data,
        federation=federation,
        training=training,
        communication=communication,
        phase_switch=phase_switch,
        attacks=attacks,
        defense=defense,
        benchmark=benchmark,
    )
    config.validate()
    return config
