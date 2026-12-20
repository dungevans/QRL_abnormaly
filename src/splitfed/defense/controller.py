from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any

import numpy as np

from src.splitfed.attacks.model import State, delta_l2_norm, state_delta
from src.splitfed.config import ExperimentConfig
from src.splitfed.defense.features import (
    state_update_features,
    vectorize_features,
)
from src.splitfed.defense.rl import RecurrentDQNAgent


class ClientCluster(str, Enum):
    TRUSTED = "trusted"
    PROBATION = "probation"
    QUARANTINE = "quarantine"


class TrainingPhase(str, Enum):
    DETECTION = "D"
    FULL = "F"


class RiskAction(IntEnum):
    ALLOW = 0
    FORWARD_ONLY = 1
    AUDIT = 2
    QUARANTINE = 3
    RESET = 4


RISK_ACTION_NAMES = {
    RiskAction.ALLOW: "allow",
    RiskAction.FORWARD_ONLY: "forward_only",
    RiskAction.AUDIT: "audit",
    RiskAction.QUARANTINE: "quarantine",
    RiskAction.RESET: "reset",
}

SYNDROME_CONTEXT_FEATURES = frozenset({
    "cluster_is_trusted",
    "cluster_is_probation",
    "cluster_is_quarantine",
    "phase_is_full",
    "previous_risk_score",
})


@dataclass
class PendingTransition:
    sequence: np.ndarray
    action: int
    reward: float


@dataclass
class ClientDefenseState:
    cluster: ClientCluster = ClientCluster.PROBATION
    safe_streak: int = 0
    windows_seen: int = 0
    last_risk_score: float = 0.5
    last_action: str = "audit"
    safe_baseline_windows_by_phase: dict[str, int] = field(
        default_factory=dict
    )
    ema_features_by_phase: dict[str, np.ndarray] = field(default_factory=dict)
    observation_history: deque[np.ndarray] = field(default_factory=deque)
    pending: PendingTransition | None = None


@dataclass
class DefenseDecision:
    client_id: int
    action: RiskAction
    action_name: str
    policy_source: str
    cluster_before: ClientCluster
    cluster_after: ClientCluster
    phase: TrainingPhase
    commit_trusted: bool
    forward_only_commit: bool
    route_quarantine: bool
    reset_client: bool
    risk_score: float
    risk_uncertainty: float
    anomaly_score: float
    self_history_drift: float
    cluster_consensus_drift: float
    anchor_degradation: float
    protocol_violation: float
    reward: float
    q_values: list[float]
    observation: list[float]
    observation_names: list[str]
    agent_loss: float
    is_malicious: bool
    quantum_features: dict[str, float] = field(default_factory=dict)

    def trace_row(self, round_index: int) -> dict[str, Any]:
        return {
            "round": round_index,
            "client_id": self.client_id,
            "phase": self.phase.value,
            "cluster_before": self.cluster_before.value,
            "cluster_after": self.cluster_after.value,
            "action": self.action_name,
            "policy_source": self.policy_source,
            "commit_trusted": self.commit_trusted,
            "forward_only_commit": self.forward_only_commit,
            "route_quarantine": self.route_quarantine,
            "reset_client": self.reset_client,
            "risk_score": self.risk_score,
            "risk_uncertainty": self.risk_uncertainty,
            "anomaly_score": self.anomaly_score,
            "self_history_drift": self.self_history_drift,
            "cluster_consensus_drift": self.cluster_consensus_drift,
            "anchor_degradation": self.anchor_degradation,
            "protocol_violation": self.protocol_violation,
            "reward": self.reward,
            "q_values": self.q_values,
            "agent_loss": self.agent_loss,
            "is_malicious": self.is_malicious,
            **{
                f"q_{RISK_ACTION_NAMES[action]}": self.q_values[int(action)]
                for action in RiskAction
            },
            **{
                f"obs_{name}": value
                for name, value in zip(
                    self.observation_names,
                    self.observation,
                )
            },
            **{f"qfeat_{name}": value for name, value in self.quantum_features.items()},
        }


class RunningNormalizer:
    def __init__(self, dimension: int):
        self.count = 0
        self.mean = np.zeros(dimension, dtype=np.float64)
        self.m2 = np.zeros(dimension, dtype=np.float64)

    @property
    def standard_deviation(self) -> np.ndarray:
        if self.count < 2:
            return np.ones_like(self.mean)
        return np.sqrt(np.maximum(self.m2 / (self.count - 1), 1e-6))

    def update(self, value: np.ndarray) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta_two = value - self.mean
        self.m2 += delta * delta_two

    def normalize(self, value: np.ndarray) -> np.ndarray:
        normalized = (value - self.mean) / self.standard_deviation
        return np.clip(normalized, -10.0, 10.0).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "dimension": int(self.mean.size),
            "count": self.count,
            "mean": self.mean.copy(),
            "m2": self.m2.copy(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> RunningNormalizer:
        mean = np.asarray(state["mean"], dtype=np.float64)
        dimension = int(state.get("dimension", mean.size))
        if mean.size != dimension:
            raise ValueError(
                "Invalid normalizer checkpoint: dimension does not match mean."
            )
        normalizer = cls(dimension)
        normalizer.count = int(state.get("count", 0))
        normalizer.mean = mean.copy()
        normalizer.m2 = np.asarray(
            state.get("m2", np.zeros(dimension)), dtype=np.float64
        ).copy()
        if normalizer.m2.size != dimension:
            raise ValueError(
                "Invalid normalizer checkpoint: dimension does not match m2."
            )
        return normalizer


def _pending_state(pending: PendingTransition | None) -> dict | None:
    if pending is None:
        return None
    return {
        "sequence": pending.sequence.copy(),
        "action": pending.action,
        "reward": pending.reward,
    }


def _restore_pending(state: dict | None) -> PendingTransition | None:
    if state is None:
        return None
    return PendingTransition(
        sequence=np.asarray(state["sequence"], dtype=np.float32).copy(),
        action=int(state["action"]),
        reward=float(state["reward"]),
    )


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def _ranking_metrics(
    labels: list[int],
    scores: list[float],
) -> dict[str, float]:
    """Return dependency-free ranking and calibration metrics."""
    positives = [score for label, score in zip(labels, scores) if label]
    negatives = [score for label, score in zip(labels, scores) if not label]
    auroc = float("nan")
    if positives and negatives:
        wins = sum(
            1.0 if positive > negative else 0.5 if positive == negative else 0.0
            for positive in positives
            for negative in negatives
        )
        auroc = wins / (len(positives) * len(negatives))

    auprc = float("nan")
    if positives:
        ranked = sorted(
            zip(scores, labels),
            key=lambda item: item[0],
            reverse=True,
        )
        true_positives = 0
        precision_at_positive = []
        for rank, (_, label) in enumerate(ranked, start=1):
            if label:
                true_positives += 1
                precision_at_positive.append(true_positives / rank)
        auprc = float(np.mean(precision_at_positive))

    if not labels:
        return {
            "auroc": auroc,
            "auprc": auprc,
            "brier": float("nan"),
            "ece": float("nan"),
        }

    score_array = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    label_array = np.asarray(labels, dtype=np.float64)
    brier = float(np.mean((score_array - label_array) ** 2))
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        if upper >= 1.0:
            mask = (score_array >= lower) & (score_array <= upper)
        else:
            mask = (score_array >= lower) & (score_array < upper)
        if np.any(mask):
            ece += float(mask.mean()) * abs(
                float(score_array[mask].mean())
                - float(label_array[mask].mean())
            )
    return {"auroc": auroc, "auprc": auprc, "brier": brier, "ece": ece}


def _pad_history(
    history: deque[np.ndarray],
    length: int,
    dimension: int,
) -> np.ndarray:
    values = list(history)[-length:]
    if not values:
        return np.zeros((length, dimension), dtype=np.float32)
    padding = [
        np.zeros(dimension, dtype=np.float32)
        for _ in range(length - len(values))
    ]
    return np.stack([*padding, *values]).astype(np.float32)


def server_only_state(shadow_state: State, base_state: State) -> State:
    return {
        key: (
            shadow_state[key]
            if key.startswith("server.")
            else base_state[key]
        ).detach().cpu().clone()
        for key in base_state
    }


class HierarchicalDefenseController:
    def __init__(
        self,
        config: ExperimentConfig,
        initial_state: State,
    ):
        self.config = config
        self.defense = config.defense
        self.enabled = self.defense.enabled and self.defense.method == "hierarchical"
        self._rng = np.random.default_rng(config.experiment.seed + 3307)
        self.quarantine_state = {
            key: value.detach().cpu().clone()
            for key, value in initial_state.items()
        }
        self.clients = {
            client_id: ClientDefenseState(
                observation_history=deque(
                    maxlen=self.defense.features.history_length
                )
            )
            for client_id in range(config.federation.num_clients)
        }
        self._risk_feature_order: list[str] | None = None
        self._risk_normalizer: RunningNormalizer | None = None
        self._behavior_normalizers: dict[str, RunningNormalizer] = {}
        self.risk_agent: RecurrentDQNAgent | None = None
        self._trusted_feature_history: dict[str, deque[np.ndarray]] = {
            phase.value: deque(
                maxlen=self.defense.features.centroid_history
            )
            for phase in TrainingPhase
        }
        self._phase_history: deque[np.ndarray] = deque(
            maxlen=self.defense.features.history_length
        )
        self._phase_feature_order: list[str] | None = None
        self._phase_normalizer: RunningNormalizer | None = None
        self.phase_agent: RecurrentDQNAgent | None = None
        self._phase_pending: PendingTransition | None = None
        self._current_phase_sequence: np.ndarray | None = None
        self._current_phase_action = 0
        self._current_phase = TrainingPhase.DETECTION
        self._phase_dwell = 0
        self._full_phase_recent: deque[int] = deque(maxlen=10)
        self._client_staleness = 0
        self._last_round_context: dict[str, Any] = {}
        self._first_attack_round: dict[int, int] = {}
        self._first_detection_round: dict[int, int] = {}
        self._first_attack_window: dict[int, int] = {}
        self._first_detection_window: dict[int, int] = {}
        self._window_counter = 0
        self.cumulative_contamination_budget = 0.0
        self.total_shadow_commits = 0
        self.total_shadow_rollbacks = 0
        self.total_quarantine_routes = 0
        self.last_phase_reward = float("nan")
        self.trace: list[dict[str, Any]] = []
        self._round_decisions: list[DefenseDecision] = []
        self._detection_labels: list[int] = []
        self._detection_scores: list[float] = []

    def cluster_for(self, client_id: int) -> ClientCluster:
        if not self.enabled:
            return ClientCluster.TRUSTED
        return self.clients[client_id].cluster

    def base_state_for(self, client_id: int, trusted_state: State) -> State:
        if self.cluster_for(client_id) == ClientCluster.QUARANTINE:
            return self.quarantine_state
        return trusted_state

    def start_round(
        self,
        round_index: int,
        previous_row: dict | None,
    ) -> TrainingPhase:
        if not self.enabled:
            return TrainingPhase.FULL
        if self.defense.phase_mode == "fixed_schedule":
            # Rounds are numbered from 1. Periodic checks use absolute round
            # numbers. phase_for_client still restricts untrusted clients to D.
            detection = (round_index <= self.defense.initial_detection_rounds
                         or round_index % self.defense.detection_round_every == 0)
            phase = TrainingPhase.DETECTION if detection else TrainingPhase.FULL
            self._phase_dwell = self._phase_dwell + 1 if phase == self._current_phase else 1
            self._current_phase = phase
            self._current_phase_action = int(not detection)
            self._current_phase_sequence = None
            self._phase_pending = None
            self._last_round_context["phase_policy_source"] = "fixed_schedule"
            return phase
        if self.defense.phase_mode == "deferred_round":
            self._current_phase = TrainingPhase.DETECTION
            self._current_phase_action = 0
            self._current_phase_sequence = None
            self._phase_pending = None
            self._last_round_context["phase_policy_source"] = "fixed_deferred_round"
            return TrainingPhase.DETECTION
        
        phase_features = self._phase_features(previous_row)
        if self._phase_feature_order is None:
            self._phase_feature_order = sorted(phase_features)
        raw = np.asarray(
            [phase_features.get(key, 0.0) for key in self._phase_feature_order],
            dtype=np.float32,
        )
        if self._phase_normalizer is None:
            self._phase_normalizer = RunningNormalizer(len(raw))
        if self.phase_agent is None:
            self.phase_agent = RecurrentDQNAgent(
                input_size=len(raw),
                action_count=2,
                config=self.defense.phase_agent,
                seed=self.config.experiment.seed + 2203,
            )
        if self.phase_agent.input_size != len(raw):
            raise ValueError(
                "Phase feature schema does not match the loaded DRL policy."
            )
        if self.defense.learning_enabled:
            self._phase_normalizer.update(raw)
        normalized = self._phase_normalizer.normalize(raw)
        if self.defense.force_phase is None and self.defense.policy_mode in {"hybrid", "recurrent_dqn"}:
            normalized = self.phase_agent.encode_observation(normalized)
        self._phase_history.append(normalized)
        sequence = _pad_history(
            self._phase_history,
            self.defense.features.history_length,
            len(normalized),
        )
        if self._phase_pending is not None:
            assert self.phase_agent is not None
            if (
                self.defense.learning_enabled
                and self.defense.force_phase is None
                and self.defense.policy_mode
                in {"hybrid", "recurrent_dqn"}
            ):
                self.phase_agent.remember(
                    self._phase_pending.sequence,
                    self._phase_pending.action,
                    self._phase_pending.reward,
                    sequence,
                )
                self.phase_agent.maybe_train()
            self._phase_pending = None

        action, source = self._select_phase_action(round_index, sequence)
        requested = (
            TrainingPhase.FULL
            if action == 1
            else TrainingPhase.DETECTION
        )
        if (
            self.defense.force_phase is None and
            requested != self._current_phase
            and self._phase_dwell < self.defense.min_phase_dwell_windows
        ):
            requested = self._current_phase
            action = int(requested == TrainingPhase.FULL)
            source = f"{source}_dwell_override"
        if requested == self._current_phase:
            self._phase_dwell += 1
        else:
            self._current_phase = requested
            self._phase_dwell = 1
        self._current_phase_action = action
        self._current_phase_sequence = sequence
        self._last_round_context["phase_policy_source"] = source
        return requested

    def phase_for_client(
        self,
        client_id: int,
        trusted_phase: TrainingPhase,
    ) -> TrainingPhase:
        if not self.enabled:
            # Clients are being forced to run in D phase
            # even when defense is disabled becasue 
            # last_action is initialized to "audit" 
            # so client need to be in F phase when defense is disabled
            return trusted_phase
        if self.defense.force_phase is not None:
            return trusted_phase
        cluster = self.cluster_for(client_id)
        if self.clients[client_id].last_action in {
            "forward_only",
            "audit",
        }:
            return TrainingPhase.DETECTION
        if cluster == ClientCluster.PROBATION:
            return TrainingPhase.DETECTION
        if (
            cluster == ClientCluster.QUARANTINE
            and not self.defense.quarantine_allow_full_phase
        ):
            return TrainingPhase.DETECTION
        return trusted_phase

    def _phase_features(
        self,
        previous_row: dict | None,
    ) -> dict[str, float]:
        row = previous_row or {}
        risks = [state.last_risk_score for state in self.clients.values()]
        counts = self.cluster_counts()
        return {
            "mean_client_risk": float(np.mean(risks)),
            "risk_uncertainty": float(np.std(risks)),
            "clean_validation_improvement": float(
                row.get("validation_improvement", 0.0)
            ),
            "client_gradient_staleness": float(self._client_staleness),
            "communication_budget_ratio": float(
                row.get("defense_comm_ratio", 0.0)
            ),
            "round_latency_log": math.log1p(
                float(row.get("round_wall_time_s", 0.0))
            ),
            "recent_full_phase_ratio": float(
                np.mean(self._full_phase_recent)
                if self._full_phase_recent
                else 0.0
            ),
            "trusted_client_ratio": (
                counts["trusted"] / self.config.federation.num_clients
            ),
            "quarantine_client_ratio": (
                counts["quarantine"] / self.config.federation.num_clients
            ),
            "probation_client_ratio": (
                counts["probation"] / self.config.federation.num_clients
            ),
            "last_phase_full": float(
                self._current_phase == TrainingPhase.FULL
            ),
        }

    def _select_phase_action(
        self,
        round_index: int,
        sequence: np.ndarray,
    ) -> tuple[int, str]:
        assert self.phase_agent is not None
        if self.defense.force_phase is not None:
            forced = int(self.defense.force_phase == "F")
            return forced, f"forced_{self.defense.force_phase}"
        mode = self.defense.policy_mode
        if mode == "random":
            return int(self._rng.integers(2)), "random"
        if mode == "heuristic" or (
            mode == "hybrid" and not self.phase_agent.ready
        ):
            full = int(
                round_index % self.defense.bootstrap_full_every == 0
            )
            return full, "fixed_bootstrap"
        action, _ = self.phase_agent.act(
            sequence,
            explore=self.defense.exploration_enabled,
        )
        return action, "recurrent_dqn"

    def observe_client(
        self,
        client_id: int,
        update_state: State,
        base_state: State,
        telemetry_features: dict[str, float],
        phase: TrainingPhase,
        anchor_loss: float,
        trusted_anchor_loss: float,
        is_malicious: bool,
        round_index: int,
    ) -> DefenseDecision:
        client = self.clients[client_id]
        cluster_before = client.cluster
        feature_config = self.defense.features
        parameter_features = (
            state_update_features(
                update_state,
                base_state,
                feature_config.sketch_dim,
            )
            if feature_config.include_parameters
            else {}
        )
        anchor_degradation = anchor_loss - trusted_anchor_loss
        combined = {
            "phase_is_full": float(phase == TrainingPhase.FULL),
            "cluster_is_trusted": float(
                cluster_before == ClientCluster.TRUSTED
            ),
            "cluster_is_probation": float(
                cluster_before == ClientCluster.PROBATION
            ),
            "cluster_is_quarantine": float(
                cluster_before == ClientCluster.QUARANTINE
            ),
            "previous_risk_score": client.last_risk_score,
        }
        if feature_config.include_activation:
            combined.update(
                {
                    key: value
                    for key, value in telemetry_features.items()
                    if key.startswith("activation_")
                }
            )
        if feature_config.include_gradients:
            combined.update(
                {
                    key: value
                    for key, value in telemetry_features.items()
                    if (
                        key.startswith("gradient_")
                        or key == "gradient_present"
                    )
                }
            )
        if feature_config.include_parameters:
            combined.update(parameter_features)
        if feature_config.include_communication:
            combined.update(
                {
                    key: value
                    for key, value in telemetry_features.items()
                    if (
                        key.startswith("window_")
                        and not key.startswith("window_loss_")
                    )
                }
            )
        if feature_config.include_utility:
            combined.update(
                {
                    key: value
                    for key, value in telemetry_features.items()
                    if key.startswith("window_loss_")
                }
            )
            combined.update(
                {
                    "anchor_loss": anchor_loss,
                    "trusted_anchor_loss": trusted_anchor_loss,
                    "anchor_degradation": anchor_degradation,
                }
            )
        # Pool membership, the previous policy output and the selected phase
        # are useful policy context, but they are not client behaviour.  Keep
        # them out of drift baselines so a benign promotion or D/F transition
        # cannot manufacture an anomaly by itself.
        combined.pop("window_activation_shape_changes", None)
        behavior_features = {
            key: value
            for key, value in combined.items()
            if key
            not in {
                "phase_is_full",
                "cluster_is_trusted",
                "cluster_is_probation",
                "cluster_is_quarantine",
                "previous_risk_score",
            }
        }
        base_vector, behavior_order = vectorize_features(behavior_features)
        drift_mask = np.asarray(
            [
                name != "activation_token_norm_last"
                for name in behavior_order
            ],
            dtype=bool,
        )
        phase_key = phase.value
        behavior_normalizer = self._behavior_normalizers.get(phase_key)
        if behavior_normalizer is None:
            behavior_normalizer = RunningNormalizer(len(base_vector))
            self._behavior_normalizers[phase_key] = behavior_normalizer
        ema_features = client.ema_features_by_phase.get(phase_key)
        if ema_features is None:
            self_drift = 0.0
        else:
            self_drift = self._scaled_distance(
                base_vector,
                ema_features,
                behavior_normalizer,
                drift_mask
            )
        phase_history = self._trusted_feature_history[phase_key]
        if phase_history:
            centroid = np.median(
                np.stack(phase_history),
                axis=0,
            )
            cluster_drift = self._scaled_distance(
                base_vector,
                centroid,
                behavior_normalizer,
                drift_mask
            )
            combined["behavior_cluster_cosine"] = _cosine(
                base_vector,
                centroid,
            )
        else:
            cluster_drift = 0.0
            combined["behavior_cluster_cosine"] = 1.0
        protocol_violation = float(
            feature_config.include_parameters
            and phase == TrainingPhase.DETECTION
            and parameter_features["parameter_client_update_l2"] > 1e-8
        )
        combined.update(
            {
                "self_history_drift": self_drift,
                "cluster_consensus_drift": cluster_drift,
                "d_phase_protocol_violation": protocol_violation,
            }
        )
        raw, order = vectorize_features(
            combined,
            self._risk_feature_order,
        )
        if self._risk_feature_order is None:
            self._risk_feature_order = order
        if self._risk_normalizer is None:
            self._risk_normalizer = RunningNormalizer(len(raw))
        if self.risk_agent is None:
            syndrome_indices = tuple(
                idx for idx, name in enumerate(self._risk_feature_order or [])
                if name in SYNDROME_CONTEXT_FEATURES
            )
            self.risk_agent = RecurrentDQNAgent(
                input_size=len(raw),
                action_count=len(list(RiskAction)),
                config=self.defense.risk_agent,
                seed=self.config.experiment.seed + 1201,
                syndrome_indices=syndrome_indices,
            )
        if self.risk_agent.input_size != len(raw):
            raise ValueError(
                "Risk feature schema does not match the loaded DRL policy."
            )
        assert self._risk_normalizer is not None
        assert self.risk_agent is not None
        observation = self._risk_normalizer.normalize(raw)
        # Keep the original observation schema intact for normalization and
        # trace analysis. Measurements get their own columns in the trace.
        uses_agent = self.defense.policy_mode in {"hybrid", "recurrent_dqn"}
        encoded = self.risk_agent.encode_observation(observation) if uses_agent else observation
        client.observation_history.append(encoded)
        sequence = _pad_history(
            client.observation_history,
            self.defense.features.history_length,
            len(encoded),
        )
        learning_policy = self.defense.learning_enabled and uses_agent
        if client.pending is not None:
            if learning_policy:
                self.risk_agent.remember(
                    client.pending.sequence,
                    client.pending.action,
                    client.pending.reward,
                    sequence,
                )
            client.pending = None
        agent_loss = (
            self.risk_agent.maybe_train()
            if learning_policy
            else float("nan")
        )

        anomaly_score = max(
            self_drift,
            cluster_drift,
            (
                max(anchor_degradation, 0.0)
                if feature_config.include_utility
                else 0.0
            ),
            protocol_violation
            * self.defense.bootstrap_quarantine_z,
        )
        action, q_values, source = self._select_risk_action(
            client,
            sequence,
            anomaly_score,
            protocol_violation,
        )
        routing = self._apply_routing(client, action)
        reward = self._risk_reward(
            action,
            routing["commit_trusted"],
            is_malicious,
            anchor_degradation,
            anomaly_score,
            telemetry_features,
        )
        client.pending = (
            PendingTransition(
                sequence=sequence,
                action=int(action),
                reward=reward,
            )
            if learning_policy
            else None
        )
        client.windows_seen += 1
        risk_score, risk_uncertainty = self._risk_score(
            action,
            q_values,
            anomaly_score,
            source,
        )
        baseline_config = self.defense.baseline
        baseline_safe = bool(
            action in {RiskAction.ALLOW, RiskAction.FORWARD_ONLY}
            and protocol_violation == 0
            and risk_score <= baseline_config.clean_risk_threshold
        )
        if self.defense.learning_enabled and (
            not baseline_config.gated_updates or baseline_safe
        ):
            behavior_normalizer.update(base_vector)
            self._risk_normalizer.update(raw)
            client.safe_baseline_windows_by_phase[phase_key] = (
                client.safe_baseline_windows_by_phase.get(phase_key, 0) + 1
            )
            client.ema_features_by_phase[phase_key] = (
                base_vector.copy()
                if ema_features is None
                else (
                    self.defense.features.ema_decay * ema_features
                    + (1.0 - self.defense.features.ema_decay) * base_vector
                )
            )
        elif self.defense.learning_enabled and protocol_violation > 0:
            client.safe_baseline_windows_by_phase.clear()
        client.last_risk_score = risk_score
        client.last_action = RISK_ACTION_NAMES[action]

        decision = DefenseDecision(
            client_id=client_id,
            action=action,
            action_name=RISK_ACTION_NAMES[action],
            policy_source=source,
            cluster_before=cluster_before,
            cluster_after=client.cluster,
            phase=phase,
            commit_trusted=bool(routing["commit_trusted"]),
            forward_only_commit=bool(routing["forward_only_commit"]),
            route_quarantine=bool(routing["route_quarantine"]),
            reset_client=bool(routing["reset_client"]),
            risk_score=risk_score,
            risk_uncertainty=risk_uncertainty,
            anomaly_score=anomaly_score,
            self_history_drift=self_drift,
            cluster_consensus_drift=cluster_drift,
            anchor_degradation=anchor_degradation,
            protocol_violation=protocol_violation,
            reward=reward,
            q_values=[float(value) for value in q_values],
            observation=[float(value) for value in observation],
            observation_names=list(self._risk_feature_order),
            quantum_features={
                name: float(value)
                for name, value in zip(
                    self.risk_agent.quantum_feature_names, encoded[len(observation):],
                )
            },
            agent_loss=agent_loss,
            is_malicious=is_malicious,
        )
        self._window_counter += 1
        self._register_detection(decision, round_index)
        if (
            decision.commit_trusted
            and (not baseline_config.gated_updates or baseline_safe)
            and client.safe_baseline_windows_by_phase.get(phase_key, 0)
            >= baseline_config.minimum_safe_windows
        ):
            phase_history.append(base_vector.copy())
        if decision.commit_trusted:
            self.total_shadow_commits += 1
        else:
            self.total_shadow_rollbacks += 1
        if decision.route_quarantine:
            self.total_quarantine_routes += 1
        self._round_decisions.append(decision)
        self._detection_labels.append(int(decision.is_malicious))
        self._detection_scores.append(decision.risk_score)
        self.trace.append(decision.trace_row(round_index))
        return decision

    def _scaled_distance(
        self,
        left: np.ndarray,
        right: np.ndarray,
        normalizer: RunningNormalizer,
        feature_mask: np.ndarray | None = None
    ) -> float:
        scale = normalizer.standard_deviation
        standardized = (left - right) / np.maximum(scale, 1e-6)
        if feature_mask is not None:
            standardized = standardized[feature_mask]
        if standardized.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(standardized**2)))

    def _select_risk_action(
        self,
        client: ClientDefenseState,
        sequence: np.ndarray,
        anomaly_score: float,
        protocol_violation: float,
    ) -> tuple[RiskAction, np.ndarray, str]:
        assert self.risk_agent is not None
        mode = self.defense.policy_mode
        if self.defense.calibration.safety_shield:
            if protocol_violation > 0:
                q_values = np.zeros(len(list(RiskAction)), dtype=np.float32)
                q_values[int(RiskAction.QUARANTINE)] = 1.0
                return RiskAction.QUARANTINE, q_values, "safety_shield"
            if anomaly_score >= self.defense.bootstrap_quarantine_z:
                q_values = np.zeros(len(list(RiskAction)), dtype=np.float32)
                q_values[int(RiskAction.QUARANTINE)] = 1.0
                return RiskAction.QUARANTINE, q_values, "safety_shield"
        if mode == "random":
            action = RiskAction(
                int(self._rng.integers(len(list(RiskAction))))
            )
            q_values = np.zeros(len(list(RiskAction)), dtype=np.float32)
            q_values[int(action)] = 1.0
            return action, q_values, "random"
        if mode == "heuristic" or (
            mode == "hybrid" and not self.risk_agent.ready
        ):
            action = self._bootstrap_risk_action(
                client,
                anomaly_score,
                protocol_violation,
            )
            q_values = np.zeros(len(list(RiskAction)), dtype=np.float32)
            q_values[int(action)] = 1.0
            return action, q_values, "robust_bootstrap"
        action_index, q_values = self.risk_agent.act(
            sequence,
            explore=(
                self.defense.exploration_enabled
                and (
                    self.defense.calibration.explore_trusted_pool
                    or client.cluster == ClientCluster.QUARANTINE
                )
            ),
        )
        unc_thresh = self.defense.calibration.uncertainty_gate_threshold
        if 0.0 < unc_thresh < 1.0 and anomaly_score >= self.defense.bootstrap_audit_z:
            shifted = (q_values - np.max(q_values)) / self.defense.calibration.q_temperature
            probs = np.exp(shifted)
            probs /= max(float(probs.sum()), 1e-12)
            uncertainty = -float(
                np.sum(probs * np.log(np.maximum(probs, 1e-12)))
            ) / math.log(len(probs))
            if uncertainty >= unc_thresh:
                fallback = self._bootstrap_risk_action(
                    client,
                    anomaly_score,
                    protocol_violation,
                )
                return fallback, q_values, "uncertainty_gate"
        return RiskAction(action_index), q_values, "recurrent_dqn"

    def _bootstrap_risk_action(
        self,
        client: ClientDefenseState,
        anomaly_score: float,
        protocol_violation: float,
    ) -> RiskAction:
        if protocol_violation > 0:
            return RiskAction.QUARANTINE
        if anomaly_score >= self.defense.bootstrap_quarantine_z:
            return RiskAction.QUARANTINE
        if anomaly_score >= self.defense.bootstrap_audit_z:
            return RiskAction.AUDIT
        if client.cluster == ClientCluster.QUARANTINE:
            if client.safe_streak + 1 >= self.defense.recovery_windows:
                return RiskAction.RESET
            return RiskAction.AUDIT
        return RiskAction.ALLOW

    def _apply_routing(
        self,
        client: ClientDefenseState,
        action: RiskAction,
    ) -> dict[str, bool]:
        cluster_before = client.cluster
        commit_trusted = False
        forward_only_commit = False
        route_quarantine = False
        reset_client = False

        if action == RiskAction.QUARANTINE:
            client.safe_streak = 0
            client.safe_baseline_windows_by_phase.clear()
            client.cluster = ClientCluster.QUARANTINE
            route_quarantine = True
        elif action == RiskAction.AUDIT:
            if cluster_before == ClientCluster.QUARANTINE:
                client.safe_streak += 1
            else:
                client.safe_streak = 0
            route_quarantine = True
        elif action == RiskAction.RESET:
            client.cluster = ClientCluster.PROBATION
            client.safe_streak = 0
            client.safe_baseline_windows_by_phase.clear()
            client.ema_features_by_phase.clear()
            reset_client = True
        elif cluster_before == ClientCluster.TRUSTED:
            client.safe_streak += 1
            commit_trusted = True
            forward_only_commit = action == RiskAction.FORWARD_ONLY
        elif cluster_before == ClientCluster.PROBATION:
            client.safe_streak += 1
            if client.safe_streak >= self.defense.probation_windows:
                client.cluster = ClientCluster.TRUSTED
                commit_trusted = True
                forward_only_commit = action == RiskAction.FORWARD_ONLY
            else:
                route_quarantine = True
        else:
            client.safe_streak += 1
            if client.safe_streak >= self.defense.recovery_windows:
                client.cluster = ClientCluster.PROBATION
                client.safe_streak = 0
                reset_client = True
            else:
                route_quarantine = True

        return {
            "commit_trusted": commit_trusted,
            "forward_only_commit": forward_only_commit,
            "route_quarantine": route_quarantine,
            "reset_client": reset_client,
        }

    def _risk_reward(
        self,
        action: RiskAction,
        committed: bool,
        is_malicious: bool,
        anchor_degradation: float,
        anomaly_score: float,
        telemetry: dict[str, float],
    ) -> float:
        reward_config = self.defense.risk_reward
        reward = -reward_config.utility_weight * anchor_degradation
        communication_ratio = float(
            telemetry.get("window_backward_forward_ratio", 0.0)
        )
        reward -= reward_config.communication_weight * communication_ratio
        reward -= reward_config.latency_weight * math.log1p(
            max(float(telemetry.get("window_wall_time_s", 0.0)), 0.0)
        )
        if action == RiskAction.AUDIT:
            reward -= reward_config.audit_penalty

        if self.defense.use_simulator_ground_truth_reward:
            if is_malicious and committed:
                reward -= reward_config.false_negative_penalty
            elif is_malicious and not committed:
                reward += reward_config.correct_containment_reward
            elif not is_malicious and committed:
                reward += reward_config.correct_allow_reward
            elif not is_malicious and not committed:
                reward -= reward_config.false_positive_penalty
        else:
            containment = not committed
            proxy = reward_config.proxy_anomaly_weight * anomaly_score
            reward += proxy if containment else -proxy
        return float(reward)

    def _risk_score(
        self,
        action: RiskAction,
        q_values: np.ndarray,
        anomaly_score: float,
        source: str,
    ) -> tuple[float, float]:
        calibration = self.defense.calibration
        if source == "recurrent_dqn":
            shifted = (
                q_values - np.max(q_values)
            ) / calibration.q_temperature
            probabilities = np.exp(shifted)
            probabilities /= max(float(probabilities.sum()), 1e-12)
            action_risk = float(
                probabilities[int(RiskAction.AUDIT)]
                + probabilities[int(RiskAction.QUARANTINE)]
                + probabilities[int(RiskAction.RESET)]
            )
            uncertainty = -float(
                np.sum(
                    probabilities
                    * np.log(np.maximum(probabilities, 1e-12))
                )
            ) / math.log(len(probabilities))
        else:
            action_risk = {
                RiskAction.ALLOW: 0.05,
                RiskAction.FORWARD_ONLY: 0.25,
                RiskAction.AUDIT: 0.60,
                RiskAction.QUARANTINE: 0.95,
                RiskAction.RESET: 0.80,
            }[action]
            if source == "random":
                uncertainty = 1.0
            elif source == "safety_shield":
                uncertainty = 0.0
            else:
                threshold_distance = min(
                    abs(anomaly_score - self.defense.bootstrap_audit_z),
                    abs(
                        anomaly_score
                        - self.defense.bootstrap_quarantine_z
                    ),
                )
                uncertainty = math.exp(
                    -threshold_distance / calibration.anomaly_temperature
                )
        centered_anomaly = (
            anomaly_score - self.defense.bootstrap_audit_z
        ) / calibration.anomaly_temperature
        centered_anomaly = float(np.clip(centered_anomaly, -30.0, 30.0))
        anomaly_risk = 1.0 / (1.0 + math.exp(-centered_anomaly))
        risk = (
            calibration.q_weight * action_risk
            + (1.0 - calibration.q_weight) * anomaly_risk
        )
        risk = float(np.clip(risk, 0.0, 1.0))
        return risk, float(np.clip(uncertainty, 0.0, 1.0))

    def _register_detection(
        self,
        decision: DefenseDecision,
        round_index: int,
    ) -> None:
        if decision.is_malicious:
            self._first_attack_round.setdefault(
                decision.client_id,
                round_index,
            )
            self._first_attack_window.setdefault(
                decision.client_id,
                self._window_counter,
            )
        positive = decision.action in {
            RiskAction.QUARANTINE,
            RiskAction.RESET,
        } or (
            self.defense.audit_counts_as_detection
            and decision.action == RiskAction.AUDIT
        )
        if positive and decision.is_malicious:
            self._first_detection_round.setdefault(
                decision.client_id,
                round_index,
            )
            self._first_detection_window.setdefault(
                decision.client_id,
                self._window_counter,
            )

    def update_quarantine_state(
        self,
        new_state: State,
    ) -> None:
        self.quarantine_state = {
            key: value.detach().cpu().clone()
            for key, value in new_state.items()
        }

    def register_contamination(
        self,
        update_state: State,
        base_state: State,
        normalized_weight: float,
        is_malicious: bool,
    ) -> float:
        if not is_malicious:
            return 0.0
        client_delta = {
            key: value
            for key, value in state_delta(update_state, base_state).items()
            if key.startswith("client.")
        }
        increment = normalized_weight * delta_l2_norm(client_delta)
        self.cumulative_contamination_budget += increment
        return increment

    def complete_round(
        self,
        validation_improvement: float,
        communication_ratio: float,
        wall_time_s: float,
        phase_switched: bool,
        full_window_ratio: float,
        backdoor_asr: float = 0.0,
    ) -> None:
        if not self.enabled or self._current_phase_sequence is None:
            return
        self._full_phase_recent.append(int(full_window_ratio > 0))
        if full_window_ratio > 0:
            self._client_staleness = 0
        else:
            self._client_staleness += 1
        reward_config = self.defense.phase_reward
        reward = (
            reward_config.utility_weight * validation_improvement
            - reward_config.communication_weight * communication_ratio
            - reward_config.latency_weight * math.log1p(max(wall_time_s, 0.0))
            - reward_config.switch_penalty * float(phase_switched)
            - reward_config.staleness_penalty * self._client_staleness
            - reward_config.backdoor_asr_weight * max(backdoor_asr, 0.0)
        )
        self.last_phase_reward = float(reward)
        self._phase_pending = (
            PendingTransition(
                sequence=self._current_phase_sequence,
                action=self._current_phase_action,
                reward=float(reward),
            )
            if self.defense.learning_enabled
            else None
        )

    def round_metrics(self) -> dict[str, float | str]:
        decisions = self._round_decisions
        containment_actions = {
            RiskAction.QUARANTINE,
            RiskAction.RESET,
        }
        suspicion_actions = {*containment_actions, RiskAction.AUDIT}
        positive_actions = (
            suspicion_actions
            if self.defense.audit_counts_as_detection
            else containment_actions
        )

        def confusion(actions: set[RiskAction]) -> tuple[int, int, int, int]:
            tp = sum(
                decision.is_malicious and decision.action in actions
                for decision in decisions
            )
            fn = sum(
                decision.is_malicious and decision.action not in actions
                for decision in decisions
            )
            fp = sum(
                not decision.is_malicious and decision.action in actions
                for decision in decisions
            )
            tn = sum(
                not decision.is_malicious and decision.action not in actions
                for decision in decisions
            )
            return tp, fn, fp, tn

        true_positive, false_negative, false_positive, true_negative = confusion(
            positive_actions
        )
        suspicion_tp, suspicion_fn, suspicion_fp, suspicion_tn = confusion(
            suspicion_actions
        )
        containment_tp, containment_fn, containment_fp, containment_tn = confusion(
            containment_actions
        )
        malicious = true_positive + false_negative
        benign = false_positive + true_negative
        malicious_commits = sum(
            decision.is_malicious and decision.commit_trusted
            for decision in decisions
        )
        benign_rollbacks = sum(
            not decision.is_malicious and not decision.commit_trusted
            for decision in decisions
        )
        detected_delays = [
            self._first_detection_round[client_id] - attack_round
            for client_id, attack_round in self._first_attack_round.items()
            if client_id in self._first_detection_round
        ]
        detected_window_delays = [
            self._first_detection_window[client_id] - attack_window
            for client_id, attack_window in self._first_attack_window.items()
            if client_id in self._first_detection_window
        ]
        counts = self.cluster_counts()
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(malicious, 1)
        specificity = true_negative / max(benign, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        mcc_denominator = math.sqrt(
            max(
                (true_positive + false_positive)
                * (true_positive + false_negative)
                * (true_negative + false_positive)
                * (true_negative + false_negative),
                0,
            )
        )
        mcc = (
            (
                true_positive * true_negative
                - false_positive * false_negative
            )
            / mcc_denominator
            if mcc_denominator > 0
            else 0.0
        )
        ranking = _ranking_metrics(
            self._detection_labels,
            self._detection_scores,
        )
        metrics: dict[str, float | str] = {
            "defense_phase": self._current_phase.value,
            "defense_phase_policy_source": self._last_round_context.get(
                "phase_policy_source", "disabled"
            ),
            "defense_client_gradient_staleness": float(
                self._client_staleness
            ),
            "defense_tp": float(true_positive),
            "defense_fp": float(false_positive),
            "defense_tn": float(true_negative),
            "defense_fn": float(false_negative),
            "defense_phase_reward": self.last_phase_reward,
            "defense_tpr": recall,
            "defense_fpr": false_positive / max(benign, 1),
            "defense_fnr": false_negative / max(malicious, 1),
            "defense_precision": precision,
            "defense_f1": f1,
            "defense_specificity": specificity,
            "defense_balanced_accuracy": 0.5 * (recall + specificity),
            "defense_mcc": mcc,
            "defense_auroc_cumulative": ranking["auroc"],
            "defense_auprc_cumulative": ranking["auprc"],
            "defense_brier_cumulative": ranking["brier"],
            "defense_ece_cumulative": ranking["ece"],
            "defense_suspicion_tpr": suspicion_tp
            / max(suspicion_tp + suspicion_fn, 1),
            "defense_suspicion_fpr": suspicion_fp
            / max(suspicion_fp + suspicion_tn, 1),
            "defense_containment_tpr": containment_tp
            / max(containment_tp + containment_fn, 1),
            "defense_containment_fpr": containment_fp
            / max(containment_fp + containment_tn, 1),
            "defense_detection_accuracy": (
                true_positive + true_negative
            )
            / max(len(decisions), 1),
            "defense_attack_block_rate": (
                1.0 - malicious_commits / malicious
                if malicious
                else float("nan")
            ),
            "defense_window_attack_block_rate": (
                1.0 - malicious_commits / malicious
                if malicious
                else float("nan")
            ),
            "defense_malicious_commit_rate": (
                malicious_commits / malicious
                if malicious
                else float("nan")
            ),
            "defense_window_malicious_commit_rate": (
                malicious_commits / malicious
                if malicious
                else float("nan")
            ),
            "defense_benign_rejection_rate": (
                benign_rollbacks / benign
                if benign
                else float("nan")
            ),
            "defense_window_benign_rejection_rate": (
                benign_rollbacks / benign
                if benign
                else float("nan")
            ),
            "defense_mean_time_to_detection_rounds": (
                float(np.mean(detected_delays))
                if detected_delays
                else float("nan")
            ),
            "defense_mean_time_to_detection_windows": (
                float(np.mean(detected_window_delays))
                if detected_window_delays
                else float("nan")
            ),
            "defense_contamination_budget": (
                self.cumulative_contamination_budget
            ),
            "defense_shadow_commits": float(
                sum(decision.commit_trusted for decision in decisions)
            ),
            "defense_shadow_rollbacks": float(
                sum(not decision.commit_trusted for decision in decisions)
            ),
            "defense_quarantine_routes": float(
                sum(decision.route_quarantine for decision in decisions)
            ),
            "defense_trusted_clients": float(counts["trusted"]),
            "defense_probation_clients": float(counts["probation"]),
            "defense_quarantine_clients": float(counts["quarantine"]),
            "defense_mean_risk_score": float(
                np.mean([decision.risk_score for decision in decisions])
                if decisions
                else 0.0
            ),
            "defense_mean_risk_uncertainty": float(
                np.mean([decision.risk_uncertainty for decision in decisions])
                if decisions
                else 0.0
            ),
            "defense_mean_risk_reward": float(
                np.mean([decision.reward for decision in decisions])
                if decisions
                else 0.0
            ),
        }
        metrics.update(
            {
                f"defense_action_{RISK_ACTION_NAMES[action]}_count": float(
                    sum(decision.action == action for decision in decisions)
                )
                for action in RiskAction
            }
        )
        if self.risk_agent is not None:
            metrics.update(self.risk_agent.diagnostics("risk_agent"))
        if self.phase_agent is not None:
            metrics.update(self.phase_agent.diagnostics("phase_agent"))
        self._round_decisions = []
        return metrics

    def cluster_counts(self) -> dict[str, int]:
        return {
            cluster.value: sum(
                state.cluster == cluster
                for state in self.clients.values()
            )
            for cluster in ClientCluster
        }

    def state_dict(
        self,
        *,
        include_replay: bool = True,
    ) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "num_clients": self.config.federation.num_clients,
            "feature_config": dict(vars(self.defense.features)),
            "quarantine_state": self.quarantine_state,
            "clients": {
                client_id: {
                    "cluster": state.cluster.value,
                    "safe_streak": state.safe_streak,
                    "safe_baseline_windows": sum(
                        state.safe_baseline_windows_by_phase.values()
                    ),
                    "safe_baseline_windows_by_phase": dict(
                        state.safe_baseline_windows_by_phase
                    ),
                    "windows_seen": state.windows_seen,
                    "last_risk_score": state.last_risk_score,
                    "last_action": state.last_action,
                }
                for client_id, state in self.clients.items()
            },
            "client_runtime": {
                client_id: {
                    "cluster": state.cluster.value,
                    "safe_streak": state.safe_streak,
                    "windows_seen": state.windows_seen,
                    "last_risk_score": state.last_risk_score,
                    "last_action": state.last_action,
                    "safe_baseline_windows_by_phase": dict(
                        state.safe_baseline_windows_by_phase
                    ),
                    "ema_features_by_phase": {
                        phase: value.copy()
                        for phase, value in state.ema_features_by_phase.items()
                    },
                    "observation_history": [
                        value.copy() for value in state.observation_history
                    ],
                    "pending": _pending_state(state.pending),
                }
                for client_id, state in self.clients.items()
            },
            "risk_feature_order": self._risk_feature_order,
            "phase_feature_order": self._phase_feature_order,
            "risk_normalizer": (
                self._risk_normalizer.state_dict()
                if self._risk_normalizer is not None
                else None
            ),
            "phase_normalizer": (
                self._phase_normalizer.state_dict()
                if self._phase_normalizer is not None
                else None
            ),
            "behavior_normalizers": {
                phase: normalizer.state_dict()
                for phase, normalizer in self._behavior_normalizers.items()
            },
            "trusted_feature_history": {
                phase: [value.copy() for value in history]
                for phase, history in self._trusted_feature_history.items()
            },
            "phase_history": [
                value.copy() for value in self._phase_history
            ],
            "risk_agent": (
                self.risk_agent.state_dict(include_replay=include_replay)
                if self.risk_agent is not None
                else None
            ),
            "phase_agent": (
                self.phase_agent.state_dict(include_replay=include_replay)
                if self.phase_agent is not None
                else None
            ),
            "phase_pending": _pending_state(self._phase_pending),
            "current_phase_sequence": (
                self._current_phase_sequence.copy()
                if self._current_phase_sequence is not None
                else None
            ),
            "current_phase_action": self._current_phase_action,
            "cumulative_contamination_budget": (
                self.cumulative_contamination_budget
            ),
            "total_shadow_commits": self.total_shadow_commits,
            "total_shadow_rollbacks": self.total_shadow_rollbacks,
            "total_quarantine_routes": self.total_quarantine_routes,
            "current_phase": self._current_phase.value,
            "phase_dwell": self._phase_dwell,
            "full_phase_recent": list(self._full_phase_recent),
            "client_gradient_staleness": self._client_staleness,
            "last_round_context": dict(self._last_round_context),
            "last_phase_reward": self.last_phase_reward,
            "observed_window_count": self._window_counter,
            "first_attack_round": dict(self._first_attack_round),
            "first_detection_round": dict(self._first_detection_round),
            "first_attack_window": dict(self._first_attack_window),
            "first_detection_window": dict(self._first_detection_window),
            "detection_labels": list(self._detection_labels),
            "detection_scores": list(self._detection_scores),
            "trace": list(self.trace),
            "rng_state": self._rng.bit_generator.state,
        }

    def _restore_agent(
        self,
        state: dict | None,
        *,
        kind: str,
        policy_only: bool,
        strict: bool,
    ) -> RecurrentDQNAgent | None:
        if state is None:
            return None
        if kind == "risk":
            config = self.defense.risk_agent
            seed = self.config.experiment.seed + 1201
            action_count = len(list(RiskAction))
            fallback_input = len(self._risk_feature_order or [])
        else:
            config = self.defense.phase_agent
            seed = self.config.experiment.seed + 2203
            action_count = 2
            fallback_input = len(self._phase_feature_order or [])
        policy_state = state.get("policy", {})
        input_norm_weight = policy_state.get("input_norm.weight")
        inferred_input = (
            int(input_norm_weight.numel())
            if input_norm_weight is not None
            else 0
        )
        input_size = int(
            state.get("input_size", fallback_input or inferred_input)
        )
        if input_size <= 0:
            raise ValueError(
                f"The {kind} agent checkpoint has no usable input schema."
            )
        if strict and fallback_input and input_size != fallback_input:
            raise ValueError(
                f"The {kind} agent input dimension does not match its "
                f"saved feature order: {input_size} != {fallback_input}."
            )
        saved_syndrome = state.get("syndrome_indices")
        if saved_syndrome is not None:
            syndrome_indices = tuple(int(i) for i in saved_syndrome)
        elif kind == "risk":
            syndrome_indices = tuple(
                idx for idx, name in enumerate(self._risk_feature_order or [])
                if name in SYNDROME_CONTEXT_FEATURES
            )
        else:
            syndrome_indices = ()
        agent = RecurrentDQNAgent(
            input_size=input_size,
            action_count=action_count,
            config=config,
            seed=seed,
            syndrome_indices=syndrome_indices,
        )
        agent.load_state_dict(
            state,
            policy_only=policy_only,
            strict=strict,
        )
        if not self.defense.learning_enabled:
            agent.policy.eval()
        return agent

    def load_state_dict(
        self,
        state: dict[str, Any],
        *,
        mode: str = "resume",
        strict: bool = True,
    ) -> None:
        mode = mode.strip().lower()
        if mode not in {"resume", "policy_only"}:
            raise ValueError("Defense checkpoint mode must be resume or policy_only.")
        version = int(state.get("schema_version", 1))
        if strict and version != 2:
            raise ValueError(
                "Defense checkpoint schema is incomplete or unsupported: "
                f"expected version 2, got {version}. Re-train/save with the "
                "current code or set strict_checkpoint=false for best-effort load."
            )
        saved_clients = int(
            state.get("num_clients", self.config.federation.num_clients)
        )
        if (
            strict
            and mode == "resume"
            and saved_clients != self.config.federation.num_clients
        ):
            raise ValueError(
                "Defense checkpoint num_clients does not match the current "
                f"scenario: {saved_clients} != "
                f"{self.config.federation.num_clients}."
            )
        saved_features = state.get("feature_config")
        if (
            strict
            and saved_features is not None
            and saved_features != dict(vars(self.defense.features))
        ):
            raise ValueError(
                "Defense feature configuration differs from the checkpoint. "
                "Use the same feature switches/dimensions or explicitly set "
                "strict_checkpoint=false."
            )

        self._risk_feature_order = state.get("risk_feature_order")
        self._phase_feature_order = state.get("phase_feature_order")
        risk_normalizer = state.get("risk_normalizer")
        phase_normalizer = state.get("phase_normalizer")
        self._risk_normalizer = (
            RunningNormalizer.from_state_dict(risk_normalizer)
            if risk_normalizer is not None
            else None
        )
        self._phase_normalizer = (
            RunningNormalizer.from_state_dict(phase_normalizer)
            if phase_normalizer is not None
            else None
        )
        if strict:
            if (
                self._risk_feature_order is not None
                and self._risk_normalizer is not None
                and len(self._risk_feature_order)
                != self._risk_normalizer.mean.size
            ):
                raise ValueError(
                    "Risk feature order and normalizer dimensions differ."
                )
            if (
                self._phase_feature_order is not None
                and self._phase_normalizer is not None
                and len(self._phase_feature_order)
                != self._phase_normalizer.mean.size
            ):
                raise ValueError(
                    "Phase feature order and normalizer dimensions differ."
                )
        self._behavior_normalizers = {
            phase: RunningNormalizer.from_state_dict(normalizer)
            for phase, normalizer in state.get(
                "behavior_normalizers", {}
            ).items()
        }
        for phase in TrainingPhase:
            values = state.get("trusted_feature_history", {}).get(
                phase.value, []
            )
            self._trusted_feature_history[phase.value] = deque(
                (
                    np.asarray(value, dtype=np.float32).copy()
                    for value in values
                ),
                maxlen=self.defense.features.centroid_history,
            )

        policy_only = mode == "policy_only"
        self.risk_agent = self._restore_agent(
            state.get("risk_agent"),
            kind="risk",
            policy_only=policy_only,
            strict=strict,
        )
        use_phase_agent = self.defense.phase_mode == "agent"
        self.phase_agent = (
            self._restore_agent(
                state.get("phase_agent"),
                kind="phase",
                policy_only=policy_only,
                strict=strict,
            )
            if use_phase_agent
            else None
        )

        if strict and self.defense.policy_mode in {"hybrid", "recurrent_dqn"}:
            if self.risk_agent is None:
                raise ValueError(
                    "The checkpoint does not contain a learned risk agent."
                )
            if use_phase_agent and self.phase_agent is None:
                raise ValueError(
                    "The checkpoint does not contain a learned phase agent"
                )

        if policy_only:
            return

        if "quarantine_state" in state:
            self.quarantine_state = {
                key: value.detach().cpu().clone()
                for key, value in state["quarantine_state"].items()
            }
        for client_id, client_state in state.get(
            "client_runtime", {}
        ).items():
            client_id = int(client_id)
            if client_id not in self.clients:
                if strict:
                    raise ValueError(
                        f"Checkpoint contains unknown client id {client_id}."
                    )
                continue
            client = self.clients[client_id]
            client.cluster = ClientCluster(client_state["cluster"])
            client.safe_streak = int(client_state.get("safe_streak", 0))
            client.windows_seen = int(client_state.get("windows_seen", 0))
            client.last_risk_score = float(
                client_state.get("last_risk_score", 0.5)
            )
            client.last_action = str(
                client_state.get("last_action", "audit")
            )
            client.safe_baseline_windows_by_phase = {
                str(phase): int(value)
                for phase, value in client_state.get(
                    "safe_baseline_windows_by_phase", {}
                ).items()
            }
            client.ema_features_by_phase = {
                str(phase): np.asarray(value, dtype=np.float32).copy()
                for phase, value in client_state.get(
                    "ema_features_by_phase", {}
                ).items()
            }
            client.observation_history = deque(
                (
                    np.asarray(value, dtype=np.float32).copy()
                    for value in client_state.get("observation_history", [])
                ),
                maxlen=self.defense.features.history_length,
            )
            client.pending = _restore_pending(client_state.get("pending"))

        self._phase_history = deque(
            (
                np.asarray(value, dtype=np.float32).copy()
                for value in state.get("phase_history", [])
            ),
            maxlen=self.defense.features.history_length,
        )
        self._phase_pending = _restore_pending(state.get("phase_pending"))
        current_sequence = state.get("current_phase_sequence")
        self._current_phase_sequence = (
            np.asarray(current_sequence, dtype=np.float32).copy()
            if current_sequence is not None
            else None
        )
        self._current_phase_action = int(
            state.get("current_phase_action", 0)
        )
        self._current_phase = TrainingPhase(
            state.get("current_phase", TrainingPhase.DETECTION.value)
        )
        self._phase_dwell = int(state.get("phase_dwell", 0))
        self._full_phase_recent = deque(
            (int(value) for value in state.get("full_phase_recent", [])),
            maxlen=10,
        )
        self._client_staleness = int(
            state.get("client_gradient_staleness", 0)
        )
        self._last_round_context = dict(
            state.get("last_round_context", {})
        )
        self._first_attack_round = {
            int(key): int(value)
            for key, value in state.get("first_attack_round", {}).items()
        }
        self._first_detection_round = {
            int(key): int(value)
            for key, value in state.get("first_detection_round", {}).items()
        }
        self._first_attack_window = {
            int(key): int(value)
            for key, value in state.get("first_attack_window", {}).items()
        }
        self._first_detection_window = {
            int(key): int(value)
            for key, value in state.get("first_detection_window", {}).items()
        }
        self._window_counter = int(state.get("observed_window_count", 0))
        self.cumulative_contamination_budget = float(
            state.get("cumulative_contamination_budget", 0.0)
        )
        self.total_shadow_commits = int(
            state.get("total_shadow_commits", 0)
        )
        self.total_shadow_rollbacks = int(
            state.get("total_shadow_rollbacks", 0)
        )
        self.total_quarantine_routes = int(
            state.get("total_quarantine_routes", 0)
        )
        self.last_phase_reward = float(
            state.get("last_phase_reward", float("nan"))
        )
        self._detection_labels = [
            int(value) for value in state.get("detection_labels", [])
        ]
        self._detection_scores = [
            float(value) for value in state.get("detection_scores", [])
        ]
        self.trace = list(state.get("trace", []))
        if "rng_state" in state:
            self._rng.bit_generator.state = state["rng_state"]
