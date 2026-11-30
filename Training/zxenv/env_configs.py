from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class ZXEnvConfig:
    max_steps: int = 10000
    resetter: Any = None
    max_graph_nodes: Optional[int] = None
    max_graph_edges: Optional[int] = None
    oversize_resample_attempts: int = 64
    add_global_node: bool = True
    valid_stop_step: int = 0
    allow_stop: bool = True
    model_extractor: Optional[str] = None


@dataclass(frozen=True)
class RewardConfig:
    step_penalty: float = 0.01
    cnot_reward: float = 0.5
    t_reward: float = 0.5
    gate_reward: float = 0.1
    finish_bonus_base: float = 5.0
    truncation_penalty: float = 0.0
    extraction_failure_penalty: float = 0.0
    reference_gap_reward: float = 0.0
    cnot_damage_penalty: float = 0.0
    gate_damage_penalty: float = 0.0
    dual_bad_penalty: float = 0.0
    reference_gap_loss_penalty: float = 0.0
    t_ref_loss_penalty: float = 0.0
    cnot_ref_loss_penalty: float = 0.0
    gate_ref_loss_penalty: float = 0.0
    reward_normalized: bool = True
    amplify: float = 1.0
    incompatibility_weight: float = 1.0


@dataclass(frozen=True)
class Extract2CircuitEnvConfig:
    base: ZXEnvConfig
    reward: RewardConfig = RewardConfig()
    score_normalized: bool = True


@dataclass(frozen=True)
class OptCircuitEnvConfig:
    base: ZXEnvConfig
    reward: RewardConfig
    revisit_penalty: float = 0.0
    stall_steps_limit: int = 0
    extractor_stochastic: bool = True
    extractor_temperature: float = 1.0
    extractor_max_steps: int = 300
    extractor_timeout_s: float = 0.0
