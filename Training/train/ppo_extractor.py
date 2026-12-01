# ppo.py
import os
import math
import re
import time
import numpy as np
from typing import List, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import nullcontext
import pytorch_lightning as pl
from collections import Counter
from types import SimpleNamespace

from Training.zxenv.mask_utils import PaddedActionMasks
from Training.zxenv.subproc_vec_env import SerialVecEnv, SubprocVecEnv

from Training.model_arch.net_utils import build_network, normalize_temporal_model
from Training.model_arch.policy_utils import (
    obs_to_batch,
    policy_logprob_and_entropy,
    require_policy_output,
    scale_policy_output_temperature,
    select_action_batch,
    summarize_raw_obs_batch,
    parse_action_name_bias,
    apply_action_name_bias
)

def _normalize_adv(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x - x.mean()) / (x.std(unbiased=False) + eps)

class PPOLightningGNN(pl.LightningModule):
    @staticmethod
    def _sanitize_metric_suffix(s: str) -> str:
        return re.sub(r"[^0-9a-zA-Z_]+", "_", str(s)).strip("_") or "unknown"

    def __init__(
        self,
        env_fn,
        node_feat_dim: int,
        edge_feat_dim: int,
        emb_dim: int = 256,
        hid_dim: int = 128,
        layers: int = 3,
        rec_dim: int = 256,
        dropout: float = 0.1,
        tbptt_steps: int = 64,
        rollout_steps: int = 512,
        batch_size: int = 256,
        epochs: int = 4,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.02,
        ent_coef_mode: float | None = None,
        ent_coef_node: float | None = None,
        ent_coef_edge: float | None = None,
        auto_entropy_tuning: bool = True,
        entropy_target_mode: float = 0.70,
        entropy_target_node: float = 0.70,
        entropy_target_edge: float = 0.70,
        entropy_tune_lr: float = 3e-4,
        entropy_coef_min: float = 1e-4,
        entropy_coef_max: float = 0.2,
        normalize_branch_entropy: bool = True,
        vf_coef: float = 0.5,
        lr: float = 3e-4,
        num_envs: int = 8,
        action_temperature: float = 1.0,
        use_transformer: bool = True,
        temporal_model: str = "gru",
        seq_context_len: int = 8,
        seq_transformer_layers: int = 2,
        seq_nhead: int = 8,
        seq_ff_mult: int = 4,
        use_prev_signals: bool = True,
        abstract_obs_stack_len: int = 2,
        transformer_layers: int = 2,
        nhead: int = 8,
        ff_mult: int = 4,
        transformer_lr_scale: float = 0.5,
        pretrained_path: str = "",
        make_vec: bool = True,
        action_name_bias: str | dict[str, float] | None = None,
        action_name_bias_anneal_updates: int = 0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["env_fn"])
        # self.envs = [env_fn() for _ in range(num_envs)]
        self.vec = (
            SubprocVecEnv([env_fn for _ in range(num_envs)], start_method="spawn")
            if make_vec
            else SerialVecEnv([env_fn for _ in range(num_envs)])
        )

        self.temporal_model = normalize_temporal_model(temporal_model)
        self.use_prev_signals = bool(use_prev_signals)
        self.abstract_obs_stack_len = max(1, int(abstract_obs_stack_len))

        self.net = build_network(
                gnn_in_dim = node_feat_dim,
                edge_in_dim = edge_feat_dim,
                emb = emb_dim,
                hid = hid_dim,
                layers = layers,
                rec_dim = rec_dim,
                dropout = dropout,
                use_transformer = use_transformer,
                use_prev_signals = self.use_prev_signals,
                abstract_obs_stack_len = self.abstract_obs_stack_len,
                transformer_layers = transformer_layers,
                temporal_model = self.temporal_model,
                seq_context_len = seq_context_len,
                seq_transformer_layers = seq_transformer_layers,
                seq_nhead = seq_nhead,
                seq_ff_mult = seq_ff_mult,
                nhead = nhead,
                ff_mult = ff_mult,
                device = self.device,
                pretrained_path = pretrained_path,
        )
        # PPO hparams
        self.rollout_steps = rollout_steps
        self.batch_size = batch_size
        self.epochs = epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = float(ent_coef)
        self.ent_coef_mode = float(self.ent_coef if ent_coef_mode is None else ent_coef_mode)
        self.ent_coef_node = float(self.ent_coef if ent_coef_node is None else ent_coef_node)
        self.ent_coef_edge = float(self.ent_coef if ent_coef_edge is None else ent_coef_edge)
        self.auto_entropy_tuning = bool(auto_entropy_tuning)
        if self.auto_entropy_tuning:
            self.entropy_target_mode = float(entropy_target_mode)
            self.entropy_target_node = float(entropy_target_node)
            self.entropy_target_edge = float(entropy_target_edge)
            self.entropy_tune_lr = float(entropy_tune_lr)
            self.entropy_coef_min = float(entropy_coef_min)
            self.entropy_coef_max = float(entropy_coef_max)
            if not (self.entropy_coef_min > 0.0 and self.entropy_coef_max > self.entropy_coef_min):
                raise ValueError("entropy_coef_min/max must satisfy 0 < min < max")

            self.log_ent_coef_mode = nn.Parameter(
                torch.tensor(math.log(max(self.ent_coef_mode, self.entropy_coef_min)), dtype=torch.float32)
            )
            self.log_ent_coef_node = nn.Parameter(
                torch.tensor(math.log(max(self.ent_coef_node, self.entropy_coef_min)), dtype=torch.float32)
            )
            self.log_ent_coef_edge = nn.Parameter(
                torch.tensor(math.log(max(self.ent_coef_edge, self.entropy_coef_min)), dtype=torch.float32)
            )
            
        self.normalize_branch_entropy = bool(normalize_branch_entropy)
        self.vf_coef = vf_coef
        self.lr = lr
        self.num_envs = num_envs
        self.action_temperature = float(action_temperature)
        self.action_name_bias = (
            parse_action_name_bias(action_name_bias)
            if isinstance(action_name_bias, str)
            else dict(action_name_bias or {})
        )
        self.action_name_bias_anneal_updates = max(0, int(action_name_bias_anneal_updates))

        self._total_updates_budget = None  # will set in on_train_start
        self._ent_coef_mode_start = float(self.ent_coef_mode)
        self._ent_coef_node_start = float(self.ent_coef_node)
        self._ent_coef_edge_start = float(self.ent_coef_edge)
        self._ent_coef_mode_end = 0.25 * self._ent_coef_mode_start
        self._ent_coef_node_end = 0.25 * self._ent_coef_node_start
        self._ent_coef_edge_end = 0.25 * self._ent_coef_edge_start
        self.alpha_optimizer = None

        self.rec_dim = rec_dim
        self.tbptt_steps = tbptt_steps

        self.automatic_optimization = False

        # per-env recurrent hidden state (actor)
        self.h_actor = torch.zeros(self.net.history_state_len, num_envs, rec_dim)  # moved to device later

        # episodic stats
        self._ep_ret = np.zeros(self.num_envs, dtype=np.float32)
        self._ep_len = np.zeros(self.num_envs, dtype=np.int32)
        self._completed_returns: List[float] = []
        self._completed_lengths: List[int] = []

        self.register_buffer("ppo_update_idx", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_total_env_steps", torch.tensor(0.0, dtype=torch.float32))

        self.transformer_lr_scale = transformer_lr_scale

        self.register_buffer("_kl_beta", torch.tensor(0.0))
        self.target_kl = 0.015  # for clip_eps 0.2

        self._hparams_logged = False
        self._timing = {}

        self.reset_envs()

    def current_action_name_bias_scale(self) -> float:
        if not self.action_name_bias:
            return 0.0
        if self.action_name_bias_anneal_updates <= 0:
            return 1.0
        update_idx = max(0, int(self.ppo_update_idx.detach().item()) - 1)
        progress = min(max(update_idx, 0), self.action_name_bias_anneal_updates)
        return max(0.0, 1.0 - progress / float(self.action_name_bias_anneal_updates))

    def configure_optimizers(self):
        # parameter groups: smaller LR for Transformer
        if hasattr(self.net, "tx") and self.net.tx is not None:
            tx_params, base_params = [], []
            for n, p in self.net.named_parameters():
                if "tx." in n:
                    tx_params.append(p)
                else:
                    base_params.append(p)
            opt = torch.optim.Adam([
                {"params": base_params, "lr": self.lr},
                {"params": tx_params, "lr": self.lr * self.transformer_lr_scale},
            ])
        else:    
            opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        # step-wise anneal
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: self.lr_anneal_factor())
        return [opt], [{"scheduler": sched, "interval": "step"}]

    # def configure_optimizers(self):
    #     return torch.optim.Adam(self.parameters(), lr=self.lr)

    def reset_envs(self):
        self.datas, self.masks = self.vec.reset()
        self.h_actor = self.net.init_history_state(self.num_envs, self.device, dtype=torch.float32)
        abstract_obs_steps = max(0, self.abstract_obs_stack_len - 1)
        self.prev_obs_actor = torch.zeros(
            self.num_envs,
            abstract_obs_steps,
            2 * self.hparams.node_feat_dim,
            device=self.device,
            dtype=torch.float32,
        )
        self.prev_action_actor = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.prev_reward_actor = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.prev_done_actor = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

    def on_train_start(self):
        self.reset_envs()
        # ensure hidden is on device even if reset_envs ran before device was set
        self.h_actor = self.net.init_history_state(self.num_envs, self.device, dtype=torch.float32)
        abstract_obs_steps = max(0, self.abstract_obs_stack_len - 1)
        self.prev_obs_actor = torch.zeros(
            self.num_envs,
            abstract_obs_steps,
            2 * self.hparams.node_feat_dim,
            device=self.device,
            dtype=torch.float32,
        )
        self.prev_action_actor = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.prev_reward_actor = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.prev_done_actor = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        if self.auto_entropy_tuning:
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_ent_coef_mode, self.log_ent_coef_node, self.log_ent_coef_edge],
                lr=self.entropy_tune_lr,
            )
            self._clamp_adaptive_entropy_params()

    @torch.no_grad()
    def total_train_updates_budget(self):
        # Prefer Trainer-provided stepping budget; fallback to constructor hints.
        if self._total_updates_budget is None:
            trainer = getattr(self, "trainer", None)
            if trainer is not None:
                max_steps = int(getattr(trainer, "max_steps", -1) or -1)
                if max_steps > 0:
                    self._total_updates_budget = max_steps
                else:
                    est = int(getattr(trainer, "estimated_stepping_batches", 0) or 0)
                    if est > 0:
                        self._total_updates_budget = est
        if self._total_updates_budget is None:
            self._total_updates_budget = 100000
        return self._total_updates_budget

    def _precision_context(self):
        """Use Lightning's precision plugin context (bf16/fp16) when available."""
        plugin = getattr(getattr(self, "trainer", None), "precision_plugin", None)
        if plugin is not None and hasattr(plugin, "forward_context"):
            return plugin.forward_context()
        return nullcontext()

    def set_action_temperature(self, temperature: float) -> None:
        """Adjust sampling temperature (tau > 0)."""
        self.action_temperature = float(max(temperature, 1e-4))

    def lr_anneal_factor(self):
        # linear from 1 -> 0
        frac = min(1.0, float(self.global_step) / float(self.total_train_updates_budget()))
        return max(0.0, 1.0 - frac)

    def curr_ent_coefs(self) -> tuple[float, float, float]:
        if self.auto_entropy_tuning:
            with torch.no_grad():
                mode_coef, node_coef, edge_coef = self._adaptive_ent_coef_tensors(detach=True)
                return float(mode_coef.item()), float(node_coef.item()), float(edge_coef.item())

        # Hold constant for a warmup window, then anneal
        warm_updates = max(1, getattr(self.hparams, "ent_warmup_updates", 10000))
        if self.global_step < warm_updates:
            return self._ent_coef_mode_start, self._ent_coef_node_start, self._ent_coef_edge_start
        frac = min(1.0, float(self.global_step - warm_updates) / float(self.total_train_updates_budget()))
        mode_coef = self._ent_coef_mode_start * (1.0 - frac) + self._ent_coef_mode_end * frac
        node_coef = self._ent_coef_node_start * (1.0 - frac) + self._ent_coef_node_end * frac
        edge_coef = self._ent_coef_edge_start * (1.0 - frac) + self._ent_coef_edge_end * frac
        return mode_coef, node_coef, edge_coef

    def _adaptive_ent_coef_tensors(self, detach: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mode_coef = self.log_ent_coef_mode.exp()
        node_coef = self.log_ent_coef_node.exp()
        edge_coef = self.log_ent_coef_edge.exp()
        mode_coef = mode_coef.clamp(self.entropy_coef_min, self.entropy_coef_max)
        node_coef = node_coef.clamp(self.entropy_coef_min, self.entropy_coef_max)
        edge_coef = edge_coef.clamp(self.entropy_coef_min, self.entropy_coef_max)
        if detach:
            return mode_coef.detach(), node_coef.detach(), edge_coef.detach()
        return mode_coef, node_coef, edge_coef

    def _clamp_adaptive_entropy_params(self) -> None:
        min_log = math.log(self.entropy_coef_min)
        max_log = math.log(self.entropy_coef_max)
        with torch.no_grad():
            self.log_ent_coef_mode.clamp_(min_log, max_log)
            self.log_ent_coef_node.clamp_(min_log, max_log)
            self.log_ent_coef_edge.clamp_(min_log, max_log)

    @staticmethod
    def _normalize_entropy_by_choices(entropy: torch.Tensor, valid_choices: torch.Tensor) -> torch.Tensor:
        valid_choices = valid_choices.to(dtype=torch.long)
        denom = torch.log(valid_choices.to(dtype=entropy.dtype).clamp_min(2))
        normalized = entropy / denom
        return torch.where(valid_choices > 1, normalized, torch.zeros_like(entropy))


    def _hierarchical_logprob_and_entropy(
        self,
        policy_output,
        mask_padded: PaddedActionMasks,
        actions: torch.Tensor,
        ent_coef_mode: float = 1.0,
        ent_coef_node: float = 1.0,
        ent_coef_edge: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rebuild per-action log probabilities and entropies for a 3-level policy.

        Hierarchy used here:
            mode -> position(node/edge index) -> concrete action index
        """
        logp, mode_probs, mode_entropy, node_branch_entropy, edge_branch_entropy = policy_logprob_and_entropy(
            policy_output=policy_output,
            mask_padded=mask_padded,
            actions=actions,
            normalize_entropy_by_choices_fn=self._normalize_entropy_by_choices,
            normalize_branch_entropy=self.normalize_branch_entropy,
        )
        entropy = (float(ent_coef_mode) * mode_entropy
                + mode_probs[:, 0] * float(ent_coef_node) * node_branch_entropy
                + mode_probs[:, 1] * float(ent_coef_edge) * edge_branch_entropy
                )
        return logp, entropy, mode_entropy,node_branch_entropy, edge_branch_entropy


    @torch.no_grad()
    def _select_action(
        self,
        data_list,
        mask_list,
        h_in: torch.Tensor,
        prev_obs: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        prev_reward: torch.Tensor | None = None,
        prev_done: torch.Tensor | None = None,
    ):
        """
        Select an action given a batch of observations and their action masks.
        Args:
            data_list : List[torch_geometric.data.Data]
                A list of graph observations, one per environment in the batch.
            mask_list : List[np.ndarray]
                A list of action masks corresponding to each observation.
            h_in : torch.Tensor
                The initial recurrent hidden state with shape (1, B, self.rec_dim).
            prev_obs : torch.Tensor | None
                Previous abstract observation summaries, shape (B, K-1, 2*node_feat_dim).
            prev_action : torch.Tensor | None
                Previous-step action id, shape (B,).
            prev_reward : torch.Tensor | None
                Previous-step reward, shape (B,).
            prev_done : torch.Tensor | None
                Previous-step done flag (0/1), shape (B,).
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            flat_action: (B,)
            logprob: (B,)
            values: (B,)
            h_out: (1, B, self.rec_dim)
        """

        return select_action_batch(
            net = self.net,
            data_list = data_list,
            mask_list = mask_list,
            device = self.device,
            action_temperature = self.action_temperature,
            action_name_bias=self.action_name_bias,
            action_name_bias_scale=self.current_action_name_bias_scale(),
            h_in = h_in,
            prev_obs = prev_obs,
            prev_action = prev_action,
            prev_reward = prev_reward,
            prev_done = prev_done,
        )

    def _step_envs(self, actions: torch.Tensor):
        """Steps the vectorized environments with the provided actions and updates episodic statistics.
        Args:
            actions (torch.Tensor): A tensor of shape (B,) containing the actions to take in each environment.
        Process:
        0. actions: [B] torch tensor on device
        1. move to cpu numpy
        2. step vec env
        3. update episodic stats
        4. return env outputs
        Returns:
            tuple[list[Data], list[np.ndarray], np.ndarray, np.ndarray, list[dict]]:
            datas: length-B list of torch_geometric.data.Data objects for the next observations.
            masks: length-B list of numpy action masks aligned with the corresponding datas.
            rewards: numpy array of shape (B,) containing scalar rewards from each environment.
            dones: numpy array of shape (B,) with boolean (0/1) termination indicators per environment.
            infos: length-B list of auxiliary dictionaries returned by each environment step.
        """
        # actions: [B] on cuda; move to cpu ints
        a_np = actions.detach().to("cpu").numpy()
        datas, masks, rewards, dones, infos = self.vec.step(a_np)
        # episodic stats
        for i in range(self.num_envs):
            r, d = float(rewards[i]), bool(dones[i])
            self._ep_ret[i] += r
            self._ep_len[i] += 1
            if d:
                self._completed_returns.append(self._ep_ret[i])
                self._completed_lengths.append(self._ep_len[i])
                self._ep_ret[i] = 0.0
                self._ep_len[i] = 0
        return datas, masks, rewards, dones, infos

    @staticmethod
    def _split_episode_infos(infos):
        process, terminals, truncations = [], [], []
        for info in infos:
            if not isinstance(info, dict):
                continue
            if info.get("terminated"):
                if info.get("truncated"):
                    truncations.append(info)
                terminals.append(info)
            else:
                process.append(info)
        return process, terminals, truncations

    def _log_payload_group(self, payloads, prefix: str, keys: tuple[str, ...]):
        if not payloads:
            return
        self.log_scalar(f"{prefix}/count", float(len(payloads)))
        for key in keys:
            values = [info.get(key) for info in payloads if info.get(key) is not None]
            if not values:
                continue
            tensor = torch.as_tensor(values, dtype=torch.float32, device=self.device)
            self.log_scalar(f"{prefix}/{key}_mean", tensor.mean())
            self.log_scalar(f"{prefix}/{key}_min", tensor.min())
            self.log_scalar(f"{prefix}/{key}_max", tensor.max())

    def _log_episode_payloads(self, process_payloads, terminal_payloads, truncated_payloads):
        process_keys = (
            "uncovered_nodes",
            "cycle_length",
            "incompatible_connections",
            "incompatible_connections_norm",
            "circuit_like_distance",
            "delta_distance",
            "delta_uncovered",
            "delta_cycle",
            "delta_incompatible_connections",
            "delta_incompatible_connections_norm",
            "delta_high",
            "step_count",
        )
        terminal_keys = (
            "final_t",
            "final_cnot",
            "final_gates",
            "final_score",
            "final_score_norm",
            "initial_t",
            "initial_cnot",
            "initial_gates",
            "extracted",
            "incompatible_connections",
            "incompatible_connections_norm",
            "delta_incompatible_connections",
            "delta_incompatible_connections_norm",
            "step_count",
        )
        initial_keys = (
            "initial_distance",
            "initial_t",
            "initial_cnot",
            "initial_gates",
        )
        truncated_keys = (
            "final_circuit_distance",
            "distance_to_initial",
            "final_uncovered",
            "final_cycle_length",
            "incompatible_connections",
            "incompatible_connections_norm",
            "final_incompatible_connections",
            "final_incompatible_connections_norm",
            "delta_incompatible_connections",
            "delta_incompatible_connections_norm",
            "step_count",
        )


        self._log_payload_group(process_payloads, "progress", process_keys)
        self._log_payload_group(terminal_payloads, "terminal", terminal_keys)
        self._log_payload_group(terminal_payloads, "initial", initial_keys)
        self._log_payload_group(truncated_payloads, "truncated", truncated_keys)

    def _log_training_params(self) -> None:
        ent_coef_mode, ent_coef_node, ent_coef_edge = self.curr_ent_coefs()
        self.log_scalar("training/ent_coef_mode", ent_coef_mode)
        self.log_scalar("training/ent_coef_node", ent_coef_node)
        self.log_scalar("training/ent_coef_edge", ent_coef_edge)
        self.log_scalar("training/auto_entropy_tuning", float(self.auto_entropy_tuning))
        if self.auto_entropy_tuning:
            self.log_scalar("training/ent_target_mode", self.entropy_target_mode)
            self.log_scalar("training/ent_target_node", self.entropy_target_node)
            self.log_scalar("training/ent_target_edge", self.entropy_target_edge)
        self.log_scalar("training/normalize_branch_entropy", float(self.normalize_branch_entropy))
        if self.optimizers() is not None:
            self.log_scalar("training/lr", self.optimizers().param_groups[0]["lr"])
        self.log_scalar("training/action_temperature", self.action_temperature)
        self.log_counter("train/ppo_update", self.ppo_update_idx, prog_bar=True)
        self.log_counter("train/env_steps", self._total_env_steps, prog_bar=True)
        self.log_counter("train/optimizer_step", self.global_step)
        self.log_scalar("training/rollout_steps(T)", self.rollout_steps)
        self.log_scalar("training/batch_size(B)", self.batch_size)
        self.log_scalar("training/num_envs", self.num_envs)
        self.log_scalar("training/use_prev_signals", float(self.use_prev_signals))
        self.log_scalar("training/abstract_obs_stack_len", float(self.abstract_obs_stack_len))
        
        if hasattr(self.net, "tx_alpha"):
            tx_alpha = self.net.tx_alpha
            if isinstance(tx_alpha, torch.Tensor):
                tx_alpha = torch.sigmoid(tx_alpha).detach().item()
            self.log_scalar("training/tx_alpha_sigmoid", tx_alpha)

    def on_train_end(self):
        try:
            self.vec.close()
        except Exception:
            pass

    def collect_rollout(self):
        """Collect a rollout of experience from the vectorized environments.
        Returns:
            Tuple containing:
            - data_buf: list of length T of length B lists of torch_geometric.data.Data objects
            - mask_buf: list of length T of length B numpy arrays (action masks)
            - act: torch.Tensor of shape (T, B) with actions taken
            - logp: torch.Tensor of shape (T, B) with log probabilities of actions
            - val: torch.Tensor of shape (T, B) with value estimates
            - rew: torch.Tensor of shape (T, B) with rewards received
            - done: torch.Tensor of shape (T, B) with done flags
            - last_value: torch.Tensor of shape (B,) with value estimates for the last observation
            - process_payloads: list of info dicts from non-terminal steps
            - terminal_payloads: list of info dicts from terminal steps
            - truncated_payloads: list of info dicts from truncated steps
            - truncated: torch.Tensor of shape (T, B) with truncated flags
        """
        rollout_start = time.perf_counter()
        data_buf, mask_buf, act_buf, logp_buf, val_buf = [], [], [], [], []
        prev_obs_buf = []
        prev_action_buf, prev_reward_buf, prev_done_buf = [], [], []
        rew_buf, done_buf, info_buf = [], [], []
        truncated_buf = []
        mode_buf = []
        edge_valid_buf = []
        action_name_counts = Counter()
        h = self.h_actor  # [1,B,rec_dim]
        prev_obs = self.prev_obs_actor
        prev_action = self.prev_action_actor
        prev_reward = self.prev_reward_actor
        prev_done = self.prev_done_actor
        for _ in range(self.rollout_steps):
            prev_obs_buf.append(prev_obs.clone())
            prev_action_buf.append(prev_action.clone())
            prev_reward_buf.append(prev_reward.clone())
            prev_done_buf.append(prev_done.clone())

            select_start = time.perf_counter()
            action, logp, value, h_next, policy_info = self._select_action(
                self.datas,
                self.masks,
                h,
                prev_obs=prev_obs,
                prev_action=prev_action,
                prev_reward=prev_reward,
                prev_done=prev_done,
            )
            self._record_timing("rollout_select_action", time.perf_counter() - select_start)
            data_buf.append(self.datas)
            mask_buf.append(self.masks)
            act_buf.append(action)
            logp_buf.append(logp)
            val_buf.append(value)
            mode_buf.append(policy_info["mode"])
            edge_valid_buf.append(policy_info["edge_valid"])

            env_start = time.perf_counter()
            self.datas, self.masks, rewards, dones, infos = self._step_envs(action)
            self._record_timing("rollout_env_step", time.perf_counter() - env_start)
            
            rew_buf.append(torch.from_numpy(rewards).to(torch.float32))
            done_buf.append(torch.from_numpy(dones.astype(np.float32)))
            info_buf.append(infos)
            truncated_flags = torch.tensor(
                [bool(info.get("truncated", False)) if isinstance(info, dict) else False for info in infos],
                dtype=torch.bool,
            )
            truncated_buf.append(truncated_flags)
            for info in infos:
                name = info.get("action_name") if isinstance(info, dict) else None
                if name:
                    action_name_counts[name] += 1
            # carry hidden and zero where episodes ended
            h = h_next # tensor shaped (1, num_envs, rec_dim).
            if np.any(dones):
                dmask = torch.from_numpy(dones.astype(np.bool_)).to(self.device)
                h[:, dmask, :] = 0

            summary_start = time.perf_counter()
            curr_obs_summary = summarize_raw_obs_batch(
                self.datas,
                feat_dim=int(self.hparams.node_feat_dim),
            ).to(self.device)
            self._record_timing("rollout_obs_summary", time.perf_counter() - summary_start)
            if prev_obs.size(1) > 0:
                prev_obs = torch.roll(prev_obs, shifts=1, dims=1)
                prev_obs[:, 0, :] = curr_obs_summary
            prev_action = action.detach().to(torch.float32)
            prev_reward = torch.from_numpy(rewards).to(device=self.device, dtype=torch.float32)
            prev_done = torch.from_numpy(dones.astype(np.float32)).to(device=self.device)
            if np.any(dones):
                prev_obs[dmask, :, :] = 0
                prev_action[dmask] = 0
                prev_reward[dmask] = 0
            
        # stash latest actor hidden for next update loop
        self.h_actor = h.detach()
        self.prev_obs_actor = prev_obs.detach()
        self.prev_action_actor = prev_action.detach()
        self.prev_reward_actor = prev_reward.detach()
        self.prev_done_actor = prev_done.detach()
        with torch.no_grad():
            bootstrap_start = time.perf_counter()
            _, _, last_value, _, _ = self._select_action(
                self.datas,
                self.masks,
                self.h_actor,
                prev_obs=self.prev_obs_actor,
                prev_action=self.prev_action_actor,
                prev_reward=self.prev_reward_actor,
                prev_done=self.prev_done_actor,
            )
            self._record_timing("rollout_bootstrap_value", time.perf_counter() - bootstrap_start)

        act = torch.stack(act_buf)               # [T,B]
        logp = torch.stack(logp_buf)             # [T,B]
        val = torch.stack(val_buf)               # [T,B]
        rew = torch.stack(rew_buf)               # [T,B]
        done = torch.stack(done_buf)             # [T,B]
        truncated = torch.stack(truncated_buf)   # [T,B]
        mode_seq = torch.stack(mode_buf)         # [T,B]
        edge_valid_seq = torch.stack(edge_valid_buf)  # [T,B]
        prev_obs_seq = torch.stack(prev_obs_buf)        # [T,B,K-1,2*node_feat_dim]
        prev_action_seq = torch.stack(prev_action_buf)  # [T,B]
        prev_reward_seq = torch.stack(prev_reward_buf)  # [T,B]
        prev_done_seq = torch.stack(prev_done_buf)      # [T,B]

        # flatten infos from every env × step so we can aggregate by termination state
        flat_infos = [info for infos in info_buf for info in infos if isinstance(info, dict)]
        process_payloads, terminal_payloads, truncated_payloads = self._split_episode_infos(flat_infos)
        self._record_timing("rollout_total", time.perf_counter() - rollout_start)

        return (
            data_buf,mask_buf, act, logp, val,
            rew, done,
            last_value.squeeze(-1),
            process_payloads,
            terminal_payloads,
            truncated_payloads,
            truncated,
            mode_seq,
            edge_valid_seq,
            prev_obs_seq,
            prev_action_seq,
            prev_reward_seq,
            prev_done_seq,
            action_name_counts
        )


    @torch.no_grad()
    def compute_gae(self, rewards, values, dones, last_value,truncated):
        # rewards/values/dones: [T,B], last_value: [B]
        device = self.device
        rewards = rewards.to(device=device, dtype=torch.float32)
        values = values.to(device=device, dtype=torch.float32)
        dones = dones.to(device=device, dtype=torch.bool)
        last_value = last_value.to(device=device, dtype=torch.float32)
        truncated = truncated.to(device=device, dtype=torch.bool)

        T, B = rewards.shape
        adv = torch.zeros_like(rewards)
        lastgaelam = torch.zeros(B, device=device)
        for t in reversed(range(T)):
            real_done = (dones[t] > 0) & ~(truncated[t] > 0) # treat truncated as nonterminal
            next_nonterminal = 1.0 - real_done.float()
            next_values = last_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_values * next_nonterminal - values[t]
            lastgaelam = delta + self.gamma * self.gae_lambda * next_nonterminal * lastgaelam
            adv[t] = lastgaelam
        returns = adv + values
        return adv, returns

    def training_step(self,batch, batch_idx):
        self._reset_timing()
        train_step_start = time.perf_counter()
        opt = self.optimizers()
        alpha_opt = self.alpha_optimizer if self.auto_entropy_tuning else None
        self.ppo_update_idx += 1

        # 1) Rollout
        rollout_phase_start = time.perf_counter()
        (
            data_list,mask_list, act, logp, val,
            rew, done,
            last_value,
            process_payloads,
            terminal_payloads,
            truncated_payloads,
            truncated,
            mode_seq,
            edge_valid_seq,
            prev_obs_seq,
            prev_action_seq,
            prev_reward_seq,
            prev_done_seq,
            action_name_counts
        ) = self.collect_rollout()
        self._record_timing("training_rollout_phase", time.perf_counter() - rollout_phase_start)
        self._total_env_steps += self.rollout_steps * self.num_envs
        total_actions = sum(action_name_counts.values())
        if total_actions > 0:
            for name, count in action_name_counts.items():
                self.log_scalar(f"action_frac/{name}", count / total_actions)
                self.log_counter(f"action_count/{name}", count)


        # 2) GAE
        gae_start = time.perf_counter()
        adv, ret = self.compute_gae(rew.detach(), val.detach(), done.detach(), last_value.detach(), truncated.detach())
        self._record_timing("gae", time.perf_counter() - gae_start)
        rollout_T, B = act.shape

        real_done = (done > 0) & ~(truncated > 0)
        with torch.no_grad():
            self._log_training_params()
            self.log_scalar("rollout/reward_mean", rew.float().mean(), prog_bar=True)
            self.log_scalar("rollout/done_mean", done.float().mean())
            self.log_scalar("rollout/real_done", real_done.float().mean(), prog_bar=True)
            done_mean = done.float().mean()
            done_denom = done_mean.clamp_min(1e-8)
            self.log_scalar("rollout/real_done_frac", real_done.float().mean() / done_denom, prog_bar=True)
            self.log_scalar("rollout/trunc_frac", truncated.float().mean() / done_denom, prog_bar=True)
            self.log_scalar("rollout/mode_node_frac", (mode_seq == 0).float().mean())
            self.log_scalar("rollout/mode_edge_frac", (mode_seq == 1).float().mean())
            self.log_scalar("rollout/mode_global_frac", (mode_seq == 2).float().mean())
            edge_valid_denom = edge_valid_seq.float().sum().clamp_min(1.0)
            edge_chosen_and_valid = ((mode_seq == 1) & edge_valid_seq).float().sum()
            self.log_scalar("rollout/edge_valid_frac", edge_valid_seq.float().mean())
            self.log_scalar("rollout/edge_choose_given_valid", edge_chosen_and_valid / edge_valid_denom)
            self.log_scalar("rollout/reward_std", rew.float().std(unbiased=False))
            term_count = len(terminal_payloads)
            if term_count > 0:
                success_count = sum(
                    1 for p in terminal_payloads if isinstance(p, dict) and p.get("final_t") is not None
                )
                self.log_scalar("rollout/extract_success_rate", success_count / max(1, term_count))

                by_source_total = {}
                by_source_success = {}
                for p in terminal_payloads:
                    if not isinstance(p, dict):
                        continue
                    src = str(p.get("data_source", "unknown"))
                    by_source_total[src] = int(by_source_total.get(src, 0)) + 1
                    if p.get("final_t") is not None:
                        by_source_success[src] = int(by_source_success.get(src, 0)) + 1
                for src, total_i in by_source_total.items():
                    safe_src = self._sanitize_metric_suffix(src)
                    suc_i = int(by_source_success.get(src, 0))
                    self.log_scalar(f"rollout/source_terminal_frac_{safe_src}", float(total_i) / max(1, term_count))
                    self.log_scalar(f"rollout/source_success_rate_{safe_src}", float(suc_i) / max(1, total_i))

            try:
                source_counts = self.vec.get_source_sample_counts()
            except Exception:
                source_counts = {}
            if isinstance(source_counts, dict) and source_counts:
                total_samples = int(sum(int(v) for v in source_counts.values()))
                for src, cnt in source_counts.items():
                    safe_src = self._sanitize_metric_suffix(src)
                    frac = float(cnt) / max(1, total_samples)
                    self.log_scalar(f"rollout/source_sample_frac_{safe_src}", frac)

            v_flat  = val.detach().reshape(rollout_T, B).flatten()
            r_flat  = ret.detach().reshape(rollout_T, B).flatten()
            var_y = torch.var(r_flat, unbiased=False)
            ev = 1.0 - torch.var(r_flat - v_flat, unbiased=False) / (var_y + 1e-8)
            self.log_scalar("value/explained_variance", ev)
  
            self._log_episode_payloads(process_payloads, terminal_payloads, truncated_payloads)


        # accumulators for logging
        pg_losses, v_losses, entropies, kls, clipfracs = [], [], [], [], []
        alpha_losses = []
        mode_ent_means, node_ent_means, edge_ent_means = [], [], []

        act_all = act.to(self.device)
        logp_old_all = logp.to(self.device)
        val_old_all = val.to(self.device)
        adv_all = _normalize_adv(adv.to(self.device))
        ret_all = ret.to(self.device)
        done_all = done.to(self.device).bool()
        prev_obs_all = prev_obs_seq.to(self.device)
        prev_action_all = prev_action_seq.to(self.device)
        prev_reward_all = prev_reward_seq.to(self.device)
        prev_done_all = prev_done_seq.to(self.device)

        target_kl = 0.02  # you already used this

        opt = self.optimizers()

        ppo_epochs = max(1, int(self.epochs))
        total_samples = 0
        skipped_nonfinite = 0
        optimizer_steps_this_update = 0
        stop_early = False
        ppo_update_start = time.perf_counter()
        for _ in range(ppo_epochs):
            h_train = self.net.init_history_state(B, self.device, dtype=torch.float32)

            for start_t in range(0, rollout_T, self.tbptt_steps):
                end_t = min(rollout_T, start_t + self.tbptt_steps)
                T_chunk = end_t - start_t
                env_mb_size = max(1, min(B, int(self.batch_size) // max(1, T_chunk)))
                env_perm = torch.randperm(B, device=self.device)
                h_next_full = h_train.clone()

                for mb_start in range(0, B, env_mb_size):
                    env_idx = env_perm[mb_start:mb_start + env_mb_size]
                    B_mb = int(env_idx.numel())
                    if B_mb == 0:
                        continue

                    flat_data_list = []
                    flat_mask_list = []
                    env_idx_cpu = env_idx.detach().to("cpu").tolist()
                    for b in env_idx_cpu:
                        for t_idx in range(start_t, end_t):
                            flat_data_list.append(data_list[t_idx][b])
                            flat_mask_list.append(mask_list[t_idx][b])

                    def _flatten_chunk_env(tensor_seq):
                        chunk = tensor_seq[start_t:end_t, env_idx]
                        chunk = chunk.transpose(0, 1).contiguous()
                        return chunk.view(B_mb * T_chunk, *chunk.shape[2:])

                    actions_mb = _flatten_chunk_env(act_all)
                    logp_old_mb = _flatten_chunk_env(logp_old_all)
                    adv_mb = _flatten_chunk_env(adv_all)
                    ret_mb = _flatten_chunk_env(ret_all)
                    v_old_mb = _flatten_chunk_env(val_old_all)
                    prev_obs_mb = _flatten_chunk_env(prev_obs_all)
                    prev_action_mb = _flatten_chunk_env(prev_action_all)
                    prev_reward_mb = _flatten_chunk_env(prev_reward_all)
                    prev_done_mb = _flatten_chunk_env(prev_done_all)

                    obs_batch_start = time.perf_counter()
                    data_batch, mask_batch = obs_to_batch(flat_data_list, flat_mask_list, self.device)
                    self._record_timing("ppo_obs_to_batch", time.perf_counter() - obs_batch_start)
                    opt.zero_grad(set_to_none=True)

                    forward_start = time.perf_counter()
                    with self._precision_context():
                        out = require_policy_output(self.net(
                            data_batch,
                            h_train[:, env_idx, :],
                            prev_obs=prev_obs_mb,
                            prev_action=prev_action_mb,
                            prev_reward=prev_reward_mb,
                            prev_done=prev_done_mb,
                            B=B_mb,
                            T=T_chunk,
                        ))

                        out = scale_policy_output_temperature(out, temperature=self.action_temperature)
                        out = apply_action_name_bias(
                            out,
                            self.action_name_bias,
                            scale=self.current_action_name_bias_scale(),
                        )
                        values = out.values
                        h_next_mb = out.h_out
                        if self.auto_entropy_tuning:
                            ent_coef_mode_t, ent_coef_node_t, ent_coef_edge_t = self._adaptive_ent_coef_tensors(detach=True)
                            ent_coef_mode = float(ent_coef_mode_t.item())
                            ent_coef_node = float(ent_coef_node_t.item())
                            ent_coef_edge = float(ent_coef_edge_t.item())
                        else:
                            ent_coef_mode, ent_coef_node, ent_coef_edge = self.curr_ent_coefs()

                        logp_new, entropy_vec, mode_entropy_vec, node_branch_entropy_vec, edge_branch_entropy_vec = self._hierarchical_logprob_and_entropy(
                            out,
                            mask_batch,
                            actions_mb,
                            ent_coef_mode=ent_coef_mode,
                            ent_coef_node=ent_coef_node,
                            ent_coef_edge=ent_coef_edge,
                        )
                        entropy = entropy_vec.mean()

                        finite_mask = (
                            torch.isfinite(logp_new)
                            & torch.isfinite(logp_old_mb)
                            & torch.isfinite(values)
                            & torch.isfinite(adv_mb)
                            & torch.isfinite(ret_mb)
                        )
                        total_samples += int(finite_mask.numel())
                        skipped_nonfinite += int((~finite_mask).sum().item())
                        if not finite_mask.any():
                            loss = values.new_zeros(())
                            pg_loss = values.new_zeros(())
                            v_loss = values.new_zeros(())
                            kl_est = values.new_zeros(())
                            ratio = values.new_ones((1,))
                        else:
                            logp_new_f = logp_new[finite_mask]
                            logp_old_f = logp_old_mb[finite_mask]
                            adv_f = adv_mb[finite_mask]
                            ret_f = ret_mb[finite_mask]
                            v_old_f = v_old_mb[finite_mask]
                            values_f = values[finite_mask]

                            log_ratio = (logp_new_f - logp_old_f).clamp(min=-20.0, max=20.0)
                            ratio = log_ratio.exp()
                            unclipped = ratio * adv_f
                            clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_f
                            pg_loss = -torch.min(unclipped, clipped).mean()

                            v_clipped = v_old_f + (values_f - v_old_f).clamp(-self.clip_eps, self.clip_eps)
                            v_loss_unclipped = F.mse_loss(values_f, ret_f, reduction="mean")
                            v_loss_clipped = F.mse_loss(v_clipped, ret_f, reduction="mean")
                            v_loss = torch.max(v_loss_unclipped, v_loss_clipped)

                            kl_est = (logp_old_f - logp_new_f).mean()
                        loss = pg_loss + self.vf_coef * v_loss - entropy + self._kl_beta * kl_est
                    self._record_timing("ppo_forward_loss", time.perf_counter() - forward_start)

                    pg_loss = pg_loss.to(torch.float32)
                    v_loss = v_loss.to(torch.float32)
                    entropy = entropy.to(torch.float32)
                    kl_est = kl_est.to(torch.float32)
                    loss = loss.to(torch.float32)

                    backward_start = time.perf_counter()
                    self.manual_backward(loss)
                    nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)
                    self._record_timing("ppo_backward_clip", time.perf_counter() - backward_start)

                    opt_step_start = time.perf_counter()
                    opt.step()
                    self._record_timing("ppo_optimizer_step", time.perf_counter() - opt_step_start)
                    optimizer_steps_this_update += 1

                    if self.auto_entropy_tuning and (alpha_opt is not None):
                        alpha_start = time.perf_counter()
                        mode_coef_t, node_coef_t, edge_coef_t = self._adaptive_ent_coef_tensors(detach=False)
                        mode_entropy_mean = mode_entropy_vec.detach().mean()
                        node_entropy_mean = node_branch_entropy_vec.detach().mean()
                        edge_entropy_mean = edge_branch_entropy_vec.detach().mean()

                        alpha_loss = (
                            mode_coef_t * (mode_entropy_mean - self.entropy_target_mode)
                            + node_coef_t * (node_entropy_mean - self.entropy_target_node)
                            + edge_coef_t * (edge_entropy_mean - self.entropy_target_edge)
                        )
                        alpha_opt.zero_grad(set_to_none=True)
                        self.manual_backward(alpha_loss)
                        alpha_opt.step()
                        self._clamp_adaptive_entropy_params()
                        alpha_losses.append(alpha_loss.detach().to(torch.float32))
                        mode_ent_means.append(mode_entropy_mean.to(torch.float32))
                        node_ent_means.append(node_entropy_mean.to(torch.float32))
                        edge_ent_means.append(edge_entropy_mean.to(torch.float32))
                        self._record_timing("ppo_alpha_update", time.perf_counter() - alpha_start)

                    with torch.no_grad():
                        if finite_mask.any():
                            approx_kl = (logp_old_mb[finite_mask] - logp_new[finite_mask]).mean()
                        else:
                            approx_kl = torch.zeros((), device=self.device, dtype=torch.float32)
                        clipfrac = (torch.abs(ratio - 1.0) > self.clip_eps).float().mean() if finite_mask.any() else approx_kl.new_zeros(())
                        pg_losses.append(pg_loss.detach())
                        v_losses.append(v_loss.detach())
                        entropies.append(entropy.detach())
                        kls.append(approx_kl.detach())
                        clipfracs.append(clipfrac.detach())
                        h_next_full[:, env_idx, :] = h_next_mb.detach()

                        if approx_kl > 1.5 * target_kl:
                            stop_early = True
                            break

                h_next = h_next_full.detach()

                last_done = done_all[end_t - 1]
                if last_done.any():
                    mask = (~last_done).view(1, -1, 1).to(h_next.dtype)
                    h_train = h_next * mask
                else:
                    h_train = h_next

                if stop_early:
                    break

            if stop_early:
                break

        self._record_timing("ppo_update_total", time.perf_counter() - ppo_update_start)

        def _mean_or_zero(tensors: list[torch.Tensor]) -> torch.Tensor:
            if len(tensors) == 0:
                return torch.zeros((), dtype=torch.float32, device=self.device)
            return torch.stack(tensors).mean()

        metrics = {
            "loss/policy": _mean_or_zero(pg_losses),
            "loss/value": _mean_or_zero(v_losses),
            "loss/entropy": _mean_or_zero(entropies),
            "ppo/approx_kl": _mean_or_zero(kls),
            "ppo/clipfrac": _mean_or_zero(clipfracs),
            "stats/return_mean": ret.detach().mean(),
            "stats/return_std": ret.detach().std(unbiased=False),
            "train/optimizer_steps_per_update": optimizer_steps_this_update,
            "debug/nonfinite_frac": float(skipped_nonfinite) / max(1, total_samples),
        }
        if self.auto_entropy_tuning:
            metrics.update({
                "loss/alpha": _mean_or_zero(alpha_losses),
                "entropy/mode_mean": _mean_or_zero(mode_ent_means),
                "entropy/node_mean": _mean_or_zero(node_ent_means),
                "entropy/edge_mean": _mean_or_zero(edge_ent_means),
            })
        if len(self._completed_returns) > 0:
            metrics.update({
                "stats/ep_return_mean": torch.tensor(float(np.mean(self._completed_returns)), device=self.device),
                "stats/ep_len_mean": torch.tensor(float(np.mean(self._completed_lengths)), device=self.device),
                "stats/episodes": torch.tensor(len(self._completed_returns), device=self.device),
            })
            self._completed_returns.clear()
            self._completed_lengths.clear()

        self._record_timing("training_step_total", time.perf_counter() - train_step_start)
        self._log_timing_metrics()

        # Show KL on the progress bar for visibility; all metrics still go to the logger
        self.log_scalars(metrics, prog_bar_keys=("loss/policy", "stats/return_mean", "ppo/approx_kl"))



    # ---------------- Logging helpers ----------------
    def _reset_timing(self):
        self._timing = {}

    def _record_timing(self, name: str, elapsed_sec: float):
        stats = self._timing.setdefault(str(name), {"total": 0.0, "count": 0})
        stats["total"] += float(elapsed_sec)
        stats["count"] += 1

    def _log_timing_metrics(self):
        for name, stats in self._timing.items():
            total = float(stats["total"])
            count = int(stats["count"])
            self.log_scalar(f"time/{name}_sec", total)
            self.log_scalar(f"time/{name}_count", float(count))
            self.log_scalar(f"time/{name}_mean_sec", total / max(1, count))

    def _to_float_tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x.detach().to(torch.float32)
        return torch.tensor(float(x), dtype=torch.float32)
    
    def log_scalar(self, name, value, prog_bar=False, sync_dist=False):
        """
        Use for real-valued metrics that can be reduced (loss, KL, entropy, returns, etc.)
        """
        v = self._to_float_tensor(value)
        self.log(
            name,
            v,
            on_step=True,
            on_epoch=False,
            prog_bar=prog_bar,
            logger=True,
            sync_dist=sync_dist,
        )

    def log_scalars(self, metrics: dict, prog_bar_keys=(), sync_dist=False):
        """
        Batch log of scalar metrics; prog_bar_keys is an iterable of names to show on the progress bar.
        """
        for k, v in metrics.items():
            self.log_scalar(k, v, prog_bar=(k in prog_bar_keys), sync_dist=sync_dist)

    def log_counter(self, name, value, step=None, prog_bar=False):
        """
        Use for integer counters. Lightning logging receives a float so it can
        handle progress bar display and logger dispatch consistently.
        """
        if isinstance(value, torch.Tensor):
            value = int(value.detach().item())
        else:
            value = int(value)

        self.log(
            name,
            float(value),
            on_step=True,
            on_epoch=False,
            prog_bar=prog_bar,
            logger=True,
        )

    # -------------------------------------------------
