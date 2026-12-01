from __future__ import annotations

import argparse
import os
import multiprocessing as mp
from datetime import datetime

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

try:
    from swanlab.integration.pytorch_lightning import SwanLabLogger
    import swanlab

    HAS_SWAN = True
except Exception:
    HAS_SWAN = False

from Training.zxenv.Resetters_Circuit import Resetter_CircuitBank
from Training.zxenv.env_configs import OptCircuitEnvConfig, RewardConfig, ZXEnvConfig
from Training.zxenv.env_optimize_circuit import OptCircuitEnv
from Training.zxenv.own_constants import NODE_FEATURE_DIM, N_EDGE_ATTR

try:
    from .ppo_optimizer import PPOLightningGNN
except ImportError:
    from Training.train.ppo_optimizer import PPOLightningGNN


class StepsDataset(torch.utils.data.Dataset):
    """Dummy dataset that triggers a fixed number of PPO updates per epoch."""

    def __init__(self, ppo_updates_per_epoch: int):
        self.ppo_updates_per_epoch = max(1, int(ppo_updates_per_epoch))

    def __len__(self):
        return self.ppo_updates_per_epoch

    def __getitem__(self, idx):
        return 0


class ConsoleMetricsPrinter(Callback):
    def __init__(self, every_n_steps: int = 10):
        super().__init__()
        self.every_n_steps = max(1, int(every_n_steps))
        self._last_printed_step = -1

    @staticmethod
    def _to_float(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu()
            return float(value.item()) if value.numel() == 1 else float(value.mean().item())
        try:
            return float(value)
        except Exception:
            return None

    def _format_metrics(self, metrics: dict) -> str:
        keys = [
            "training/updates",
            "training/total_env_steps",
            "rollout/extracted_rate",
            "rollout/t_reduced_mean",
            "rollout/cnot_reduced_mean",
            "rollout/gates_reduced_mean",
            "rollout/final_score_norm_minus_ref_mean",
            "stats/return_mean",
            "stats/ep_return_mean",
            "stats/ep_len_mean",
            "loss/policy",
            "loss/value",
            "loss/entropy",
            "ppo/approx_kl",
            "ppo/clipfrac",
            "debug/nonfinite_frac",
        ]
        parts = []
        for key in keys:
            if key not in metrics:
                continue
            value = self._to_float(metrics[key])
            if value is not None:
                parts.append(f"{key}={value:.4f}")
        return ", ".join(parts)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero:
            return
        step = int(trainer.global_step)
        if step <= 0 or step == self._last_printed_step:
            return
        if step != 1 and (step % self.every_n_steps) != 0:
            return
        message = self._format_metrics(dict(trainer.callback_metrics))
        if message:
            trainer.print(f"[optimizer-ppo step {step}] {message}")
            self._last_printed_step = step


def build_exp_name(args) -> str:
    return (
        f"nq[{args.num_qubits_min}-{args.num_qubits_max}]_"
        f"gates[{args.min_gates}-{args.max_gates}]_"
        f"T{args.p_t}_H{args.p_h}_S{args.p_s}_CX{args.p_cnot}_X{args.p_not}_"
        f"length{args.data_length}_"
        f"seed{args.data_seed}"
    )


def resolve_bank_path(args) -> str:
    if args.bank_path:
        return args.bank_path
    return os.path.join(args.data_dir, f"CircuitBank_{args.exp_name}.pkl")


def build_logger(args, save_root: str, train_exp_name: str):
    if args.logger_type == "none":
        return False

    if args.logger_type == "swanlab" and HAS_SWAN:
        try:
            swanlab.login(save=True)
        except Exception:
            pass
        logger = SwanLabLogger(
            project=args.logger_project,
            experiment_name=train_exp_name,
            logdir=os.path.join(save_root, "swanlab"),
            log_model="all",
        )
        logger.log_hyperparams(vars(args))
        return logger

    return TensorBoardLogger(
        save_dir=os.path.join(save_root, "tb"),
        name=None,
        default_hp_metric=False,
        version=".",
    )


def build_env_fn(args, bank_path: str):
    def make_env():
        resetter = Resetter_CircuitBank(
            bank_path=bank_path,
            seed=None if args.resetter_seed < 0 else args.resetter_seed,
            shuffle=True,
        )
        return OptCircuitEnv(
            OptCircuitEnvConfig(
                base=ZXEnvConfig(
                    max_steps=args.env_max_steps,
                    resetter=resetter,
                    max_graph_nodes=args.max_graph_nodes if args.max_graph_nodes > 0 else None,
                    max_graph_edges=args.max_graph_edges if args.max_graph_edges > 0 else None,
                    oversize_resample_attempts=args.oversize_resample_attempts,
                    add_global_node=True,
                    valid_stop_step=args.valid_stop_step,
                    allow_stop=True,
                    model_extractor=args.extractor_path if args.extractor_path else None,
                ),
                reward=RewardConfig(
                    step_penalty=args.step_penalty,
                    cnot_reward=args.cnot_reward,
                    t_reward=args.t_reward,
                    gate_reward=args.gate_reward,
                    finish_bonus_base=args.finish_bonus_base,
                    truncation_penalty=args.truncation_penalty,
                    reference_gap_reward=args.reference_gap_reward,
                    cnot_damage_penalty=args.cnot_damage_penalty,
                    gate_damage_penalty=args.gate_damage_penalty,
                    dual_bad_penalty=args.dual_bad_penalty,
                    reference_gap_loss_penalty=args.reference_gap_loss_penalty,
                    t_ref_loss_penalty=args.t_ref_loss_penalty,
                    cnot_ref_loss_penalty=args.cnot_ref_loss_penalty,
                    gate_ref_loss_penalty=args.gate_ref_loss_penalty,
                    reward_normalized=bool(args.reward_normalized),
                    amplify=args.amplify,
                ),
                revisit_penalty=args.revisit_penalty,
                stall_steps_limit=args.stall_steps_limit,
                extractor_stochastic=bool(args.extractor_stochastic),
                extractor_temperature=args.extractor_temperature,
                extractor_max_steps=args.extractor_max_steps,
                extractor_timeout_s=args.extractor_timeout_s,
            )
        )

    return make_env


def train(args) -> None:
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("medium")

    if not args.exp_name:
        args.exp_name = build_exp_name(args)

    bank_path = resolve_bank_path(args)
    if not os.path.exists(bank_path):
        raise FileNotFoundError(f"Missing circuit bank: {bank_path}")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    train_exp_name = args.run_name or f"Optimizer_ppo_{args.exp_name}_{timestamp}"
    save_root = os.path.join(args.save_dir, train_exp_name)
    os.makedirs(save_root, exist_ok=True)

    logger = build_logger(args, save_root, train_exp_name)
    env_fn = build_env_fn(args, bank_path)

    ckpt_path = args.resume_from if args.resume_from else None
    pretrained_init_path = args.pretrained_from if (args.pretrained_from and not ckpt_path) else ""
    if ckpt_path and args.pretrained_from:
        print(
            "[train_ppo_optimizer] Both --resume_from and --pretrained_from are set; "
            "using --resume_from for full-state resume and ignoring --pretrained_from.",
            flush=True,
        )

    agent = PPOLightningGNN(
        env_fn=env_fn,
        node_feat_dim=NODE_FEATURE_DIM,
        edge_feat_dim=N_EDGE_ATTR,
        emb_dim=args.emb_dim,
        hid_dim=args.hid_dim,
        layers=args.layers,
        rec_dim=args.rec_dim,
        tbptt_steps=args.tbptt_steps,
        rollout_steps=args.rollout_steps,
        batch_size=args.minibatch_size,
        epochs=args.ppo_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        ent_coef=args.ent_coef,
        ent_coef_mode=args.ent_coef_mode,
        ent_coef_node=args.ent_coef_node,
        ent_coef_edge=args.ent_coef_edge,
        auto_entropy_tuning=bool(args.auto_entropy_tuning),
        entropy_target_mode=args.entropy_target_mode,
        entropy_target_node=args.entropy_target_node,
        entropy_target_edge=args.entropy_target_edge,
        entropy_tune_lr=args.entropy_tune_lr,
        entropy_coef_min=args.entropy_coef_min,
        entropy_coef_max=args.entropy_coef_max,
        normalize_branch_entropy=bool(args.normalize_branch_entropy),
        vf_coef=args.vf_coef,
        lr=args.lr,
        num_envs=args.num_envs,
        action_temperature=args.action_temperature,
        use_transformer=bool(args.use_transformer),
        temporal_model=args.temporal_model,
        seq_context_len=args.seq_context_len,
        seq_transformer_layers=args.seq_transformer_layers,
        seq_nhead=args.seq_nhead,
        seq_ff_mult=args.seq_ff_mult,
        use_prev_signals=bool(args.use_prev_signals),
        abstract_obs_stack_len=args.abstract_obs_stack_len,
        transformer_layers=args.transformer_layers,
        nhead=args.nhead,
        ff_mult=args.ff_mult,
        transformer_lr_scale=args.transformer_lr_scale,
        pretrain=bool(pretrained_init_path),
        pretrained_path=pretrained_init_path if pretrained_init_path else None,
        make_vec=bool(args.make_vec),
        t_reward=args.t_reward,
        cnot_reward=args.cnot_reward,
    )

    ckpt_dir = os.path.join(save_root, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="step={step}-retmean={stats_return_mean:.3f}",
        monitor="stats/return_mean",
        mode="max",
        save_top_k=args.save_top_k,
        save_last=True,
        save_on_train_epoch_end=False,
        every_n_train_steps=args.ckpt_every_n_steps,
        auto_insert_metric_name=False,
    )

    callbacks = [checkpoint_callback]
    if args.logger_type == "none":
        callbacks.append(ConsoleMetricsPrinter(args.console_log_every_n_steps))
    else:
        callbacks.append(LearningRateMonitor(logging_interval="step"))

    strategy = "auto"
    if args.devices and int(args.devices) > 1:
        strategy = DDPStrategy(find_unused_parameters=False)

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        max_steps=args.max_train_steps if args.max_train_steps > 0 else -1,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        logger=logger,
        callbacks=callbacks,
        strategy=strategy,
        log_every_n_steps=1,
        enable_checkpointing=True,
        default_root_dir=save_root,
        limit_train_batches=1.0,
        num_sanity_val_steps=0,
        enable_progress_bar=True,
    )

    steps_ds = StepsDataset(args.ppo_updates_per_epoch)
    steps_loader = DataLoader(steps_ds, batch_size=1, num_workers=0, shuffle=False, pin_memory=False)
    trainer.fit(agent, train_dataloaders=steps_loader, ckpt_path=ckpt_path)

    if args.logger_type == "swanlab" and HAS_SWAN:
        try:
            swanlab.finish()
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PPO fine-tuning for the ZX circuit optimizer.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="./runs")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--logger_type", type=str, default="tensorboard", choices=["tensorboard", "swanlab", "none"])
    parser.add_argument("--logger_project", type=str, default="ZX-optimizer")
    parser.add_argument("--console_log_every_n_steps", type=int, default=10)
    parser.add_argument("--resume_from", type=str, default="")
    parser.add_argument("--pretrained_from", type=str, default="")
    parser.add_argument("--accelerator", type=str, default="gpu", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--precision", type=str, default="16-mixed")

    parser.add_argument("--max_epochs", type=int, default=1000)
    parser.add_argument("--max_train_steps", type=int, default=0)
    parser.add_argument("--ppo_updates_per_epoch", type=int, default=1)
    parser.add_argument("--ckpt_every_n_steps", type=int, default=1000)
    parser.add_argument("--save_top_k", type=int, default=3)

    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--make_vec", type=int, default=1)
    parser.add_argument("--rollout_steps", type=int, default=2048)
    parser.add_argument("--tbptt_steps", type=int, default=128)
    parser.add_argument("--minibatch_size", type=int, default=512)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_eps", type=float, default=0.15)
    parser.add_argument("--ent_coef", type=float, default=0.02)
    parser.add_argument("--ent_coef_mode", type=float, default=None)
    parser.add_argument("--ent_coef_node", type=float, default=None)
    parser.add_argument("--ent_coef_edge", type=float, default=None)
    parser.add_argument("--auto_entropy_tuning", type=int, default=1)
    parser.add_argument("--entropy_target_mode", type=float, default=0.70)
    parser.add_argument("--entropy_target_node", type=float, default=0.70)
    parser.add_argument("--entropy_target_edge", type=float, default=0.70)
    parser.add_argument("--entropy_tune_lr", type=float, default=3e-4)
    parser.add_argument("--entropy_coef_min", type=float, default=1e-4)
    parser.add_argument("--entropy_coef_max", type=float, default=0.2)
    parser.add_argument("--normalize_branch_entropy", type=int, default=1)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--action_temperature", type=float, default=1.0)

    parser.add_argument("--emb_dim", type=int, default=256)
    parser.add_argument("--hid_dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--rec_dim", type=int, default=256)
    parser.add_argument("--use_transformer", type=int, default=1)
    parser.add_argument("--transformer_layers", type=int, default=2)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--ff_mult", type=int, default=5)
    parser.add_argument("--transformer_lr_scale", type=float, default=0.5)
    parser.add_argument("--temporal_model", type=str, default="gru", choices=["gru", "tx"])
    parser.add_argument("--seq_context_len", type=int, default=8)
    parser.add_argument("--seq_transformer_layers", type=int, default=2)
    parser.add_argument("--seq_nhead", type=int, default=8)
    parser.add_argument("--seq_ff_mult", type=int, default=4)
    parser.add_argument("--use_prev_signals", type=int, default=1)
    parser.add_argument("--abstract_obs_stack_len", type=int, default=2)

    parser.add_argument("--env_max_steps", type=int, default=100)
    parser.add_argument("--step_penalty", type=float, default=0.02)
    parser.add_argument("--cnot_reward", type=float, default=1.0)
    parser.add_argument("--t_reward", type=float, default=1.0)
    parser.add_argument("--gate_reward", type=float, default=0.0)
    parser.add_argument("--finish_bonus_base", type=float, default=5.0)
    parser.add_argument("--truncation_penalty", type=float, default=0.0)
    parser.add_argument("--reference_gap_reward", type=float, default=0.0)
    parser.add_argument("--cnot_damage_penalty", type=float, default=0.0)
    parser.add_argument("--gate_damage_penalty", type=float, default=0.0)
    parser.add_argument("--dual_bad_penalty", type=float, default=0.0)
    parser.add_argument("--reference_gap_loss_penalty", type=float, default=0.0)
    parser.add_argument("--t_ref_loss_penalty", type=float, default=0.0)
    parser.add_argument("--cnot_ref_loss_penalty", type=float, default=0.0)
    parser.add_argument("--gate_ref_loss_penalty", type=float, default=0.0)
    parser.add_argument("--max_graph_nodes", type=int, default=0)
    parser.add_argument("--max_graph_edges", type=int, default=0)
    parser.add_argument("--oversize_resample_attempts", type=int, default=64)
    parser.add_argument("--revisit_penalty", type=float, default=0.0)
    parser.add_argument("--stall_steps_limit", type=int, default=0)
    parser.add_argument("--reward_normalized", type=int, default=1)
    parser.add_argument("--amplify", type=float, default=1.0)
    parser.add_argument("--valid_stop_step", type=int, default=5)
    parser.add_argument("--extractor_path", type=str, default="")
    parser.add_argument("--extractor_stochastic", type=int, default=0)
    parser.add_argument("--extractor_temperature", type=float, default=1.0)
    parser.add_argument("--extractor_max_steps", type=int, default=300)
    parser.add_argument("--extractor_timeout_s", type=float, default=0.0)

    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--bank_path", type=str, default="")
    parser.add_argument("--exp_name", type=str, default="")
    parser.add_argument("--data_length", type=int, default=1000)
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--num_qubits_min", type=int, default=2)
    parser.add_argument("--num_qubits_max", type=int, default=6)
    parser.add_argument("--min_gates", type=int, default=5)
    parser.add_argument("--max_gates", type=int, default=30)
    parser.add_argument("--p_t", type=float, default=0.2)
    parser.add_argument("--p_h", type=float, default=0.2)
    parser.add_argument("--p_s", type=float, default=0.1)
    parser.add_argument("--p_cnot", type=float, default=0.4)
    parser.add_argument("--p_not", type=float, default=0.1)
    parser.add_argument("--resetter_seed", type=int, default=-1)
    return parser


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    train(build_parser().parse_args())
