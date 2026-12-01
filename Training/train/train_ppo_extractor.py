import argparse
import os
import multiprocessing as mp

# Set multiprocessing start method to 'spawn' before any other imports that might initialize CUDA
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

from datetime import datetime

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import Callback, ModelCheckpoint, LearningRateMonitor, TQDMProgressBar
from pytorch_lightning.strategies import DDPStrategy

# Optional SwanLab
try:
    from swanlab.integration.pytorch_lightning import SwanLabLogger
    import swanlab
    HAS_SWAN = True
except Exception:
    HAS_SWAN = False

# Local modules
from Training.zxenv.Resetters_Graph import (
    Resetter_TransformedGraphBank,
    Resetter_TransformedGraphBankMulti,
)
from Training.zxenv.env_configs import Extract2CircuitEnvConfig, RewardConfig, ZXEnvConfig
from Training.zxenv.env_extract2circuit import Extract2CircuitEnv
from Training.zxenv.own_constants import NODE_FEATURE_DIM, N_EDGE_ATTR
from Training.train.ppo_extractor import PPOLightningGNN
from Training.train.mix_utils import AutoMixWeightsCallback


class StepsDataset(torch.utils.data.Dataset):
    """Dummy dataset that triggers one optimizer step per epoch."""
    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return 0  # unused


def build_exp_name(args, data_steps_override=None):
    data_steps = args.data_steps if data_steps_override is None else int(data_steps_override)
    return (
        f"nq[{args.num_qubits_min}-{args.num_qubits_max}]_"
        f"gates[{args.min_gates}-{args.max_gates}]_"
        f"T{args.p_t}_H{args.p_h}_S{args.p_s}_CX{args.p_cnot}_X{args.p_not}_"
        f"length{args.data_length}_"
        f"seed{args.data_seed}_"
        f"steps{data_steps}"
    )


def parse_csv_list(s: str, cast_fn):
    if not s:
        return []
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(cast_fn(x))
    return out


def build_logger(args, save_root: str, train_exp_name: str):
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

    if args.logger_type == "none":
        return False

    return TensorBoardLogger(
        save_dir=os.path.join(save_root, "tb"),
        name=None,
        default_hp_metric=False,
        version=".",
    )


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
        ordered_keys = [
            "train/ppo_update",
            "train/optimizer_step",
            "train/env_steps",
            "rollout/extract_success_rate",
            "rollout/real_done_frac",
            "rollout/trunc_frac",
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
        dynamic_keys = [
            key for key in sorted(metrics.keys())
            if key.startswith("rollout/source_success_rate_")
            or key.startswith("rollout/source_terminal_frac_")
            or key.startswith("mix/weight_")
        ]
        parts = []
        for key in ordered_keys + dynamic_keys:
            if key not in metrics:
                continue
            value = self._to_float(metrics[key])
            if value is None:
                continue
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
            trainer.print(f"[train step {step}] {message}")
            self._last_printed_step = step


class ManualLatestCheckpoint(Callback):
    """Always keep a recent resumable checkpoint, independent of top-k metrics."""

    def __init__(self, dirpath: str, every_n_steps: int = 0):
        super().__init__()
        self.dirpath = dirpath
        self.every_n_steps = max(0, int(every_n_steps))
        self._last_saved_step = -1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.every_n_steps <= 0:
            return
        step = int(trainer.global_step)
        if step <= 0 or step == self._last_saved_step:
            return
        if self._last_saved_step >= 0 and (step - self._last_saved_step) < self.every_n_steps:
            return
        if self._last_saved_step < 0 and step < self.every_n_steps:
            return

        os.makedirs(self.dirpath, exist_ok=True)
        latest_path = os.path.join(self.dirpath, "latest_manual.ckpt")
        step_path = os.path.join(self.dirpath, f"manual_step={step}.ckpt")
        trainer.save_checkpoint(step_path)
        trainer.save_checkpoint(latest_path)
        self._last_saved_step = step
        trainer.print(f"[manual checkpoint] saved {step_path} and latest_manual.ckpt")


def resolve_mix_config(args):
    args.mix_data_enabled = False
    args.mix_bank_items = []

    if not getattr(args, "mix_data_steps_csv", ""):
        return
    mix_steps = parse_csv_list(args.mix_data_steps_csv, int)
    if not mix_steps:
        return

    mix_weights = parse_csv_list(args.mix_data_weights_csv, float)
    if not mix_weights:
        mix_weights = [1.0] * len(mix_steps)
    if len(mix_weights) != len(mix_steps):
        raise ValueError("mix_data_weights_csv length must match mix_data_steps_csv length.")

    explicit_paths = parse_csv_list(args.mix_bank_paths_csv, str)
    if explicit_paths and len(explicit_paths) != len(mix_steps):
        raise ValueError("mix_bank_paths_csv length must match mix_data_steps_csv length.")

    mix_items = []
    for i, data_steps in enumerate(mix_steps):
        tag = f"steps{int(data_steps)}"
        if explicit_paths:
            bank_path_i = explicit_paths[i]
        else:
            exp_name_i = build_exp_name(args, data_steps_override=data_steps)
            bank_path_i = os.path.join(args.data_dir, f"TransformedGraphBank_{exp_name_i}.pkl")
        mix_items.append((tag, bank_path_i, float(mix_weights[i])))

    args.mix_data_enabled = True
    args.mix_bank_items = mix_items
    if not args.mix_target_tag:
        args.mix_target_tag = f"steps{int(args.data_steps)}"


def build_env_fn(args, bank_path):
    """Factory returning a fresh extract-only environment instance each time it's called."""
    def make_env():
        if bool(args.mix_data_enabled):
            resetter = Resetter_TransformedGraphBankMulti(
                bank_items=args.mix_bank_items,
                seed=None if args.resetter_seed < 0 else args.resetter_seed,
                shuffle=True,
            )
        else:
            resetter = Resetter_TransformedGraphBank(
                bank_path=bank_path,
                seed=None if args.resetter_seed < 0 else args.resetter_seed,
                shuffle=True,
            )
        env = Extract2CircuitEnv(
            Extract2CircuitEnvConfig(
                base=ZXEnvConfig(
                    max_steps=args.env_max_steps,
                    resetter=resetter,
                    max_graph_nodes=getattr(args, "max_graph_nodes", 0),
                    max_graph_edges=getattr(args, "max_graph_edges", 0),
                    oversize_resample_attempts=getattr(args, "oversize_resample_attempts", 0),
                ),
                reward=RewardConfig(
                    step_penalty=args.step_penalty,
                    cnot_reward=getattr(args, "cnot_reward", 0.0),
                    t_reward=getattr(args, "t_reward", 0.0),
                    gate_reward=getattr(args, "gate_reward", 0.0),
                    finish_bonus_base=getattr(args, "finish_bonus_base", 10),
                    reward_normalized=bool(getattr(args, "reward_normalized", 0)),
                    amplify=getattr(args, "amplify", 1.0),
                    incompatibility_weight=getattr(args, "incompatibility_weight", 1.0),
                ),
                score_normalized=bool(getattr(args, "score_normalized", 0)),
            )
        )
        return env
    return make_env

def train(args):

    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("medium")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    train_exp_name =(
        f"Extractor_ppo_"
        f"{args.exp_name}_"
        f"{timestamp}"
    )
    save_root = os.path.join(args.save_dir, train_exp_name)
    os.makedirs(save_root, exist_ok=True)

    logger = build_logger(args, save_root, train_exp_name)


    bank_path = os.path.join(args.data_dir, f"TransformedGraphBank_{args.exp_name}.pkl")
    env_fn = build_env_fn(args, bank_path)
    ckpt_path = getattr(args, "resume_from", None)
    if not ckpt_path:
        ckpt_path = None
    pretrained_init_path = getattr(args,"pretrained_from", "")
    if ckpt_path and pretrained_init_path:
        print("[train_ppo] Both --resume_from and --pretrained_from are set; using --resume_from for full-state resume and ignoring --pretrained_from.")
        pretrained_init_path = ""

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
        action_name_bias=args.action_name_bias,
        action_name_bias_anneal_updates=args.action_name_bias_anneal_updates,
        ent_coef=args.ent_coef,
        ent_coef_mode=getattr(args, "ent_coef_mode", None),
        ent_coef_node=getattr(args, "ent_coef_node", None),
        ent_coef_edge=getattr(args, "ent_coef_edge", None),
        auto_entropy_tuning=bool(getattr(args, "auto_entropy_tuning", 0)),
        entropy_target_mode=getattr(args, "entropy_target_mode", None),
        entropy_target_node=getattr(args, "entropy_target_node", None),
        entropy_target_edge=getattr(args, "entropy_target_edge", None),
        entropy_tune_lr=getattr(args, "entropy_tune_lr", None),
        entropy_coef_min=getattr(args, "entropy_coef_min", None),
        entropy_coef_max=getattr(args, "entropy_coef_max", None),
        normalize_branch_entropy=bool(getattr(args, "normalize_branch_entropy", 1)),
        vf_coef=args.vf_coef,
        lr=args.lr,
        num_envs=args.num_envs,
        action_temperature=getattr(args, "action_temperature", 1.0),
        use_transformer=bool(getattr(args, "use_transformer", 0)),
        transformer_layers=int(getattr(args, "transformer_layers", 2)),
        temporal_model=getattr(args, "temporal_model", "gru"),
        seq_context_len=getattr(args, "seq_context_len", 10),
        seq_transformer_layers=getattr(args, "seq_transformer_layers", 2),
        seq_nhead=getattr(args, "seq_nhead", 8),
        seq_ff_mult=getattr(args, "seq_ff_mult", 4),
        use_prev_signals=bool(getattr(args, "use_prev_signals", 0)),
        abstract_obs_stack_len=getattr(args, "abstract_obs_stack_len", 1),
        nhead=getattr(args, "nhead", 8),
        ff_mult=getattr(args, "ff_mult", 4),
        pretrained_path=(pretrained_init_path if pretrained_init_path else ""),
        make_vec=bool(args.make_vec),
    )

    ckpt_dir = os.path.join(save_root, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)


    monitor_metric = args.ckpt_monitor_metric
    monitor_mode = args.ckpt_monitor_mode
    filename_pat = args.ckpt_filename

    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename=filename_pat,
        monitor=monitor_metric,
        mode=monitor_mode,
        save_top_k=args.save_top_k,
        save_last=True,
        save_on_train_epoch_end=False,
        every_n_train_steps=args.ckpt_every_n_steps,
        auto_insert_metric_name=False,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")
    progress_bar = TQDMProgressBar(refresh_rate=1, leave=True)

    callbacks = [checkpoint_callback, progress_bar]
    if args.manual_latest_ckpt_every_n_steps > 0:
        callbacks.append(ManualLatestCheckpoint(ckpt_dir, args.manual_latest_ckpt_every_n_steps))
    if args.logger_type == "none":
        callbacks.append(ConsoleMetricsPrinter(args.console_log_every_n_steps))
    else:
        callbacks.append(lr_monitor)
    if getattr(args, "mix_data_steps_csv", ""):
        mix_callback = AutoMixWeightsCallback(
            enabled=bool(args.mix_auto_adjust),
            every_n_steps=args.mix_adjust_every_n_steps,
            target_tag=args.mix_target_tag,
            up_threshold=args.mix_up_threshold,
            down_threshold=args.mix_down_threshold,
            transfer_step=args.mix_transfer_step,
            target_weight_min=args.mix_target_weight_min,
            target_weight_max=args.mix_target_weight_max,
        )
        callbacks.append(mix_callback)


    strategy = "auto"
    if args.devices and int(args.devices) > 1:
        strategy = DDPStrategy(find_unused_parameters=False)

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        max_steps=args.max_train_steps if args.max_train_steps > 0 else None,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        accumulate_grad_batches=1,
        gradient_clip_val=None,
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

    steps_ds = StepsDataset()
    steps_loader = DataLoader(steps_ds, batch_size=1, num_workers=0, shuffle=False, pin_memory=False)
    trainer.fit(agent, train_dataloaders=steps_loader, ckpt_path=ckpt_path)

    if args.logger_type == "swanlab" and HAS_SWAN:
        try:
            swanlab.finish()
        except Exception:
            pass


if __name__ == "__main__":
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    parser = argparse.ArgumentParser(description="PPO-GNN training for ZXCalculus with PyTorch Lightning")

    
    # Repro
    parser.add_argument("--seed", type=int, default=42)

    # IO / Logging
    parser.add_argument("--save_dir", type=str, default="./runs")
    parser.add_argument("--logger_type", type=str, default="tensorboard", choices=["tensorboard", "swanlab", "none"])
    parser.add_argument("--logger_project", type=str, default="ZX-rule")
    parser.add_argument("--console_log_every_n_steps", type=int, default=10,
                        help="Print metrics every N optimizer steps when logger_type=none.")

    parser.add_argument("--resume_from", type=str, default="", help="Path to a checkpoint to resume from.")
    parser.add_argument(
        "--pretrained_from",
        type=str,
        default="",
        help="Path to pretrained policy weights/checkpoint used only for initialization (does not resume optimizer/scheduler/global step).",
    )

    # Hardware
    parser.add_argument("--accelerator", type=str, default="gpu", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--precision", type=str, default="16-mixed")

    # Trainer schedule
    parser.add_argument("--max_epochs", type=int, default=1000)
    parser.add_argument("--max_train_steps", type=int, default=0, help="Optional hard stop on total trainer steps (0 = ignore).")
    parser.add_argument("--ckpt_every_n_steps", type=int, default=1000)
    parser.add_argument("--save_top_k", type=int, default=3)
    parser.add_argument("--ckpt_monitor_metric", type=str, default="stats/return_mean")
    parser.add_argument("--ckpt_monitor_mode", type=str, default="max", choices=["min", "max"])
    parser.add_argument("--ckpt_filename", type=str, default="step={step}-retmean={stats_return_mean:.3f}")
    parser.add_argument("--manual_latest_ckpt_every_n_steps", type=int, default=0,
                        help="Save step and latest_manual checkpoints at batch boundaries after N optimizer steps; 0 disables.")


    # PPO hyperparameters
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--make_vec", type=int, default=1, choices=[0, 1],
                        help="1=SubprocVecEnv (default), 0=SerialVecEnv.")
    parser.add_argument("--rollout_steps", type=int, default=2048, help="Samples per env per update.")
    parser.add_argument("--tbptt_steps", type=int, default=128)  # truncated BPTT steps
    parser.add_argument("--minibatch_size", type=int, default=512)
    parser.add_argument("--ppo_epochs", type=int, default=4, help="Epochs of optimization per rollout.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_eps", type=float, default=0.15)
    parser.add_argument("--ent_coef", type=float, default=0.02)
    parser.add_argument("--ent_coef_mode", type=float, default=None, help="Entropy coefficient for mode selector. None -> fallback to ent_coef.")
    parser.add_argument("--ent_coef_node", type=float, default=None, help="Entropy coefficient for node branch. None -> fallback to ent_coef.")
    parser.add_argument("--ent_coef_edge", type=float, default=None, help="Entropy coefficient for edge branch. None -> fallback to ent_coef.")
    parser.add_argument("--auto_entropy_tuning", type=int, default=1, help="Enable online adaptive tuning for entropy coefficients (1=on, 0=off).")
    parser.add_argument("--entropy_target_mode", type=float, default=0.70, help="Target normalized entropy for mode branch.")
    parser.add_argument("--entropy_target_node", type=float, default=0.70, help="Target normalized entropy for node branch.")
    parser.add_argument("--entropy_target_edge", type=float, default=0.70, help="Target normalized entropy for edge branch.")
    parser.add_argument("--entropy_tune_lr", type=float, default=3e-4, help="Learning rate for adaptive entropy coefficients.")
    parser.add_argument("--entropy_coef_min", type=float, default=1e-4, help="Lower clamp bound for adaptive entropy coefficients.")
    parser.add_argument("--entropy_coef_max", type=float, default=0.2, help="Upper clamp bound for adaptive entropy coefficients.")
    parser.add_argument("--normalize_branch_entropy", type=int, default=1, help="Normalize mode/node/edge branch entropy by valid action count (1=on, 0=off).")
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--action_temperature", type=float, default=1.0, help="Softmax temperature for action sampling (1=no scaling).")
    parser.add_argument(
        "--action_name_bias",
        type=str,
        default="",
        help="Comma-separated initial logit biases by action_name, e.g. 'copy=0.7,lcomp=0.5,add_node=-0.8'.",
    )
    parser.add_argument(
        "--action_name_bias_anneal_updates",
        type=int,
        default=0,
        help="Linearly anneal action_name_bias to 0 over this many PPO updates. 0 keeps the bias constant.",
    )

    # GNN model dims
    parser.add_argument("--emb_dim", type=int, default=256)
    parser.add_argument("--hid_dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--rec_dim", type=int, default=256)  # GRU hidden size
    parser.add_argument("--temporal_model", type=str, default="gru", choices=["gru", "tx"], help="Temporal core type: gru or tx.")
    parser.add_argument("--seq_context_len", type=int, default=8, help="Short temporal context length for Transformer history.")
    parser.add_argument("--seq_transformer_layers", type=int, default=2)
    parser.add_argument("--seq_nhead", type=int, default=8)
    parser.add_argument("--seq_ff_mult", type=int, default=4)
    parser.add_argument("--use_prev_signals", type=int, default=1, help="Use previous-step action/reward/done as additional recurrent input (1=on, 0=off).")
    parser.add_argument("--abstract_obs_stack_len", type=int, default=2, help="Number of abstract observation summaries to expose (1=current only, K=current plus K-1 previous summaries).")



    # Environment (ZXCalculus)
    parser.add_argument("--env_max_steps", type=int, default=100)
    parser.add_argument("--step_penalty", type=float, default=0.02)
    parser.add_argument("--cnot_reward", type=float, default=0.0)
    parser.add_argument("--t_reward", type=float, default=0.0)
    parser.add_argument("--gate_reward", type=float, default=0.0, help="Reward for reducing any gate (not just T or CNOT).")
    parser.add_argument("--finish_bonus_base", type=float, default=5.0)
    parser.add_argument("--max_graph_nodes", type=int, default=0, help="Skip graphs with more than this many nodes (0 disables the guard).")
    parser.add_argument("--max_graph_edges", type=int, default=0, help="Skip graphs with more than this many edges (0 disables the guard).")
    parser.add_argument("--oversize_resample_attempts", type=int, default=64, help="Max attempts to resample a smaller graph during reset before giving up.")
    parser.add_argument("--reward_normalized", type=int, default=0, help="Whether to normalize reward components by initial graph size (for better stability across different problem sizes).")
    parser.add_argument("--score_normalized", type=int, default=1, help="Whether to normalize final score.")
    parser.add_argument("--amplify", type=float, default=1.0, help="Reward amplification factor (for easier tuning and scaling of rewards).")
    parser.add_argument("--incompatibility_weight", type=float, default=1.0, help="Weight of incompatible connections in the circuit-like distance and reward.")

    # Resetter (random circuit generator)
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory containing graph bank pickle files.")
    parser.add_argument("--data_length", type=int, default=1000, help="Number of graphs in the graph bank pickle file.")
    parser.add_argument("--data_seed", type=int, default=0, help="Random seed for graph generation (for reproducibility).")
    parser.add_argument("--num_qubits_min", type=int, default=2)
    parser.add_argument("--num_qubits_max", type=int, default=6)
    parser.add_argument("--min_gates", type=int, default=5)
    parser.add_argument("--max_gates", type=int, default=30)
    parser.add_argument("--p_t", type=float, default=0.2)
    parser.add_argument("--p_h", type=float, default=0.2)
    parser.add_argument("--p_s", type=float, default=0.2)
    parser.add_argument("--p_cnot", type=float, default=0.2)
    parser.add_argument("--p_not", type=float, default=0.2)
    parser.add_argument("--data_steps", type=int, default=100, help="Number of random rewrite steps to apply to each circuit in the bank during graph generation.")
    parser.add_argument("--resetter_seed", type=int, default=-1, help="-1 = random each reset")
    parser.add_argument("--mix_data_steps_csv", type=str, default="", help="Comma-separated data_steps list to mix, e.g. '10,15,20,50'.")
    parser.add_argument("--mix_data_weights_csv", type=str, default="", help="Comma-separated weights aligned with mix_data_steps_csv.")
    parser.add_argument("--mix_bank_paths_csv", type=str, default="", help="Optional comma-separated explicit bank paths aligned with mix_data_steps_csv.")
    parser.add_argument("--mix_auto_adjust", type=int, default=0, help="Automatically adjust mixed source weights during training.")
    parser.add_argument("--mix_target_tag", type=str, default="", help="Target source tag to increase, e.g. steps50. Empty -> auto from data_steps.")
    parser.add_argument("--mix_adjust_every_n_steps", type=int, default=200)
    parser.add_argument("--mix_up_threshold", type=float, default=0.75)
    parser.add_argument("--mix_down_threshold", type=float, default=0.45)
    parser.add_argument("--mix_transfer_step", type=float, default=0.05)
    parser.add_argument("--mix_target_weight_min", type=float, default=0.30)
    parser.add_argument("--mix_target_weight_max", type=float, default=0.90)

 

    # Transformer/Recurrent options (shared)
    parser.add_argument("--use_transformer", type=int, default=True)
    parser.add_argument("--transformer_layers", type=int, default=2)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--ff_mult", type=int, default=5)
    args = parser.parse_args()

    args.exp_name = build_exp_name(args)
    resolve_mix_config(args)
    train(args)
