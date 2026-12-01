#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import random
from dataclasses import dataclass

import torch
from torch.distributions import Categorical
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch

from Training.zxenv.action_hierarchy import (
    existed_edge_mask,
    existed_mode_mask,
    existed_node_mask,
    split_flat_actions,
)
from Training.model_arch.net_utils import (
    build_network,
    build_save_paths,
    get_device,
    load_resume_checkpoint,
    log_device_info,
    resolve_init_paths,
    write_latest_links,
)
from Training.model_arch.policy_utils import require_policy_output, summarize_raw_obs
from Training.zxenv.mask_utils import pad_action_masks
from Training.zxenv.own_constants import (
    N_EDGE_ACTIONS,
    N_EDGE_ATTR,
    N_NODE_ACTIONS,
    NODE_FEATURE_DIM,
)


class TrajectoryDataset(Dataset):
    def __init__(self, trajectories: list[list[dict]]):
        self.trajectories = trajectories

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> list[dict]:
        return self.trajectories[idx]


def collate_trajectories(batch: list[list[dict]]) -> list[list[dict]]:
    return batch

@dataclass
class StepMetrics:
    loss: torch.Tensor
    correct: int
    count: int


def masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    mask = mask.to(torch.bool)
    masked_logits = logits.masked_fill(~mask, float("-inf"))

    invalid_rows = ~mask.any(dim=-1)
    if invalid_rows.any():
        masked_logits = masked_logits.clone()
        masked_logits[invalid_rows, 0] = 0.0

    return Categorical(logits=masked_logits)


def compute_policy_supervision(
    pad,
    actions: torch.Tensor,
    mode_logits: torch.Tensor,
    node_logits: torch.Tensor,
    node_action_logits: torch.Tensor,
    edge_logits: torch.Tensor,
    edge_action_logits: torch.Tensor,
    node_exists: torch.Tensor,
    edge_exists: torch.Tensor,
) -> StepMetrics:
    batch_size = actions.size(0)
    device = actions.device

    action_mode, select_idx, action_param_idx = split_flat_actions(actions, pad)

    node_mask = existed_node_mask(node_exists, pad.node_mask)
    edge_mask = existed_edge_mask(edge_exists, pad.edge_mask)
    mode_mask = existed_mode_mask(node_mask, edge_mask, pad.global_mask)

    mode_dist = masked_categorical(mode_logits, mode_mask)
    mode_loss = -mode_dist.log_prob(action_mode)

    branch_log_prob = torch.zeros(batch_size, device=device, dtype=mode_logits.dtype)

    use_node_branch = action_mode == 0
    if use_node_branch.any():
        branch_indices = use_node_branch.nonzero(as_tuple=True)[0]
        selected_nodes = select_idx[branch_indices]

        node_select_dist = masked_categorical(node_logits[branch_indices], node_mask[branch_indices])
        node_action_dist = masked_categorical(
            node_action_logits[branch_indices, selected_nodes],
            pad.node_mask[branch_indices, selected_nodes],
        )
        branch_log_prob[branch_indices] = (
            node_select_dist.log_prob(selected_nodes)
            + node_action_dist.log_prob(action_param_idx[branch_indices])
        )

    use_edge_branch = action_mode == 1
    if use_edge_branch.any() and edge_logits.size(1) > 0:
        branch_indices = use_edge_branch.nonzero(as_tuple=True)[0]
        selected_edges = select_idx[branch_indices]

        edge_select_dist = masked_categorical(edge_logits[branch_indices], edge_mask[branch_indices])
        edge_action_dist = masked_categorical(
            edge_action_logits[branch_indices, selected_edges],
            pad.edge_mask[branch_indices, selected_edges],
        )
        branch_log_prob[branch_indices] = (
            edge_select_dist.log_prob(selected_edges)
            + edge_action_dist.log_prob(action_param_idx[branch_indices])
        )

    loss = (mode_loss - branch_log_prob).mean()
    correct = count_greedy_matches(
        pad=pad,
        actions=actions,
        mode_dist=mode_dist,
        node_logits=node_logits,
        node_action_logits=node_action_logits,
        edge_logits=edge_logits,
        edge_action_logits=edge_action_logits,
        node_mask=node_mask,
        edge_mask=edge_mask,
    )
    return StepMetrics(loss=loss, correct=correct, count=batch_size)


def count_greedy_matches(
    *,
    pad,
    actions: torch.Tensor,
    mode_dist: Categorical,
    node_logits: torch.Tensor,
    node_action_logits: torch.Tensor,
    edge_logits: torch.Tensor,
    edge_action_logits: torch.Tensor,
    node_mask: torch.Tensor,
    edge_mask: torch.Tensor,
) -> int:
    predicted_mode = mode_dist.logits.argmax(dim=-1)
    predicted_action = pad.node_slot_action_number + pad.edge_action_number

    node_batch = (predicted_mode == 0).nonzero(as_tuple=True)[0]
    if node_batch.numel() > 0:
        selected_nodes = (
            node_logits[node_batch]
            .masked_fill(~node_mask[node_batch], float("-inf"))
            .argmax(dim=-1)
        )
        selected_node_actions = (
            node_action_logits[node_batch, selected_nodes]
            .masked_fill(~pad.node_mask[node_batch, selected_nodes], float("-inf"))
            .argmax(dim=-1)
        )
        predicted_action[node_batch] = selected_nodes * N_NODE_ACTIONS + selected_node_actions

    edge_batch = (predicted_mode == 1).nonzero(as_tuple=True)[0]
    if edge_batch.numel() > 0 and edge_logits.size(1) > 0:
        selected_edges = (
            edge_logits[edge_batch]
            .masked_fill(~edge_mask[edge_batch], float("-inf"))
            .argmax(dim=-1)
        )
        selected_edge_actions = (
            edge_action_logits[edge_batch, selected_edges]
            .masked_fill(~pad.edge_mask[edge_batch, selected_edges], float("-inf"))
            .argmax(dim=-1)
        )
        predicted_action[edge_batch] = (
            pad.node_slot_action_number[edge_batch]
            + selected_edges * N_EDGE_ACTIONS
            + selected_edge_actions
        )

    return int((predicted_action == actions).sum().item())


def prepare_step_batch(
    trajectories: list[list[dict]],
    step_indices: list[int],
    prev_action,
    prev_obs,
    device,
):
    """Prepare a batch from a single step of each active trajectory.

    Args:
        trajectories: list of active trajectories
        step_indices: current step index for each trajectory
        prev_action: previous action value for each trajectory
        device: target device
    """
    datas = [traj[idx]["data"] for traj, idx in zip(trajectories, step_indices)]
    masks = [torch.as_tensor(traj[idx]["mask"]).to(torch.bool) for traj, idx in zip(trajectories, step_indices)]
    actions = [int(traj[idx]["action"]) for traj, idx in zip(trajectories, step_indices)]

    graph_batch = Batch.from_data_list(datas).to(device, non_blocking=True)
    node_slots = [int(data.num_nodes) for data in datas]
    global_counts = [int(getattr(data, "global_node_count", 0)) for data in datas]
    pad = pad_action_masks(masks, node_slots, global_node_counts=global_counts, device=device, dtype=torch.bool)

    return {
        "graph_batch": graph_batch,
        "pad": pad,
        "actions": torch.tensor(actions, device=device, dtype=torch.long),
        "prev_obs": prev_obs.to(device=device, dtype=torch.float32),
        "prev_action": torch.tensor(prev_action, device=device, dtype=torch.float32),
        "actions_list": actions,
        "datas": datas,
    }


def run_trajectory_batch(
    net,
    trajectories: list[list[dict]],
    device: torch.device,
    train: bool,
) -> StepMetrics:
    batch_size = len(trajectories)
    hidden = net.init_history_state(batch_size, device, dtype=torch.float32)
    prev_action_state = [0.0] * batch_size
    abstract_obs_steps = max(0, int(getattr(net, "abstract_obs_stack_len", 1)) - 1)
    prev_obs_state = torch.zeros(batch_size, abstract_obs_steps, 2 * net.gnn_in_dim, device=device, dtype=torch.float32)
    step_indices = [0] * batch_size

    loss_sum = torch.zeros((), device=device)
    total_correct = 0
    total_steps = 0

    while True:
        active_indices = [idx for idx in range(batch_size) if step_indices[idx] < len(trajectories[idx])]
        if not active_indices:
            break

        active_trajs = [trajectories[idx] for idx in active_indices]
        prev_action = [prev_action_state[batch_idx] for batch_idx in active_indices]
        prev_obs = prev_obs_state[active_indices].clone()
        for idx in active_indices:
            step_indices[idx] += 1

        step_idx = [step_indices[idx] - 1 for idx in active_indices]
        step_batch = prepare_step_batch(
            trajectories=active_trajs,
            step_indices=step_idx,
            prev_action=prev_action,
            prev_obs=prev_obs,
            device=device,
        )
        hidden_in = hidden[:, active_indices, :].contiguous()

        out = require_policy_output(net(
            step_batch["graph_batch"],
            h_in=hidden_in,
            prev_obs=step_batch["prev_obs"],
            prev_action=step_batch["prev_action"],
            B=len(active_indices),
            T=1,
        ))
        mode_logits = out.mode_logits
        node_logits = out.node_logits
        node_action_logits = out.node_action_logits
        edge_logits = out.edge_logits
        edge_action_logits = out.edge_action_logits
        node_exists = out.node_exists
        edge_exists = out.edge_exists
        hidden_out = out.h_out

        metrics = compute_policy_supervision(
            pad=step_batch["pad"],
            actions=step_batch["actions"],
            mode_logits=mode_logits,
            node_logits=node_logits,
            node_action_logits=node_action_logits,
            edge_logits=edge_logits,
            edge_action_logits=edge_action_logits,
            node_exists=node_exists,
            edge_exists=edge_exists,
        )

        step_loss = metrics.loss if train else metrics.loss.detach()
        loss_sum = loss_sum + step_loss * metrics.count
        total_correct += metrics.correct
        total_steps += metrics.count

        hidden[:, active_indices, :] = hidden_out.detach().to(hidden.dtype)
        for offset, batch_idx in enumerate(active_indices):
            prev_action_state[batch_idx] = float(step_batch["actions_list"][offset])
            if abstract_obs_steps > 0:
                prev_obs_state[batch_idx] = torch.roll(prev_obs_state[batch_idx], shifts=1, dims=0)
                prev_obs_state[batch_idx, 0, :] = summarize_raw_obs(step_batch["datas"][offset]).to(device=device, dtype=torch.float32)

    mean_loss = loss_sum / max(1, total_steps)
    return StepMetrics(loss=mean_loss, correct=total_correct, count=total_steps)


def evaluate(net, loader: DataLoader, device: torch.device) -> tuple[float, float, int]:
    net.eval()
    total_loss = 0.0
    total_correct = 0
    total_steps = 0

    with torch.no_grad():
        for trajectories in loader:
            metrics = run_trajectory_batch(net, trajectories, device, train=False)
            total_loss += float(metrics.loss) * metrics.count
            total_correct += metrics.correct
            total_steps += metrics.count

    net.train()
    denom = max(1, total_steps)
    return total_loss / denom, total_correct / denom, total_steps


def load_trajectories(expert_path: str, shuffle_seed: int) -> tuple[list[list[dict]], list[list[dict]]]:
    with open(expert_path, "rb") as file:
        trajectories = pickle.load(file)

    if len(trajectories) < 2:
        raise ValueError("Need at least two trajectories for train/val split.")

    if shuffle_seed >= 0:
        rng = random.Random(shuffle_seed)
        rng.shuffle(trajectories)

    split_index = max(1, min(int(0.9 * len(trajectories)), len(trajectories) - 1))
    return trajectories[:split_index], trajectories[split_index:]


def build_loader(trajectories: list[list[dict]], batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        TrajectoryDataset(trajectories),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_trajectories,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch(net, loader: DataLoader, optimizer, scaler, device: torch.device) -> tuple[float, float, int]:
    train_loss_sum = 0.0
    train_correct = 0
    train_steps = 0

    for trajectories_batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            metrics = run_trajectory_batch(net, trajectories_batch, device, train=True)

        scaler.scale(metrics.loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        train_loss_sum += float(metrics.loss.detach()) * metrics.count
        train_correct += metrics.correct
        train_steps += metrics.count

    denom = max(1, train_steps)
    return train_loss_sum / denom, train_correct / denom, train_steps
def main(args) -> None:
    train_trajectories, val_trajectories = load_trajectories(args.expert_path, int(args.shuffle_seed))

    train_loader = build_loader(
        trajectories=train_trajectories,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = build_loader(
        trajectories=val_trajectories,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = get_device()
    log_device_info(device, prefix="[PRETRAIN-OPT]")
    resume_path, pretrained_path = resolve_init_paths(args, prefix="[PRETRAIN-OPT]")

    # This script only supervises the policy head. The value head is forwarded
    # because it is part of the network output, but it does not contribute to loss.
    net = build_network(gnn_in_dim=NODE_FEATURE_DIM, 
                edge_in_dim=N_EDGE_ATTR,
                emb=args.emb_dim,
                hid=args.hid_dim,
                layers=args.layers,
                rec_dim=args.rec_dim,
                dropout=args.dropout,
                use_transformer=args.use_transformer,
                use_prev_signals=args.use_prev_signals,
                abstract_obs_stack_len=args.abstract_obs_stack_len,
                transformer_layers=args.transformer_layers,
                temporal_model = args.temporal_model,
                seq_context_len=args.seq_context_len,
                seq_transformer_layers=args.seq_transformer_layers,
                seq_nhead=args.seq_nhead,
                seq_ff_mult=args.seq_ff_mult,
                nhead=args.nhead,
                ff_mult=args.ff_mult,
                device=device,
                pretrained_path = pretrained_path,
                )
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and bool(args.amp)))

    checkpoint_path, summary_path = build_save_paths(
        args.save_dir,
        args.model_tag,
        filename_prefix="pretrained_policy_opt",
    )
    start_epoch = 0
    best_val_loss = float("inf")
    history = []

    if resume_path:
        start_epoch, best_val_loss, history = load_resume_checkpoint(
            resume_path=resume_path,
            net=net,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            prefix="[PRETRAIN-OPT]",
        )

    for epoch in range(start_epoch, args.epochs):
        net.train()
        train_loss, train_acc, train_steps = train_one_epoch(net, train_loader, optimizer, scaler, device)
        val_loss, val_acc, _val_steps = evaluate(net, val_loader, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        print(
            f"[PRETRAIN-OPT] epoch={epoch} train_loss={train_loss:.6f} "
            f"train_acc={train_acc:.4f} val_loss={val_loss:.6f} val_acc={val_acc:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "net_state_dict": net.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "history": history,
                    "config": vars(args),
                },
                checkpoint_path,
            )
            # print(f"[SAVE] {checkpoint_path}", flush=True)

    best_epoch = None
    if history:
        best_epoch = min(history, key=lambda item: item["val_loss"])["epoch"]
    summary = {
        "expert_path": args.expert_path,
        "save_path": checkpoint_path,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "final_epoch": (history[-1]["epoch"] if history else None),
        "final_train_loss": (history[-1]["train_loss"] if history else None),
        "final_train_acc": (history[-1]["train_acc"] if history else None),
        "final_val_loss": (history[-1]["val_loss"] if history else None),
        "final_val_acc": (history[-1]["val_acc"] if history else None),
        "train_trajectories": len(train_trajectories),
        "val_trajectories": len(val_trajectories),
        "model_tag": args.model_tag,
        "temporal_model": args.temporal_model,
        "use_prev_signals": bool(args.use_prev_signals),
        "abstract_obs_stack_len": args.abstract_obs_stack_len,
        "epochs": args.epochs,
        "lr": args.lr,
    }
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    write_latest_links(
        args.save_dir,
        checkpoint_path,
        summary_path,
        latest_checkpoint_name="latest_pretrained_policy.pt",
        latest_summary_name="latest_pretrained_policy.summary.json",
    )
    print(f"[DONE] best_val_loss={best_val_loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supervised pretraining for the end-to-end optimizer policy.")
    parser.add_argument("--expert_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./checkpoints/pretrain")
    parser.add_argument("--model_tag", type=str, default="default")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--val_batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--emb_dim", type=int, default=512)
    parser.add_argument("--hid_dim", type=int, default=512)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--rec_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use_transformer", type=int, default=1)
    parser.add_argument("--temporal_model", type=str, default="tx", choices=["gru", "tx"])
    parser.add_argument("--seq_context_len", type=int, default=8)
    parser.add_argument("--seq_transformer_layers", type=int, default=2)
    parser.add_argument("--seq_nhead", type=int, default=8)
    parser.add_argument("--seq_ff_mult", type=int, default=4)
    parser.add_argument("--use_prev_signals", type=int, default=1)
    parser.add_argument("--abstract_obs_stack_len", type=int, default=8)
    parser.add_argument("--transformer_layers", type=int, default=2)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--ff_mult", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--amp", type=int, default=1)
    parser.add_argument("--resume_from", type=str, default="", help="Path to a supervised checkpoint to resume from.")
    parser.add_argument(
        "--pretrained_from",
        type=str,
        default="",
        help="Path to pretrained policy weights/checkpoint used only for initialization.",
    )
    parser.add_argument("--shuffle_seed", type=int, default=42)
    main(parser.parse_args())
