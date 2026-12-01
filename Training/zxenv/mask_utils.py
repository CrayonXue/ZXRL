import numpy as np
import torch
from dataclasses import dataclass
from typing import Iterable

from Training.zxenv.own_constants import N_NODE_ACTIONS, N_EDGE_ACTIONS, N_GLOBAL_ACTIONS


@dataclass
class PaddedActionMasks:
    node_mask: torch.Tensor
    edge_mask: torch.Tensor
    global_mask: torch.Tensor
    node_counts: torch.Tensor  # actionable graph nodes (excludes optional global nodes)
    edge_counts: torch.Tensor
    node_slots: torch.Tensor   # total node slots present in the mask (includes padding/global nodes)

    def to(self, device=None, dtype=None, non_blocking: bool = False) -> "PaddedActionMasks":
        if (device is None or device == self.node_mask.device) and dtype is None:
            return self
        node_mask = self.node_mask.to(device=device, dtype=dtype, non_blocking=non_blocking)
        edge_mask = self.edge_mask.to(device=device, dtype=dtype, non_blocking=non_blocking)
        global_mask = self.global_mask.to(device=device, dtype=dtype, non_blocking=non_blocking)
        node_counts = self.node_counts.to(device=device, non_blocking=non_blocking)
        edge_counts = self.edge_counts.to(device=device, non_blocking=non_blocking)
        node_slots = self.node_slots.to(device=device, non_blocking=non_blocking)
        return PaddedActionMasks(node_mask, edge_mask, global_mask, node_counts, edge_counts, node_slots)
    
    @property
    def node_number(self) -> torch.Tensor:
        return self.node_counts
    @property
    def node_slot_number(self) -> torch.Tensor:
        return self.node_slots
    @property
    def edge_number(self) -> torch.Tensor:
        return self.edge_counts
    
    @property
    def node_action_number(self) -> torch.Tensor:
        return self.node_number * N_NODE_ACTIONS
    @property
    def node_slot_action_number(self) -> torch.Tensor:
        return self.node_slot_number * N_NODE_ACTIONS
    @property
    def edge_action_number(self) -> torch.Tensor:
        return self.edge_number * N_EDGE_ACTIONS
    @property
    def global_action_index(self) -> int:
        return self.node_slot_action_number + self.edge_action_number


def pad_action_masks(
    masks: Iterable[torch.Tensor | np.ndarray],
    node_slots: Iterable[int],
    global_node_counts: Iterable[int] | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> PaddedActionMasks:
    """Pad flattened node+edge bitmasks into dense tensors for batching.
    Returns:
        PaddedActionMasks: node_mask (batch,max_slots,N_NODE_ACTIONS), edge_mask (batch,max_edges,N_EDGE_ACTIONS),
        global_mask (batch,N_GLOBAL_ACTIONS), node_counts (batch,), edge_counts (batch,), node_slots (batch,).
    """
    masks = list(masks)
    slots = [int(n) for n in node_slots]
    if global_node_counts is None:
        globals_list = [0] * len(slots)
    else:
        globals_list = [int(g) for g in global_node_counts]
    real_counts = [max(0, s - g) for s, g in zip(slots, globals_list)]
    if len(masks) == 0:
        out_dtype = dtype or torch.bool
        node_zeros = torch.zeros((0, 0, N_NODE_ACTIONS), dtype=out_dtype, device=device)
        edge_zeros = torch.zeros((0, 0, N_EDGE_ACTIONS), dtype=out_dtype, device=device)
        global_zeros = torch.zeros((0,0,N_GLOBAL_ACTIONS), dtype=torch.long, device=device)
        empty_counts = torch.zeros((0,), dtype=torch.long, device=device)
        return PaddedActionMasks(node_zeros, edge_zeros, global_zeros, empty_counts, empty_counts.clone(), empty_counts.clone())

    max_slots = max(1, max(slots))
    out_dtype = dtype or torch.bool
    node_padded = torch.zeros((len(masks), max_slots, N_NODE_ACTIONS), dtype=out_dtype, device=device)
    global_part = torch.zeros((len(masks), N_GLOBAL_ACTIONS), dtype=out_dtype, device=device)
    edge_counts: list[int] = []
    max_edges = 0

    # First pass to validate lengths and track edge counts
    mask_tensors = []
    for mask, slot_count in zip(masks, slots):
        tensor = torch.as_tensor(mask, dtype=torch.bool, device=device)
        total = tensor.numel()
        node_part = slot_count * N_NODE_ACTIONS
        if total < node_part:
            raise ValueError(
                f"Mask length {total} shorter than node slice {node_part} for {slot_count} node slots."
            )
        edge_part = total - node_part - N_GLOBAL_ACTIONS
        if edge_part % N_EDGE_ACTIONS != 0:
            raise ValueError(
                f"Edge mask length {edge_part} not divisible by N_EDGE_ACTIONS={N_EDGE_ACTIONS}."
            )
        e_cnt = edge_part // N_EDGE_ACTIONS
        edge_counts.append(e_cnt)
        max_edges = max(max_edges, e_cnt)
        mask_tensors.append(tensor)

    if max_edges == 0:
        edge_padded = torch.zeros((len(masks), 0, N_EDGE_ACTIONS), dtype=out_dtype, device=device)
    else:
        edge_padded = torch.zeros((len(masks), max_edges, N_EDGE_ACTIONS), dtype=out_dtype, device=device)

    for i, (tensor, slot_count, e_cnt) in enumerate(zip(mask_tensors, slots, edge_counts)):
        node_part = slot_count * N_NODE_ACTIONS
        node_slice = tensor[:node_part].view(slot_count, N_NODE_ACTIONS) # shape (slot_count, N_NODE_ACTIONS)
        node_padded[i, :slot_count, :] = node_slice.to(out_dtype) # shape (# of envs, max_slots, N_NODE_ACTIONS)
        edge_slice = tensor[node_part : node_part + e_cnt * N_EDGE_ACTIONS].view(e_cnt, N_EDGE_ACTIONS)
        edge_padded[i, :e_cnt, :] = edge_slice.to(out_dtype)
        global_part[i, :] = tensor[node_part + e_cnt * N_EDGE_ACTIONS : node_part + e_cnt * N_EDGE_ACTIONS + N_GLOBAL_ACTIONS].to(out_dtype)

    node_counts_tensor = torch.tensor(real_counts, dtype=torch.long, device=device)
    edge_counts_tensor = torch.tensor(edge_counts, dtype=torch.long, device=device)
    node_slots_tensor = torch.tensor(slots, dtype=torch.long, device=device)
    return PaddedActionMasks(node_padded, edge_padded, global_part, node_counts_tensor, edge_counts_tensor, node_slots_tensor)
