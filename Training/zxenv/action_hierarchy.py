"""
Defines hierarchical specifications for node and edge actions, providing type metadata,
lookup tables, and utility functions to transform fine-grained action masks into
type-level masks for use in ZX calculus reinforcement learning policies.
"""

import torch
from typing import NamedTuple, Tuple
from Training.zxenv.own_constants import N_NODE_ACTIONS, N_EDGE_ACTIONS
from Training.zxenv.mask_utils import PaddedActionMasks

def split_flat_actions(
    actions: torch.Tensor, mask_padded: PaddedActionMasks
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ''' Split the flat action indices into separate node/edge/global action components.
    Args:
        actions: A tensor of flat action indices.
        mask_padded: A PaddedActionMasks object containing the padded action information.
    Returns:
        A tuple of tensors representing the action mode, selected index, and action parameter index. For example, action_mode=0 for node actions, 1 for edge actions, 2 for global actions. The selected index is the index of the node/edge slot being acted on, and the action parameter index is the index of the specific action within that slot.
    '''
    node_action_number = mask_padded.node_action_number.to(actions.device)
    node_slot_action_number = mask_padded.node_slot_action_number.to(actions.device)
    edge_action_number = mask_padded.edge_action_number.to(actions.device)
    global_action_index = mask_padded.global_action_index.to(actions.device)

    node_mode = actions < node_action_number
    edge_mode = (actions >= node_slot_action_number) & (actions < global_action_index)
    global_mode = actions == global_action_index 

    action_mode = torch.where(node_mode, 0, torch.where(edge_mode, 1, 2))
    action_idx = torch.where(node_mode, actions, 
                                torch.where(edge_mode, actions - node_slot_action_number, 
                                            torch.zeros_like(actions)))
    action_type_length = torch.where(node_mode,N_NODE_ACTIONS,
                                        torch.where(edge_mode,N_EDGE_ACTIONS,
                                                    torch.tensor(1, device=actions.device)))
    select_idx = torch.div(action_idx, action_type_length,rounding_mode="floor")
    action_param_idx = action_idx % action_type_length
    
    return action_mode, select_idx, action_param_idx

def existed_node_mask(node_exists: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    return node_exists & node_mask.any(dim=-1)

def existed_edge_mask(edge_exists: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
    if edge_mask.size(1) == 0:
        return edge_exists
    return edge_exists & edge_mask.any(dim=-1)

def existed_mode_mask(node_mask: torch.Tensor, edge_mask: torch.Tensor, global_mask: torch.Tensor) -> torch.Tensor:
    node_valid = node_mask.any(dim=-1, keepdim=True)
    if edge_mask.size(1) == 0:
        edge_valid = torch.zeros_like(node_valid)
    else:
        edge_valid = edge_mask.any(dim=-1, keepdim=True)
    return torch.cat([node_valid, edge_valid, global_mask], dim=-1)

