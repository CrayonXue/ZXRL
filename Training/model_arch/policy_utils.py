import numpy as np
import torch
from torch.distributions import Categorical
from types import SimpleNamespace
from Training.zxenv.action_hierarchy import existed_edge_mask, existed_mode_mask, existed_node_mask
from Training.zxenv.mask_utils import pad_action_masks, PaddedActionMasks
from Training.zxenv.own_constants import N_EDGE_ACTIONS, N_NODE_ACTIONS
from Training.zxenv.action_hierarchy import split_flat_actions
from Training.zxenv.own_constants import (
    ADD_NODE_START,
    ADD_NODE_SPACE,
    BIALGEBRA_START,
    BIALGEBRA_SPACE,
    CHANGE_S_COLOR_START,
    CHANGE_S_COLOR_SPACE,
    COLOR_CHANGE_START,
    COLOR_CHANGE_SPACE,
    CONVERT_H2SIMP_START,
    CONVERT_H2SIMP_SPACE,
    CONVERT_SIMP2H_START,
    CONVERT_SIMP2H_SPACE,
    COPY_START,
    COPY_SPACE,
    FUSE_2_H_START,
    FUSE_2_H_SPACE,
    FUSE_START,
    FUSE_SPACE,
    LCOMP_START,
    LCOMP_SPACE,
    PI_COMMUTE_START,
    PI_COMMUTE_SPACE,
    REMOVE_HADAMARD_START,
    REMOVE_HADAMARD_SPACE,
    REMOVE_NODE_START,
    REMOVE_NODE_SPACE,
    SELECT_NODE_START,
    SELECT_NODE_SPACE,
    SPLIT_H_START,
    SPLIT_H_SPACE,
    UNFUSE_START,
    UNFUSE_SPACE,
)
NODE_ACTION_NAME_TO_SLICE = {
    "select_node": slice(SELECT_NODE_START, SELECT_NODE_START + SELECT_NODE_SPACE),
    "remove_node": slice(REMOVE_NODE_START, REMOVE_NODE_START + REMOVE_NODE_SPACE),
    "remove_hadamard": slice(REMOVE_HADAMARD_START, REMOVE_HADAMARD_START + REMOVE_HADAMARD_SPACE),
    "color_change": slice(COLOR_CHANGE_START, COLOR_CHANGE_START + COLOR_CHANGE_SPACE),
    "pi_commute": slice(PI_COMMUTE_START, PI_COMMUTE_START + PI_COMMUTE_SPACE),
    "copy": slice(COPY_START, COPY_START + COPY_SPACE),
    "split_hadamard": slice(SPLIT_H_START, SPLIT_H_START + SPLIT_H_SPACE),
    "unfuse": slice(UNFUSE_START, UNFUSE_START + UNFUSE_SPACE),
    "fuse_2_h": slice(FUSE_2_H_START, FUSE_2_H_START + FUSE_2_H_SPACE),
    "change_s_color": slice(CHANGE_S_COLOR_START, CHANGE_S_COLOR_START + CHANGE_S_COLOR_SPACE),
}

EDGE_ACTION_NAME_TO_SLICE = {
    "fuse": slice(FUSE_START, FUSE_START + FUSE_SPACE),
    "convert_H2simp": slice(CONVERT_H2SIMP_START, CONVERT_H2SIMP_START + CONVERT_H2SIMP_SPACE),
    "convert_simp2H": slice(CONVERT_SIMP2H_START, CONVERT_SIMP2H_START + CONVERT_SIMP2H_SPACE),
    "add_node": slice(ADD_NODE_START, ADD_NODE_START + ADD_NODE_SPACE),
    "bialgebra_rule": slice(BIALGEBRA_START, BIALGEBRA_START + BIALGEBRA_SPACE),
    "lcomp": slice(LCOMP_START, LCOMP_START + LCOMP_SPACE),
}


def parse_action_name_bias(spec: str | None) -> dict[str, float]:
    if not spec:
        return {}
    out = {}
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid action bias entry {item!r}; expected action_name=bias.")
        name, value = item.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid action bias entry {item!r}; action_name is empty.")
        out[name] = float(value.strip())
    return out


def apply_action_name_bias(policy_output, action_name_bias: dict[str, float] | None, scale: float = 1.0):
    if not action_name_bias or abs(float(scale)) <= 1e-12:
        return policy_output

    mode_logits = policy_output.mode_logits
    node_action_logits = policy_output.node_action_logits
    edge_action_logits = policy_output.edge_action_logits
    scale = float(scale)

    mode_logits_biased = None
    node_action_logits_biased = None
    edge_action_logits_biased = None
    for name, bias in action_name_bias.items():
        delta = float(bias) * scale
        if name in NODE_ACTION_NAME_TO_SLICE:
            if node_action_logits_biased is None:
                node_action_logits_biased = node_action_logits.clone()
            node_action_logits_biased[:, :, NODE_ACTION_NAME_TO_SLICE[name]] += delta
        elif name in EDGE_ACTION_NAME_TO_SLICE:
            if edge_action_logits_biased is None:
                edge_action_logits_biased = edge_action_logits.clone()
            edge_action_logits_biased[:, :, EDGE_ACTION_NAME_TO_SLICE[name]] += delta
        elif name == "stop_action":
            if mode_logits_biased is None:
                mode_logits_biased = mode_logits.clone()
            mode_logits_biased[:, 2] += delta
        else:
            raise ValueError(f"Unknown action_name in action_name_bias: {name!r}")

    return SimpleNamespace(
        mode_logits=mode_logits if mode_logits_biased is None else mode_logits_biased,
        node_logits=policy_output.node_logits,
        node_action_logits=node_action_logits if node_action_logits_biased is None else node_action_logits_biased,
        edge_logits=policy_output.edge_logits,
        edge_action_logits=edge_action_logits if edge_action_logits_biased is None else edge_action_logits_biased,
        node_exists=policy_output.node_exists,
        edge_exists=policy_output.edge_exists,
        values=policy_output.values,
        h_out=policy_output.h_out,
    )

def masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    mask = mask.to(dtype=torch.bool)
    masked_logits = logits.masked_fill(~mask, float("-inf"))
    invalid = ~mask.any(dim=1)
    if invalid.any():
        masked_logits = masked_logits.clone()
        masked_logits[invalid, :] = float("-inf")
        masked_logits[invalid, 0] = 0.0
    return Categorical(logits=masked_logits)


def _select_indices(dist: Categorical, greedy: bool) -> torch.Tensor:
    if greedy:
        return dist.probs.argmax(dim=-1)
    return dist.sample()


@torch.no_grad()
def obs_to_batch(data_list, mask_list, device) -> tuple[object, PaddedActionMasks]:
    """Convert graph observations and flat action masks into policy network inputs."""
    from torch_geometric.data import Batch

    datas = [d for d in data_list]
    masks = []
    for mask in mask_list:
        if isinstance(mask, np.ndarray):
            masks.append(torch.from_numpy(mask))
        elif torch.is_tensor(mask):
            masks.append(mask.detach().cpu())
        else:
            raise TypeError(f"Unsupported mask type {type(mask)}; expected np.ndarray or torch.Tensor")

    node_slots = [int(data.num_nodes) for data in datas]
    global_counts = [int(getattr(data, "global_node_count", 0)) for data in datas]
    data_batch = Batch.from_data_list(datas)
    mask_padded = pad_action_masks(
        masks,
        node_slots,
        global_node_counts=global_counts,
        device=device,
        dtype=torch.bool,
    )
    return data_batch.to(device), mask_padded


def require_policy_output(outputs):
    if all(
        hasattr(outputs, attr)
        for attr in (
            "mode_logits",
            "node_logits",
            "node_action_logits",
            "edge_logits",
            "edge_action_logits",
            "node_exists",
            "edge_exists",
            "values",
            "h_out",
        )
    ):
        return outputs
    raise RuntimeError(f"Expected structured PolicyOutput, got {type(outputs)}")


def scale_policy_output_temperature(policy_output, temperature: float):
    tau = max(float(temperature), 1e-6)
    if abs(tau - 1.0) <= 1e-6:
        return policy_output
    return SimpleNamespace(
        mode_logits=policy_output.mode_logits / tau,
        node_logits=policy_output.node_logits / tau,
        node_action_logits=policy_output.node_action_logits / tau,
        edge_logits=policy_output.edge_logits / tau,
        edge_action_logits=policy_output.edge_action_logits / tau,
        node_exists=policy_output.node_exists,
        edge_exists=policy_output.edge_exists,
        values=policy_output.values,
        h_out=policy_output.h_out,
    )


def policy_logprob_and_entropy(
    *,
    policy_output,
    mask_padded,
    actions: torch.Tensor,
    normalize_entropy_by_choices_fn,
    normalize_branch_entropy: bool = True,
):
    n_edge_actions, n_node_actions = N_EDGE_ACTIONS, N_NODE_ACTIONS

    mode_logits = policy_output.mode_logits
    node_logits = policy_output.node_logits
    node_action_logits = policy_output.node_action_logits
    edge_logits = policy_output.edge_logits
    edge_action_logits = policy_output.edge_action_logits
    node_exists = policy_output.node_exists
    edge_exists = policy_output.edge_exists

    device = actions.device
    batch_size = actions.size(0)
    action_mode, select_idx, action_param_idx = split_flat_actions(actions, mask_padded)
    use_node = action_mode == 0
    use_edge = action_mode == 1

    global_mask = mask_padded.global_mask
    node_mask = existed_node_mask(node_exists, mask_padded.node_mask)
    edge_mask = existed_edge_mask(edge_exists, mask_padded.edge_mask)
    mode_mask = existed_mode_mask(node_mask, edge_mask, global_mask)

    mode_dist = masked_categorical(mode_logits, mode_mask)
    mode_logprob = mode_dist.log_prob(action_mode)

    node_dist = masked_categorical(node_logits, node_mask)
    edge_dist = masked_categorical(edge_logits, edge_mask) if edge_logits.size(1) > 0 else None

    node_logprob = torch.zeros(batch_size, dtype=mode_logits.dtype, device=device)
    if use_node.any():
        node_batch = use_node.nonzero(as_tuple=True)[0]
        node_select_idx = select_idx[node_batch]
        node_logits_sel = node_logits[node_batch]
        node_mask_sel = node_mask[node_batch]
        node_dist_sel = masked_categorical(node_logits_sel, node_mask_sel)
        node_select_logprob = node_dist_sel.log_prob(node_select_idx)
        node_action_idx = action_param_idx[node_batch]
        node_action_logits_sel = node_action_logits[node_batch, node_select_idx, :]
        node_action_mask_sel = mask_padded.node_mask[node_batch, node_select_idx, :]
        node_param_dist = masked_categorical(node_action_logits_sel, node_action_mask_sel)
        node_param_logprob = node_param_dist.log_prob(node_action_idx)
        node_logprob[node_batch] = node_select_logprob + node_param_logprob

    edge_logprob = torch.zeros(batch_size, dtype=mode_logits.dtype, device=device)
    if use_edge.any() and edge_logits.size(1) > 0:
        edge_batch = use_edge.nonzero(as_tuple=True)[0]
        edge_select_idx = select_idx[edge_batch]
        edge_logits_sel = edge_logits[edge_batch]
        edge_mask_sel = edge_mask[edge_batch]
        edge_dist_sel = masked_categorical(edge_logits_sel, edge_mask_sel)
        edge_select_logprob = edge_dist_sel.log_prob(edge_select_idx)
        edge_action_idx = action_param_idx[edge_batch]
        edge_action_logits_sel = edge_action_logits[edge_batch, edge_select_idx, :]
        edge_action_mask_sel = mask_padded.edge_mask[edge_batch, edge_select_idx, :]
        edge_param_dist = masked_categorical(edge_action_logits_sel, edge_action_mask_sel)
        edge_param_logprob = edge_param_dist.log_prob(edge_action_idx)
        edge_logprob[edge_batch] = edge_select_logprob + edge_param_logprob

    logp = mode_logprob + node_logprob + edge_logprob

    bsz, max_nodes, _ = node_action_logits.shape
    node_action_entropy = torch.zeros((bsz, max_nodes), dtype=node_action_logits.dtype, device=device)
    flat_node_logits = node_action_logits.view(bsz * max_nodes, n_node_actions)
    flat_node_masks = mask_padded.node_mask.view(bsz * max_nodes, n_node_actions)
    valid_node_rows = flat_node_masks.any(dim=-1)
    if valid_node_rows.any():
        nd = masked_categorical(flat_node_logits[valid_node_rows], flat_node_masks[valid_node_rows])
        node_action_entropy.view(-1)[valid_node_rows] = nd.entropy()
    node_action_entropy = node_action_entropy * node_mask.to(node_action_entropy.dtype)
    node_action_valid_choices = mask_padded.node_mask.sum(dim=-1)
    if normalize_branch_entropy:
        node_select_entropy = normalize_entropy_by_choices_fn(node_dist.entropy(), node_mask.sum(dim=-1))
        node_action_entropy = normalize_entropy_by_choices_fn(node_action_entropy, node_action_valid_choices)
        node_action_term = (node_dist.probs * node_action_entropy).sum(dim=-1)
        node_branch_entropy = 0.5 * (node_select_entropy + node_action_term)
    else:
        node_branch_entropy = node_dist.entropy() + (node_dist.probs * node_action_entropy).sum(dim=-1)

    if edge_logits.size(1) > 0 and edge_dist is not None:
        bsz, max_edges, _ = edge_action_logits.shape
        edge_action_entropy = torch.zeros((bsz, max_edges), dtype=edge_action_logits.dtype, device=device)
        flat_edge_logits = edge_action_logits.view(bsz * max_edges, n_edge_actions)
        flat_edge_masks = mask_padded.edge_mask.view(bsz * max_edges, n_edge_actions)
        valid_edge_rows = flat_edge_masks.any(dim=-1)
        if valid_edge_rows.any():
            ed = masked_categorical(flat_edge_logits[valid_edge_rows], flat_edge_masks[valid_edge_rows])
            edge_action_entropy.view(-1)[valid_edge_rows] = ed.entropy()
        edge_action_entropy = edge_action_entropy * edge_mask.to(edge_action_entropy.dtype)
        edge_action_valid_choices = mask_padded.edge_mask.sum(dim=-1)
        if normalize_branch_entropy:
            edge_select_entropy = normalize_entropy_by_choices_fn(edge_dist.entropy(), edge_mask.sum(dim=-1))
            edge_action_entropy = normalize_entropy_by_choices_fn(edge_action_entropy, edge_action_valid_choices)
            edge_action_term = (edge_dist.probs * edge_action_entropy).sum(dim=-1)
            edge_branch_entropy = 0.5 * (edge_select_entropy + edge_action_term)
        else:
            edge_branch_entropy = edge_dist.entropy() + (edge_dist.probs * edge_action_entropy).sum(dim=-1)
    else:
        edge_branch_entropy = torch.zeros_like(node_branch_entropy)

    mode_probs = mode_dist.probs
    mode_entropy = mode_dist.entropy()
    if normalize_branch_entropy:
        mode_entropy = normalize_entropy_by_choices_fn(mode_entropy, mode_mask.sum(dim=-1))
    return logp, mode_probs, mode_entropy, node_branch_entropy, edge_branch_entropy


def select_flat_action_from_policy_outputs(
    *,
    policy_output,
    mask_padded,
    greedy: bool = False,
):
    n_edge_actions, n_node_actions = N_EDGE_ACTIONS, N_NODE_ACTIONS
    mode_logits = policy_output.mode_logits
    node_logits = policy_output.node_logits
    node_action_logits = policy_output.node_action_logits
    edge_logits = policy_output.edge_logits
    edge_action_logits = policy_output.edge_action_logits
    node_exists = policy_output.node_exists
    edge_exists = policy_output.edge_exists
    values = policy_output.values
    device = node_logits.device
    batch_size = node_logits.size(0)
    batch_idx = torch.arange(batch_size, device=device)

    global_mask = mask_padded.global_mask
    node_mask = existed_node_mask(node_exists, mask_padded.node_mask)
    edge_mask = existed_edge_mask(edge_exists, mask_padded.edge_mask)
    mode_mask = existed_mode_mask(node_mask, edge_mask, global_mask)

    mode_dist = masked_categorical(mode_logits, mode_mask)
    mode = _select_indices(mode_dist, greedy=greedy)
    use_node = mode == 0
    use_edge = mode == 1
    use_global = mode == 2
    mode_logprob = mode_dist.log_prob(mode)
    edge_valid = edge_mask.any(dim=-1)

    node_dist = masked_categorical(node_logits, node_mask)
    node_idx = _select_indices(node_dist, greedy=greedy)
    node_action_logits_sel = node_action_logits[batch_idx, node_idx, :]
    node_action_mask_sel = mask_padded.node_mask[batch_idx, node_idx, :]
    node_action_dist = masked_categorical(node_action_logits_sel, node_action_mask_sel)
    node_action_idx = _select_indices(node_action_dist, greedy=greedy)
    node_branch_logprob = node_dist.log_prob(node_idx) + node_action_dist.log_prob(node_action_idx)

    edge_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
    edge_action_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
    edge_branch_logprob = torch.zeros(batch_size, dtype=mode_logits.dtype, device=device)
    if edge_logits.size(1) > 0:
        edge_dist = masked_categorical(edge_logits, edge_mask)
        edge_idx = _select_indices(edge_dist, greedy=greedy)
        edge_action_logits_sel = edge_action_logits[batch_idx, edge_idx, :]
        edge_action_mask_sel = mask_padded.edge_mask[batch_idx, edge_idx, :]
        edge_action_dist = masked_categorical(edge_action_logits_sel, edge_action_mask_sel)
        edge_action_idx = _select_indices(edge_action_dist, greedy=greedy)
        edge_branch_logprob = edge_dist.log_prob(edge_idx) + edge_action_dist.log_prob(edge_action_idx)

    zero_branch = torch.zeros(batch_size, dtype=mode_logits.dtype, device=device)
    logprob = (
        mode_logprob
        + torch.where(use_node, node_branch_logprob, zero_branch)
        + torch.where(use_edge, edge_branch_logprob, zero_branch)
        + torch.where(use_global, zero_branch, zero_branch)
    )

    node_slot_action_number = mask_padded.node_slot_action_number.to(device)
    edge_action_number = mask_padded.edge_action_number.to(device)
    node_flat = node_idx * n_node_actions + node_action_idx
    edge_flat = node_slot_action_number + edge_idx * n_edge_actions + edge_action_idx
    global_flat = node_slot_action_number + edge_action_number
    zero_flat = torch.zeros_like(node_flat)
    flat_action = (
        torch.where(use_node, node_flat, zero_flat)
        + torch.where(use_edge, edge_flat, zero_flat)
        + torch.where(use_global, global_flat, zero_flat)
    )

    info = {
            "mode": mode.detach(),
            "edge_valid": edge_valid.detach(),
        }
    return flat_action, logprob, values, info



@torch.no_grad()
def select_action(
    net,
    data,
    mask,
    device,
    *,
    greedy: bool = False,
    temperature: float = 1.0,
    h_in: torch.Tensor | None = None,
    prev_obs: torch.Tensor | None = None,
    prev_action: torch.Tensor | None = None,
    prev_reward: torch.Tensor | None = None,
    prev_done: torch.Tensor | None = None,
):
    '''
    select action for just one observation, return action and h_out, batch size is 1
    '''
    data_batch, mask_padded = obs_to_batch([data], [mask], device)

    outputs = net(
        data_batch,
        h_in=h_in,
        prev_obs=prev_obs,
        prev_action=prev_action,
        prev_reward=prev_reward,
        prev_done=prev_done,
        B=1,
        T=1,
    )

    out = require_policy_output(outputs)
    h_out = out.h_out

    out = scale_policy_output_temperature(out, temperature=temperature)

    flat_action, logprob, values, info = select_flat_action_from_policy_outputs(
        policy_output=out,
        mask_padded=mask_padded,
        greedy=greedy,
    )

    return int(flat_action[0].item()), logprob, values, h_out, info

@torch.no_grad()
def select_action_batch(
    net,
    data_list,
    mask_list,
    device,
    action_temperature=1.0,
    action_name_bias: dict[str, float] | None = None,
    action_name_bias_scale: float = 1.0,
    *,
    h_in: torch.Tensor,
    prev_obs: torch.Tensor | None = None,
    prev_action: torch.Tensor | None = None,
    prev_reward: torch.Tensor | None = None,
    prev_done: torch.Tensor | None = None,
):
    '''
    select action for a batch of observations, return action and h_out, batch size is B'''
    data_batch, mask_padded = obs_to_batch(data_list, mask_list, device)
    out = require_policy_output(net(
        data_batch,
        h_in,
        prev_obs=prev_obs,
        prev_action=prev_action,
        prev_reward=prev_reward,
        prev_done=prev_done,
    ))

    out = scale_policy_output_temperature(out, temperature=action_temperature)
    out = apply_action_name_bias(
            out,
            action_name_bias,
            scale=action_name_bias_scale,
        )
    values = out.values
    h_out = out.h_out  

    flat_action, logprob, values, info = select_flat_action_from_policy_outputs(
        policy_output=out,
        mask_padded=mask_padded,
        greedy=False
        )
    return flat_action, logprob, values, h_out, info

def summarize_raw_obs(data, feat_dim: int | None = None) -> torch.Tensor:
    cached_summary = getattr(data, "raw_obs_summary", None)
    if cached_summary is not None:
        return cached_summary.detach().to(dtype=torch.float32)
    x = data.x
    if feat_dim is None:
        feat_dim = int(x.size(-1))
    if x.numel() == 0:
        return torch.zeros(2 * int(feat_dim), dtype=torch.float32)
    x = x.to(dtype=torch.float32)
    return torch.cat([x.mean(dim=0), x.max(dim=0).values], dim=0)

@torch.no_grad()
def summarize_raw_obs_batch(data_list, feat_dim: int | None = None) -> torch.Tensor:
    return torch.stack([summarize_raw_obs(data, feat_dim=feat_dim) for data in data_list], dim=0)
