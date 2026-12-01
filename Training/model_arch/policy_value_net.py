# gnn.py
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from Training.zxenv.own_constants import N_NODE_ACTIONS, NODE_FEATURE_DIM, N_EDGE_ATTR, N_EDGE_ACTIONS, N_ACTION_MODES


@dataclass
class PolicyOutput:
    mode_logits: torch.Tensor
    node_logits: torch.Tensor
    node_action_logits: torch.Tensor
    edge_logits: torch.Tensor
    edge_action_logits: torch.Tensor
    node_exists: torch.Tensor
    edge_exists: torch.Tensor
    values: torch.Tensor
    h_out: torch.Tensor | None

class GraphEncoder(nn.Module):
    def __init__(self, gnn_in_features: int = NODE_FEATURE_DIM, emb_size: int = 256, edge_in_dim: int = N_EDGE_ATTR, layers=3, dropout=0.1):
        super().__init__()
        self.edge_encoder = nn.Linear(edge_in_dim, emb_size)
        self.layers = layers
        self.dropout = nn.Dropout(dropout)
        self.norms = nn.ModuleList([nn.LayerNorm(emb_size) for _ in range(layers)])
        self.convs = nn.ModuleList()
        for l in range(layers):
            din = gnn_in_features if l == 0 else emb_size
            mlp = nn.Sequential(
                nn.Linear(din, emb_size), nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(emb_size, emb_size),
            )
            self.convs.append(GINEConv(mlp, train_eps=True, edge_dim=emb_size))

    def forward(self, x, edge_index, edge_attr=None):
        if edge_attr is None:
            E = edge_index.size(1)
            edge_attr = x.new_zeros((E, self.edge_encoder.out_features))
        else:
            edge_attr = self.edge_encoder(edge_attr)

        for l, conv in enumerate(self.convs):
            h = conv(x, edge_index, edge_attr)
            h = F.relu(h)
            if h.shape == x.shape:
                h = h + x
            x = self.norms[l](self.dropout(h))
        return x

class PerGraphTransformer(nn.Module):
    """
    Runs a standard TransformerEncoder independently on each graph:
      - Packs variable-size node sets to [B, N_max, d]
      - Applies Transformer with padding mask
      - Unpacks back to flat [sumN, d] in original order
    """
    def __init__(self,
                 d_model: int,
                 nhead: int = 8,
                 num_layers: int = 2,
                 dim_feedforward: int | None = None,
                 dropout: float = 0.1,
                 norm_first: bool = True):
        super().__init__()
        if dim_feedforward is None:
            dim_feedforward = 4 * d_model
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=norm_first
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, h: torch.Tensor, batch_vec: torch.Tensor) -> torch.Tensor:
        """
        h: [sumN, d], batch_vec: [sumN] with graph indices
        returns: [sumN, d] (same order as input)
        """
        dense, mask = to_dense_batch(h, batch_vec)           # dense: [B, N_max, d], mask: [B, N_max]
        key_padding = ~mask                                   # True where padded
        # TransformerEncoder ignores positions; it relies on content.
        # Graph locality already injected by GINE; this provides global mixing.
        dense_out = self.enc(dense, src_key_padding_mask=key_padding)  # [B, N_max, d]
        h_out = dense_out[mask]                               # back to [sumN, d] in original order
        return h_out


class PolicyValueNet(nn.Module):
    """
        GNN -> (optional) Transformer -> (optional) GRU(policy context) -> heads
      - Node encoder (GINE) + global token
      - Optional per-graph Transformer for long-range mixing
      - GRU over graph-level token -> context (can be bypassed)
      - Policy: per-node action logits with broadcasted context
      - Value: from GRU state
    """
    def __init__(self,
                 gnn_in_dim: int,
                 edge_in_dim: int,
                 emb: int = 256,
                 hid: int = 128,
                 dropout: float = 0.1,
                 layers: int = 3,
                 rec_dim: int = 256,
                 encoder: GraphEncoder | None = None,
                 use_transformer: bool = True,
                 temporal_model: str = "gru",
                 seq_context_len: int = 8,
                 seq_transformer_layers: int = 2,
                 seq_nhead: int = 8,
                 seq_ff_mult: int = 4,
                 use_prev_signals: bool = True,
                 abstract_obs_stack_len: int = 1,
                 transformer_layers: int = 2,
                 nhead: int = 8,
                 ff_mult: int = 4):
        super().__init__()
        self.gnn_in_dim = int(gnn_in_dim)
        if encoder is None:
            self.enc = GraphEncoder(gnn_in_dim, emb, edge_in_dim=edge_in_dim, dropout=dropout, layers=layers)
        else:
            self.enc = encoder

        # Optional per-graph Transformer
        self.use_transformer = use_transformer and (transformer_layers > 0)
        self.tx = None
        if self.use_transformer:
            self.tx = PerGraphTransformer(
                d_model=emb,
                nhead=nhead,
                num_layers=transformer_layers,
                dim_feedforward=ff_mult * emb,
                dropout=dropout,
                norm_first=True
            )
        # gate for mixing Transformer with GNN
        self.tx_alpha = nn.Parameter(torch.tensor(0.0))

        temporal_model = str(temporal_model).lower()
        if temporal_model not in {"gru", "tx", "transformer", "seq_transformer"}:
            raise ValueError(f"Unsupported temporal_model={temporal_model}. Expected one of: gru, tx")
        self.temporal_model = "tx" if temporal_model in {"tx", "transformer", "seq_transformer"} else "gru"
        self.use_gru = self.temporal_model == "gru"
        self.use_seq_transformer = self.temporal_model == "tx"
        self.use_prev_signals = bool(use_prev_signals)
        self.abstract_obs_stack_len = max(1, int(abstract_obs_stack_len))
        self.rec_dim = rec_dim

        # Observation context: current encoded graph token + optional stacked abstract observation summaries
        self.curr_obs_proj = nn.Sequential(
            nn.Linear(2 * emb, emb),
            nn.LayerNorm(emb),
            nn.GELU(),
        )
        self.abstract_obs_proj = nn.Sequential(
            nn.Linear(2 * self.gnn_in_dim, emb),
            nn.LayerNorm(emb),
            nn.GELU(),
        )
        self.abstract_obs_fuse = nn.Sequential(
            nn.Linear(self.abstract_obs_stack_len * emb, 2 * emb),
            nn.LayerNorm(2 * emb),
            nn.GELU(),
        )

        # Previous-step signal encoder: [a_{t-1}, r_{t-1}, done_{t-1}] -> context token
        # The flattened action id can grow with graph size, so encode it as continuous
        # magnitude features instead of truncating it into a fixed embedding table.
        self.prev_action_proj = nn.Sequential(
            nn.Linear(3, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.prev_signal_proj = nn.Sequential(
            nn.Linear(32 + 2, emb), # 32 for action emb, 1 for reward, 1 for done
            nn.LayerNorm(emb),
            nn.GELU(),
        )

        # Recurrent core (batch_first for 1-step batched inputs)
        self.rnn = nn.GRU(input_size=3 * emb, hidden_size=rec_dim, num_layers=1, batch_first=True)
        if self.use_seq_transformer:
            if rec_dim % seq_nhead != 0:
                raise ValueError(f"rec_dim ({rec_dim}) must be divisible by seq_nhead ({seq_nhead}).")
            self.seq_context_len = max(2, int(seq_context_len))
            self.seq_in_proj = nn.Sequential(
                nn.Linear(3 * emb, rec_dim),
                nn.LayerNorm(rec_dim),
                nn.GELU(),
            )
            # Relative window positional encoding
            self.window_pos_emb = nn.Parameter(torch.zeros(seq_context_len, rec_dim))
            nn.init.normal_(self.window_pos_emb, std=0.02)
            
            seq_layer = nn.TransformerEncoderLayer(
                d_model=rec_dim,
                nhead=seq_nhead,
                dim_feedforward=int(seq_ff_mult) * rec_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.seq_time_enc = nn.TransformerEncoder(seq_layer, num_layers=max(1, int(seq_transformer_layers)))
        else:
            self.seq_context_len = 1
            self.seq_in_proj = None
            self.seq_pos = None
            self.seq_time_enc = None
        # Feedforward context for non-recurrent mode
        self.ff_ctx = nn.Sequential(
            nn.Linear(3 * emb, rec_dim),
            nn.LayerNorm(rec_dim),
            nn.GELU(),
        )

        # External state shape used by PPO loops
        if self.use_gru:
            self.history_state_len = 1
        elif self.use_seq_transformer:
            self.history_state_len = self.seq_context_len
        else:
            self.history_state_len = 1

        # Broadcast GRU state to nodes (FiLM-style additive context)
        self.ctx_proj = nn.Linear(rec_dim, emb)

        self.edge_feature_mlp = nn.Sequential(
            nn.Linear(3 * emb + edge_in_dim, emb),
            nn.ReLU(),
            nn.Linear(emb, emb)
        )
        self.edge_norm = nn.LayerNorm(emb)

        self.mode_head = nn.Sequential(
            nn.Linear(rec_dim, hid), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, N_ACTION_MODES)
        )

        self.node_selector = nn.Sequential(
            nn.Linear(emb, hid), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 1)
        )
        self.node_action_head = nn.Sequential(
            nn.Linear(emb, hid), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, N_NODE_ACTIONS)
        )

        self.edge_selector = nn.Sequential(
            nn.Linear(emb, hid), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 1)
        )
        self.edge_action_head = nn.Sequential(
            nn.Linear(emb, hid), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, N_EDGE_ACTIONS)
        )


        # Value reads the GRU state directly
        self.value_head = nn.Sequential(
            nn.Linear(rec_dim, hid), nn.ReLU(),
            nn.Linear(hid, 1)
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * emb, emb),
            nn.ReLU(),
            nn.LayerNorm(emb)
        )

    def _edge_feature_encode(
        self,
        src_feat: torch.Tensor,
        dst_feat: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Equivalent edge feature path without materializing large concatenated edge inputs."""
        first = self.edge_feature_mlp[0]
        second = self.edge_feature_mlp[2]

        d = src_feat.size(-1)
        w = first.weight
        b = first.bias

        w_src = w[:, :d]
        w_dst = w[:, d : 2 * d]
        w_mul = w[:, 2 * d : 3 * d]
        w_attr = w[:, 3 * d :]

        hidden = F.linear(src_feat, w_src)
        hidden = hidden + F.linear(dst_feat, w_dst)
        hidden = hidden + F.linear(src_feat * dst_feat, w_mul)
        hidden = hidden + F.linear(edge_attr, w_attr, b)
        hidden = F.relu(hidden)
        return second(hidden)

    def _build_context(
        self,
        batch: Batch,
        prev_obs: torch.Tensor | None,
        prev_action: torch.Tensor | None,
        prev_reward: torch.Tensor | None,
        prev_done: torch.Tensor | None,
        B: int | None,
        T: int,
    ):
        x = batch.x

        # Node encodings via GINE
        h = self.enc(x, batch.edge_index, getattr(batch, "edge_attr", None))  # [sumN, emb]

        # Global mixing across all nodes in each graph via Transformer
        if self.tx is not None:
            h_tx = self.tx(h, batch.batch)  # [sumN, emb]
            alpha = torch.sigmoid(self.tx_alpha)
            h = (1.0 - alpha) * h + alpha * h_tx

        g_mean = global_mean_pool(h, batch.batch)  # [B*T, emb]
        g_max = global_max_pool(h, batch.batch)    # [B*T, emb]
        g = torch.cat([g_mean, g_max], dim=-1)     # [B*T, 2*emb]
        curr_obs_ctx = self.curr_obs_proj(g)       # [B*T, emb]

        raw_mean = global_mean_pool(x, batch.batch)  # [B*T, gnn_in_dim]
        raw_max = global_max_pool(x, batch.batch)    # [B*T, gnn_in_dim]
        curr_raw_obs = torch.cat([raw_mean, raw_max], dim=-1)  # [B*T, 2*gnn_in_dim]

        B_tot = g.size(0)
        if B is None:
            B = B_tot // T

        abstract_obs_steps = self.abstract_obs_stack_len - 1
        if prev_obs is None:
            prev_obs = curr_raw_obs.new_zeros((B_tot, abstract_obs_steps, curr_raw_obs.size(-1)))
        prev_obs = prev_obs.to(device=curr_raw_obs.device, dtype=curr_raw_obs.dtype)
        expected_prev_obs_shape = (B_tot, abstract_obs_steps, curr_raw_obs.size(-1))
        if prev_obs.shape != expected_prev_obs_shape:
            raise ValueError(
                f"prev_obs must have shape {expected_prev_obs_shape}, got {tuple(prev_obs.shape)}"
            )

        if prev_action is None:
            prev_action = g.new_zeros(B_tot)
        if prev_reward is None:
            prev_reward = g.new_zeros(B_tot)
        if prev_done is None:
            prev_done = g.new_zeros(B_tot)

        prev_action = prev_action.to(device=g.device, dtype=g.dtype).reshape(-1)
        prev_reward = prev_reward.to(device=g.device, dtype=g.dtype).reshape(-1)
        prev_done = prev_done.to(device=g.device, dtype=g.dtype).reshape(-1)
        if prev_action.numel() != B_tot or prev_reward.numel() != B_tot or prev_done.numel() != B_tot:
            raise ValueError(
                f"prev_* tensors must have batch size {B_tot}, got "
                f"action={prev_action.numel()}, reward={prev_reward.numel()}, done={prev_done.numel()}"
            )

        if self.use_prev_signals:
            prev_action_value = prev_action.clamp_min(0.0)
            prev_action_scalar = torch.stack(
                [
                    torch.log1p(prev_action_value),
                    torch.sqrt(prev_action_value + 1.0) - 1.0,
                    prev_action_value / (prev_action_value + 128.0),
                ],
                dim=-1,
            )
            prev_action_feat = self.prev_action_proj(prev_action_scalar)  # [B_tot, 32]
            prev_reward_feat = torch.tanh(prev_reward).unsqueeze(-1)  # [B_tot, 1]
            prev_done_feat = prev_done.clamp(0.0, 1.0).unsqueeze(-1)  # [B_tot, 1]
            prev_signals = torch.cat([prev_action_feat, prev_reward_feat, prev_done_feat], dim=-1)  # [B_tot, 34]
            prev_ctx = self.prev_signal_proj(prev_signals)  # [B_tot, emb]
        else:
            prev_ctx = g.new_zeros((B_tot, g_mean.size(-1)))

        if abstract_obs_steps > 0:
            prev_obs_ctx = self.abstract_obs_proj(prev_obs.reshape(B_tot * abstract_obs_steps, -1))
            prev_obs_ctx = prev_obs_ctx.view(B_tot, abstract_obs_steps, -1)
            abstract_obs_ctx = torch.cat([curr_obs_ctx.unsqueeze(1), prev_obs_ctx], dim=1)
        else:
            abstract_obs_ctx = curr_obs_ctx.unsqueeze(1)

        obs_ctx = self.abstract_obs_fuse(abstract_obs_ctx.reshape(B_tot, -1))  # [B_tot, 2*emb]
        g_ctx = torch.cat([obs_ctx, prev_ctx], dim=-1)             # [B_tot, 3*emb]
        return h, g, g_ctx, B, B_tot

    def _temporal_gru(self, g_ctx: torch.Tensor, h_in: torch.Tensor | None, B: int, T: int):
        if h_in is None:
            h_in = g_ctx.new_zeros((1, B, self.rec_dim))
        g_ctx_seq = g_ctx.view(B, T, -1)  # [B, T, 3*emb]
        z_seq, h_out = self.rnn(g_ctx_seq, h_in)
        z = z_seq.reshape(B * T, -1)
        return z, h_out

    def _temporal_seq_transformer(self, g_ctx: torch.Tensor, h_in: torch.Tensor | None, B: int, T: int):
        if h_in is None:
            h_in = g_ctx.new_zeros((self.seq_context_len, B, self.rec_dim))
        if h_in.dim() != 3 or h_in.size(0) != self.seq_context_len or h_in.size(1) != B or h_in.size(2) != self.rec_dim:
            raise ValueError(
                f"Temporal Transformer state must have shape ({self.seq_context_len}, {B}, {self.rec_dim}), "
                f"got {tuple(h_in.shape)}"
            )

        L = self.seq_context_len
        state = h_in.transpose(0, 1)  # [B, L, D]
        curr_tok = self.seq_in_proj(g_ctx)  # [B*T, D]
        g_seq = curr_tok.view(B, T, -1)  # [B, T, D]
        combined = torch.cat([state, g_seq], dim=1)  # [B, L+T, D]

        windows = combined.unfold(1, L, 1).permute(0, 1, 3, 2).contiguous()  # [B, T+1, L, D]
        windows = windows[:, 1:, :, :]  # [B, T, L, D]
        windows_flat = windows.reshape(B * T, L, -1)  # [B*T, L, D]
        windows_flat = windows_flat + self.window_pos_emb.unsqueeze(0)

        q_idx = torch.arange(L, device=state.device).unsqueeze(1)
        k_idx = torch.arange(L, device=state.device).unsqueeze(0)
        causal_mask = torch.where(q_idx >= k_idx, 0.0, float("-inf")).to(state.dtype)

        seq_out = self.seq_time_enc(windows_flat, mask=causal_mask)  # [B*T, L, D]
        z = seq_out[:, -1, :]
        h_out = combined[:, -L:, :].transpose(0, 1).contiguous()  # [L, B, D]
        return z, h_out

    def _temporal_ff(self, g_ctx: torch.Tensor, h_in: torch.Tensor | None, B: int, ref: torch.Tensor):
        z = self.ff_ctx(g_ctx)
        if h_in is None:
            h_out = torch.zeros(1, B, self.rec_dim, device=ref.device, dtype=ref.dtype)
        else:
            h_out = h_in
        return z, h_out

    def _decode_heads(self, h: torch.Tensor, g: torch.Tensor, z: torch.Tensor, batch: Batch):
        # Broadcast temporal context to nodes
        ctx = self.ctx_proj(z)                     # [B_tot, emb]
        ctx_node = ctx[batch.batch]                # [sumN, emb]
        h_nodes = self.fusion_mlp(torch.cat([h, ctx_node], dim=-1))

        # ------- Node branch logits -------
        node_select_logits = self.node_selector(h_nodes).squeeze(-1)           # [sumN]
        node_action_logits_per_node = self.node_action_head(h_nodes)           # [sumN, N_NODE_ACTIONS]

        fill_value = -1e9
        node_logits, node_exist_mask = to_dense_batch(
            node_select_logits, batch.batch, batch_size=g.size(0), fill_value=fill_value
        )
        node_action_logits, _ = to_dense_batch(
            node_action_logits_per_node, batch.batch, batch_size=g.size(0), fill_value=fill_value
        )

        # ------- Edge branch logits -------
        edge_action_index = getattr(batch, "edge_action_index", None)
        if edge_action_index is None:
            raise RuntimeError("Batch is missing edge_action_index required for edge policies.")
        if edge_action_index.numel() == 0:
            edge_repr = h_nodes.new_zeros((0, h_nodes.size(-1)))
            edge_batch = h_nodes.new_zeros((0,), dtype=torch.long)
        else:
            edge_sources = edge_action_index[0]
            edge_targets = edge_action_index[1]
            edge_batch = batch.batch[edge_sources]
            edge_attr = getattr(batch, "edge_action_attr", None)
            if edge_attr is None:
                edge_attr = h_nodes.new_zeros((edge_sources.size(0), N_EDGE_ATTR))
            src_feat = h_nodes[edge_sources]
            dst_feat = h_nodes[edge_targets]
            edge_repr = self.edge_norm(self._edge_feature_encode(src_feat, dst_feat, edge_attr))

        edge_select_logits = self.edge_selector(edge_repr).squeeze(-1)
        edge_action_logits_per_edge = self.edge_action_head(edge_repr)

        if edge_repr.size(0) == 0:
            edge_logits = edge_select_logits.new_zeros((g.size(0), 0))
            edge_action_logits = edge_action_logits_per_edge.new_zeros((g.size(0), 0, N_EDGE_ACTIONS))
            edge_exist_mask = edge_select_logits.new_zeros((g.size(0), 0), dtype=torch.bool)
        else:
            edge_logits, edge_exist_mask = to_dense_batch(
                edge_select_logits, edge_batch, batch_size=g.size(0), fill_value=fill_value
            )
            edge_action_logits, _ = to_dense_batch(
                edge_action_logits_per_edge, edge_batch, batch_size=g.size(0), fill_value=fill_value
            )

        mode_logits = self.mode_head(z)
        values = self.value_head(z).squeeze(-1)
        return (
            mode_logits,
            node_logits,
            node_action_logits,
            edge_logits,
            edge_action_logits,
            node_exist_mask,
            edge_exist_mask,
            values,
        )

    def forward(
        self,
        batch: Batch,
        h_in: torch.Tensor | None = None,
        prev_obs: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        prev_reward: torch.Tensor | None = None,
        prev_done: torch.Tensor | None = None,
        B: int | None = None,
        T: int = 1,
    ):
        h, g, g_ctx, B, _ = self._build_context(
            batch,
            prev_obs=prev_obs,
            prev_action=prev_action,
            prev_reward=prev_reward,
            prev_done=prev_done,
            B=B,
            T=T,
        )

        if self.use_gru:
            z, h_out = self._temporal_gru(g_ctx, h_in=h_in, B=B, T=T)
        elif self.use_seq_transformer:
            z, h_out = self._temporal_seq_transformer(g_ctx, h_in=h_in, B=B, T=T)
        else:
            z, h_out = self._temporal_ff(g_ctx, h_in=h_in, B=B, ref=g)

        (
            mode_logits,
            node_logits,
            node_action_logits,
            edge_logits,
            edge_action_logits,
            node_exist_mask,
            edge_exist_mask,
            values,
        ) = self._decode_heads(h, g, z, batch)
        return PolicyOutput(
            mode_logits=mode_logits,
            node_logits=node_logits,
            node_action_logits=node_action_logits,
            edge_logits=edge_logits,
            edge_action_logits=edge_action_logits,
            node_exists=node_exist_mask,
            edge_exists=edge_exist_mask,
            values=values,
            h_out=h_out,
        )

    def set_gru_usage(self, enabled: bool) -> None:
        """Enable or disable the GRU-based context at runtime."""
        self.use_gru = bool(enabled)

    def set_prev_signal_usage(self, enabled: bool) -> None:
        """Enable or disable previous-step signals (action/reward/done) at runtime."""
        self.use_prev_signals = bool(enabled)

    def init_history_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Create zero-initialized history state for external rollout/training loops."""
        return torch.zeros(self.history_state_len, int(batch_size), self.rec_dim, device=device, dtype=dtype)

    def load_pretrained_encoder(self, enc_state: dict, strict: bool = False):
        # remove the "enc." prefix to match your state keys:
        enc_only = {k.replace("enc.", "", 1): v for k, v in enc_state.items() if k.startswith("enc.")}
        if not enc_only:  # maybe the state_dict is already bare
            enc_only = enc_state
        self.enc.load_state_dict(enc_only, strict=strict)


class PolicyValueNet_GRU(PolicyValueNet):
    """Policy/value network with GRU temporal core."""

    def __init__(self, *args, **kwargs):
        kwargs["temporal_model"] = "gru"
        super().__init__(*args, **kwargs)

    def forward(
        self,
        batch: Batch,
        h_in: torch.Tensor | None = None,
        prev_obs: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        prev_reward: torch.Tensor | None = None,
        prev_done: torch.Tensor | None = None,
        B: int | None = None,
        T: int = 1,
    ):
        h, g, g_ctx, B, _ = self._build_context(
            batch,
            prev_obs=prev_obs,
            prev_action=prev_action,
            prev_reward=prev_reward,
            prev_done=prev_done,
            B=B,
            T=T,
        )
        z, h_out = self._temporal_gru(g_ctx, h_in=h_in, B=B, T=T)
        (
            mode_logits,
            node_logits,
            node_action_logits,
            edge_logits,
            edge_action_logits,
            node_exist_mask,
            edge_exist_mask,
            values,
        ) = self._decode_heads(h, g, z, batch)
        return PolicyOutput(
            mode_logits=mode_logits,
            node_logits=node_logits,
            node_action_logits=node_action_logits,
            edge_logits=edge_logits,
            edge_action_logits=edge_action_logits,
            node_exists=node_exist_mask,
            edge_exists=edge_exist_mask,
            values=values,
            h_out=h_out,
        )


class PolicyValueNet_TX(PolicyValueNet):
    """Policy/value network with temporal Transformer core."""

    def __init__(self, *args, **kwargs):
        kwargs["temporal_model"] = "tx"
        super().__init__(*args, **kwargs)

    def forward(
        self,
        batch: Batch,
        h_in: torch.Tensor | None = None,
        prev_obs: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        prev_reward: torch.Tensor | None = None,
        prev_done: torch.Tensor | None = None,
        B: int | None = None,
        T: int = 1,
    ):
        h, g, g_ctx, B, _ = self._build_context(
            batch,
            prev_obs=prev_obs,
            prev_action=prev_action,
            prev_reward=prev_reward,
            prev_done=prev_done,
            B=B,
            T=T,
        )
        z, h_out = self._temporal_seq_transformer(g_ctx, h_in=h_in, B=B, T=T)
        (
            mode_logits,
            node_logits,
            node_action_logits,
            edge_logits,
            edge_action_logits,
            node_exist_mask,
            edge_exist_mask,
            values,
        ) = self._decode_heads(h, g, z, batch)
        return PolicyOutput(
            mode_logits=mode_logits,
            node_logits=node_logits,
            node_action_logits=node_action_logits,
            edge_logits=edge_logits,
            edge_action_logits=edge_action_logits,
            node_exists=node_exist_mask,
            edge_exists=edge_exist_mask,
            values=values,
            h_out=h_out,
        )
    
