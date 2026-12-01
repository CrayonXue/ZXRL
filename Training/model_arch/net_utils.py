import os
from datetime import datetime

import torch


def normalize_temporal_model(temporal_model: str) -> str:
    temporal_model = str(temporal_model).lower()
    if temporal_model not in {"gru", "tx", "transformer", "seq_transformer"}:
        raise ValueError(f"Unsupported temporal_model={temporal_model}. Expected one of: gru, tx")
    return "tx" if temporal_model in {"tx", "transformer", "seq_transformer"} else "gru"


def _max_layer_index(keys: list[str], prefix: str, position: int) -> int | None:
    indices = []
    for key in keys:
        if not key.startswith(prefix):
            continue
        parts = key.split(".")
        if len(parts) <= position:
            continue
        try:
            indices.append(int(parts[position]))
        except ValueError:
            continue
    return max(indices) if indices else None


def load_pretrained_checkpoint(pretrained_path: str, device: torch.device) -> dict:
    if not os.path.isfile(pretrained_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrained_path}")

    payload = torch.load(pretrained_path, map_location=device)
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported pretrained payload type: {type(payload)}")
    return payload


def _get_policy_value_net_cls():
    from Training.model_arch.policy_value_net import PolicyValueNet

    return PolicyValueNet


def build_network(
    gnn_in_dim=None,
    edge_in_dim=None,
    emb=None,
    hid=None,
    layers=None,
    rec_dim=None,
    dropout=None,
    use_transformer=None,
    use_prev_signals=None,
    abstract_obs_stack_len=None,
    transformer_layers=None,
    temporal_model=None,
    seq_context_len=None,
    seq_transformer_layers=None,
    seq_nhead=None,
    seq_ff_mult=None,
    nhead=None,
    ff_mult=None,
    device: torch.device | None = None,
    pretrained_path="",
):
    device = device or get_device()
    payload = None
    inferred = {}
    if pretrained_path:
        payload = load_pretrained_checkpoint(pretrained_path, device)
        state = extract_pretrained_net_state(payload)
        inferred = infer_pretrained_network_config(payload, state)

    resolved = {
        "gnn_in_dim": gnn_in_dim,
        "edge_in_dim": edge_in_dim,
        "emb": emb,
        "hid": hid,
        "layers": layers,
        "rec_dim": rec_dim,
        "dropout": dropout,
        "use_transformer": use_transformer,
        "use_prev_signals": use_prev_signals,
        "abstract_obs_stack_len": abstract_obs_stack_len,
        "transformer_layers": transformer_layers,
        "temporal_model": temporal_model,
        "seq_context_len": seq_context_len,
        "seq_transformer_layers": seq_transformer_layers,
        "seq_nhead": seq_nhead,
        "seq_ff_mult": seq_ff_mult,
        "nhead": nhead,
        "ff_mult": ff_mult,
    }
    for key, value in inferred.items():
        if resolved[key] is None:
            resolved[key] = value

    missing = [key for key, value in resolved.items() if value is None]
    if missing:
        raise ValueError(
            f"Missing network parameters for build_network: {', '.join(missing)}. "
            f"Provide them explicitly or pass a pretrained_path with recoverable config."
        )

    temporal_model = normalize_temporal_model(resolved["temporal_model"])
    net_cls = _get_policy_value_net_cls()
    net = net_cls(
        gnn_in_dim=int(resolved["gnn_in_dim"]),
        edge_in_dim=int(resolved["edge_in_dim"]),
        emb=int(resolved["emb"]),
        hid=int(resolved["hid"]),
        layers=int(resolved["layers"]),
        rec_dim=int(resolved["rec_dim"]),
        dropout=float(resolved["dropout"]),
        use_transformer=bool(resolved["use_transformer"]),
        use_prev_signals=bool(resolved["use_prev_signals"]),
        abstract_obs_stack_len=int(resolved["abstract_obs_stack_len"]),
        transformer_layers=int(resolved["transformer_layers"]),
        temporal_model=temporal_model,
        seq_context_len=int(resolved["seq_context_len"]),
        seq_transformer_layers=int(resolved["seq_transformer_layers"]),
        seq_nhead=int(resolved["seq_nhead"]),
        seq_ff_mult=int(resolved["seq_ff_mult"]),
        nhead=int(resolved["nhead"]),
        ff_mult=int(resolved["ff_mult"]),
    ).to(device)

    if pretrained_path:
        load_pretrained_weights(net, pretrained_path, device, payload=payload)

    return net

def extract_pretrained_net_state(payload: dict) -> dict[str, torch.Tensor]:
    if "state_dict" in payload and isinstance(payload["state_dict"], dict):
        state = payload["state_dict"]
    elif "net_state_dict" in payload and isinstance(payload["net_state_dict"], dict):
        state = payload["net_state_dict"]
    else:
        state = payload

    tensor_items = {k: v for k, v in state.items() if isinstance(k, str) and torch.is_tensor(v)}
    if not tensor_items:
        raise ValueError("No tensor state_dict entries found in pretrained checkpoint.")

    has_net_prefix = any(k.startswith("net.") for k in tensor_items.keys())
    if has_net_prefix:
        return {k.replace("net.", "", 1): v for k, v in tensor_items.items() if k.startswith("net.")}
    return tensor_items


def infer_pretrained_network_config(payload: dict, state: dict[str, torch.Tensor]) -> dict:
    raw_config = payload.get("config", {}) if isinstance(payload, dict) else {}
    hparams = payload.get("hyper_parameters", {}) if isinstance(payload, dict) else {}
    config = raw_config if isinstance(raw_config, dict) else {}
    hparams = hparams if isinstance(hparams, dict) else {}
    state_keys = list(state.keys())

    emb_inferred = int(state["enc.edge_encoder.weight"].shape[0]) if "enc.edge_encoder.weight" in state else 1024
    edge_in_dim_inferred = int(state["enc.edge_encoder.weight"].shape[1]) if "enc.edge_encoder.weight" in state else None
    gnn_in_dim_inferred = int(state["enc.convs.0.nn.0.weight"].shape[1]) if "enc.convs.0.nn.0.weight" in state else None
    hid_inferred = int(state["mode_head.0.weight"].shape[0]) if "mode_head.0.weight" in state else 512

    rec_inferred = None
    if "rnn.weight_hh_l0" in state:
        rec_inferred = int(state["rnn.weight_hh_l0"].shape[1])
    elif "seq_in_proj.0.weight" in state:
        rec_inferred = int(state["seq_in_proj.0.weight"].shape[0])
    elif "ctx_proj.weight" in state:
        rec_inferred = int(state["ctx_proj.weight"].shape[1])
    if rec_inferred is None:
        rec_inferred = 256

    conv_max = _max_layer_index(state_keys, "enc.convs.", 2)
    tx_max = _max_layer_index(state_keys, "tx.enc.layers.", 3)
    seq_tx_max = _max_layer_index(state_keys, "seq_time_enc.layers.", 3)
    layers_inferred = 3 if conv_max is None else conv_max + 1
    transformer_layers_inferred = 2 if tx_max is None else tx_max + 1
    seq_transformer_layers_inferred = 2 if seq_tx_max is None else seq_tx_max + 1

    use_seq_inferred = any(key.startswith("seq_time_enc.") for key in state_keys)
    use_tx_inferred = any(key.startswith("tx.") for key in state_keys)

    temporal_model = (
        config.get("temporal_model")
        or hparams.get("temporal_model")
        or ("tx" if use_seq_inferred else "gru")
    )
    temporal_model = normalize_temporal_model(temporal_model)

    if "window_pos_emb" in state:
        seq_context_len_inferred = int(state["window_pos_emb"].shape[0])
    else:
        seq_context_len_inferred = 8

    ff_mult_inferred = 4
    if "tx.enc.layers.0.linear1.weight" in state and emb_inferred > 0:
        ff_mult_inferred = int(state["tx.enc.layers.0.linear1.weight"].shape[0] // emb_inferred)

    seq_ff_mult_inferred = 4
    if "seq_time_enc.layers.0.linear1.weight" in state and rec_inferred > 0:
        seq_ff_mult_inferred = int(state["seq_time_enc.layers.0.linear1.weight"].shape[0] // rec_inferred)

    return {
        "gnn_in_dim": config.get("gnn_in_dim", config.get("node_feat_dim", hparams.get("node_feat_dim", gnn_in_dim_inferred))),
        "edge_in_dim": config.get("edge_in_dim", config.get("edge_feat_dim", hparams.get("edge_feat_dim", edge_in_dim_inferred))),
        "emb": config.get("emb", config.get("emb_dim", hparams.get("emb_dim", emb_inferred))),
        "hid": config.get("hid", config.get("hid_dim", hparams.get("hid_dim", hid_inferred))),
        "layers": config.get("layers", hparams.get("layers", layers_inferred)),
        "rec_dim": config.get("rec_dim", hparams.get("rec_dim", rec_inferred)),
        "dropout": config.get("dropout", hparams.get("dropout", 0.1)),
        "use_transformer": config.get("use_transformer", hparams.get("use_transformer", use_tx_inferred)),
        "use_prev_signals": config.get("use_prev_signals", hparams.get("use_prev_signals", True)),
        "abstract_obs_stack_len": config.get(
            "abstract_obs_stack_len",
            config.get("obs_stack_len", hparams.get("abstract_obs_stack_len", hparams.get("obs_stack_len", 8))),
        ),
        "transformer_layers": config.get("transformer_layers", hparams.get("transformer_layers", transformer_layers_inferred)),
        "temporal_model": temporal_model,
        "seq_context_len": config.get("seq_context_len", hparams.get("seq_context_len", seq_context_len_inferred)),
        "seq_transformer_layers": config.get(
            "seq_transformer_layers",
            hparams.get("seq_transformer_layers", seq_transformer_layers_inferred),
        ),
        "seq_nhead": config.get("seq_nhead", hparams.get("seq_nhead", 8)),
        "seq_ff_mult": config.get("seq_ff_mult", hparams.get("seq_ff_mult", seq_ff_mult_inferred)),
        "nhead": config.get("nhead", hparams.get("nhead", 8)),
        "ff_mult": config.get("ff_mult", hparams.get("ff_mult", ff_mult_inferred)),
    }

def load_pretrained_weights(
    net,
    pretrained_path: str,
    device: torch.device,
    payload: dict | None = None,
) -> None:
    payload = payload or load_pretrained_checkpoint(pretrained_path, device)
    state = extract_pretrained_net_state(payload)
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(
        f"[PRETRAIN-OPT] Loaded pretrained weights from {pretrained_path} "
        f"(missing={len(missing)}, unexpected={len(unexpected)})",
        flush=True,
    )


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log_device_info(device: torch.device, prefix: str = "[TRAIN]") -> None:
    cuda_available = torch.cuda.is_available()
    print(
        f"{prefix} "
        f"device={device} cuda_available={cuda_available} "
        f"cuda_device_count={torch.cuda.device_count() if cuda_available else 0} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')} "
        f"SLURM_JOB_GPUS={os.environ.get('SLURM_JOB_GPUS', '<unset>')}",
        flush=True,
    )
    if cuda_available:
        print(f"{prefix} cuda_device_name={torch.cuda.get_device_name(device)}", flush=True)


def build_save_paths(save_dir: str, model_tag: str, filename_prefix: str) -> tuple[str, str]:
    os.makedirs(save_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = os.path.join(save_dir, f"{filename_prefix}_{model_tag}_{stamp}.pt")
    summary_path = os.path.splitext(checkpoint_path)[0] + ".summary.json"
    return checkpoint_path, summary_path


def write_latest_links(
    save_dir: str,
    checkpoint_path: str,
    summary_path: str,
    latest_checkpoint_name: str,
    latest_summary_name: str,
) -> None:
    latest_checkpoint = os.path.join(save_dir, latest_checkpoint_name)
    latest_summary = os.path.join(save_dir, latest_summary_name)

    for target, src in ((latest_checkpoint, checkpoint_path), (latest_summary, summary_path)):
        try:
            # Remove old link/file if it exists
            if os.path.lexists(target):
                os.remove(target)
            # Use copy instead of symlink for Windows compatibility
            import shutil
            shutil.copy2(src, target)
        except OSError as e:
            print(f"[WARN] Failed to create latest link: {e}", flush=True)
            # Non-critical; silently continue


def resolve_init_paths(args, prefix: str = "[TRAIN]") -> tuple[str, str]:
    resume_path = getattr(args, "resume_from", "") or ""
    pretrained_path = getattr(args, "pretrained_from", "") or ""

    if resume_path and pretrained_path:
        print(
            f"{prefix} Both resume_from and pretrained_from are set; using resume_from for full-state resume "
            f"and ignoring pretrained_from.",
            flush=True,
        )
        pretrained_path = ""

    return resume_path, pretrained_path


def load_resume_checkpoint(
    *,
    resume_path: str,
    net,
    optimizer,
    scaler,
    device: torch.device,
    prefix: str = "[TRAIN]",
) -> tuple[int, float, list[dict]]:
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    payload = torch.load(resume_path, map_location=device)
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported resume payload type: {type(payload)}")

    state = extract_pretrained_net_state(payload)
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(
        f"{prefix} Resumed model weights from {resume_path} "
        f"(missing={len(missing)}, unexpected={len(unexpected)})",
        flush=True,
    )

    optimizer_state = payload.get("optimizer_state_dict")
    if isinstance(optimizer_state, dict):
        optimizer.load_state_dict(optimizer_state)

    scaler_state = payload.get("scaler_state_dict")
    if isinstance(scaler_state, dict):
        scaler.load_state_dict(scaler_state)

    start_epoch = int(payload.get("epoch", -1)) + 1
    best_val_loss = float(payload.get("best_val_loss", float("inf")))
    history = payload.get("history", [])
    if not isinstance(history, list):
        history = []

    print(
        f"{prefix} Resuming training from epoch={start_epoch} best_val_loss={best_val_loss:.6f}",
        flush=True,
    )
    return start_epoch, best_val_loss, history
