"""Evaluate a checkpoint produced by ``train_ppo_extractor.py``.

The reported fields intentionally follow the definitions in
``Training.train.ppo_extractor`` and ``Extract2CircuitEnv``:
``extract_success_rate`` is the fraction of terminal episodes whose info has
``final_t`` (the same definition used by the training logger).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from Training.model_arch.policy_utils import summarize_raw_obs
from Training.train.ppo_extractor import PPOLightningGNN
from Training.zxenv.env_configs import Extract2CircuitEnvConfig, RewardConfig, ZXEnvConfig
from Training.zxenv.own_constants import NODE_FEATURE_DIM, N_EDGE_ATTR
from Training.zxenv.Resetters_Graph import Resetter_TransformedGraphBank


def _env_fn(bank_path: str, args):
    def make_env():
        resetter = Resetter_TransformedGraphBank(
            bank_path=bank_path,
            seed=None if args.resetter_seed < 0 else args.resetter_seed,
            shuffle=bool(args.shuffle),
        )
        return __import__("Training.zxenv.env_extract2circuit", fromlist=["Extract2CircuitEnv"]).Extract2CircuitEnv(
            Extract2CircuitEnvConfig(
                base=ZXEnvConfig(max_steps=args.env_max_steps, resetter=resetter),
                reward=RewardConfig(
                    step_penalty=args.step_penalty,
                    cnot_reward=args.cnot_reward,
                    t_reward=args.t_reward,
                    gate_reward=args.gate_reward,
                    finish_bonus_base=args.finish_bonus_base,
                    reward_normalized=bool(args.reward_normalized),
                    amplify=args.amplify,
                ),
                score_normalized=bool(args.score_normalized),
            )
        )
    return make_env


def build_exp_name(args) -> str:
    """Build the same graph-bank filename stem as train_ppo_extractor.py."""
    return (
        f"nq[{args.num_qubits_min}-{args.num_qubits_max}]_"
        f"gates[{args.min_gates}-{args.max_gates}]_"
        f"T{args.p_t}_H{args.p_h}_S{args.p_s}_CX{args.p_cnot}_X{args.p_not}_"
        f"length{args.data_length}_seed{args.data_seed}_steps{args.data_steps}"
    )


def evaluate(args) -> dict[str, Any]:
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    bank_path = args.bank or str(Path(args.data_dir) / f"TransformedGraphBank_{build_exp_name(args)}.pkl")
    env_fn = _env_fn(bank_path, args)
    # Lightning restores every architecture hyperparameter from the checkpoint.
    model = PPOLightningGNN.load_from_checkpoint(
        args.checkpoint,
        env_fn=env_fn,
        node_feat_dim=NODE_FEATURE_DIM,
        edge_feat_dim=N_EDGE_ATTR,
        num_envs=1,
        make_vec=True,
        map_location=device,
    )
    model.to(device).eval()

    terminal_infos = []
    truncated_infos = []
    returns, lengths = [], []
    for _ in range(args.episodes):
        # SubprocVecEnv always returns batches (lists), even with num_envs=1.
        # The policy helper expects one Data object and one ndarray mask here.
        reset_datas, reset_masks = model.vec.reset()
        data, mask = reset_datas[0], reset_masks[0]
        hidden = model.net.init_history_state(1, device, dtype=torch.float32)
        stack_len = max(0, int(getattr(model, "abstract_obs_stack_len", 1)) - 1)
        prev_obs = torch.zeros(1, stack_len, 2 * NODE_FEATURE_DIM, device=device)
        prev_action = torch.zeros(1, device=device)
        prev_reward = torch.zeros(1, device=device)
        prev_done = torch.zeros(1, device=device)
        ep_return = 0.0
        for _step in range(args.env_max_steps):
            action, _, _, hidden, _ = model._select_action(
                [data], [mask], hidden, prev_obs, prev_action, prev_reward, prev_done
            )
            next_data, next_mask, rewards, dones, infos = model.vec.step(action.detach().cpu().numpy())
            reward, done, info = float(rewards[0]), bool(dones[0]), infos[0]
            ep_return += reward
            if done:
                returns.append(ep_return)
                lengths.append(int(info.get("step_count", _step + 1)))
                (truncated_infos if info.get("truncated") else terminal_infos).append(dict(info))
                break
            data, mask = next_data[0], next_mask[0]
            summary = summarize_raw_obs(data, feat_dim=NODE_FEATURE_DIM).to(device)
            if stack_len:
                prev_obs = torch.roll(prev_obs, shifts=1, dims=1)
                prev_obs[:, 0, :] = summary
            prev_action.fill_(int(action[0].item()))
            prev_reward.fill_(float(reward))
        else:
            truncated_infos.append({"truncated": True, "step_count": args.env_max_steps})

    n_terminal = len(terminal_infos)
    success = sum(info.get("final_t") is not None for info in terminal_infos)
    result = {
        "episodes": args.episodes,
        "terminal_episodes": n_terminal,
        "truncated_episodes": len(truncated_infos),
        "extract_success_rate": success / max(1, n_terminal),
        "completion_rate": n_terminal / max(1, args.episodes),
        "return_mean": float(np.mean(returns)) if returns else 0.0,
        "return_std": float(np.std(returns)) if returns else 0.0,
        "ep_len_mean": float(np.mean(lengths)) if lengths else 0.0,
        "final_t_mean": float(np.mean([x["final_t"] for x in terminal_infos if x.get("final_t") is not None])) if success else None,
        "final_cnot_mean": float(np.mean([x["final_cnot"] for x in terminal_infos if x.get("final_cnot") is not None])) if success else None,
        "final_gates_mean": float(np.mean([x["final_gates"] for x in terminal_infos if x.get("final_gates") is not None])) if success else None,
    }
    model.vec.close()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--bank", default="", help="Optional explicit bank path; otherwise data_dir/exp_name is used")
    p.add_argument("--data-dir", default="Training/data/data_train")
    p.add_argument("--data-length", type=int, default=1000)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--data-steps", type=int, default=100)
    p.add_argument("--num-qubits-min", type=int, default=2)
    p.add_argument("--num-qubits-max", type=int, default=6)
    p.add_argument("--min-gates", type=int, default=5)
    p.add_argument("--max-gates", type=int, default=30)
    p.add_argument("--p-t", type=float, default=0.2)
    p.add_argument("--p-h", type=float, default=0.2)
    p.add_argument("--p-s", type=float, default=0.2)
    p.add_argument("--p-cnot", type=float, default=0.2)
    p.add_argument("--p-not", type=float, default=0.2)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--env-max-steps", type=int, default=100)
    p.add_argument("--resetter-seed", type=int, default=0)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--step-penalty", type=float, default=0.02)
    p.add_argument("--cnot-reward", type=float, default=0.0)
    p.add_argument("--t-reward", type=float, default=0.0)
    p.add_argument("--gate-reward", type=float, default=0.0)
    p.add_argument("--finish-bonus-base", type=float, default=5.0)
    p.add_argument("--reward-normalized", type=int, default=0)
    p.add_argument("--score-normalized", type=int, default=1)
    p.add_argument("--amplify", type=float, default=1.0)
    p.add_argument("--output", default="")
    args = p.parse_args()
    result = evaluate(args)
    print(f"Data bank: {args.bank or str(Path(args.data_dir) / f'TransformedGraphBank_{build_exp_name(args)}.pkl')}")
    print(f"Evaluated checkpoint {args.checkpoint} on {args.episodes} episodes:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
