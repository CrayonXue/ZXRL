#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import os
import pickle
from typing import List, Dict
import torch

from Training.zxenv.Resetters_Circuit import Resetter_CircuitBank
from Training.zxenv.env_configs import OptCircuitEnvConfig, RewardConfig, ZXEnvConfig
from Training.zxenv.env_optimize_circuit import OptCircuitEnv
from Training.model_arch.net_utils import build_network
from Training.model_arch.policy_utils import select_action, summarize_raw_obs
from Training.data.data_gen.traj_utils import StepState, full_reduce, extract

def build_env(exp_name: str,
              data_dir: str,
              resetter_seed: int,
              shuffle_bank: bool,
              env_max_steps: int,
              valid_stop_step: int,
              extractor_path: str,
              reward_config: RewardConfig,
              extractor_stochastic: bool,
              extractor_temperature: float,
              extractor_max_steps: int
              ) -> OptCircuitEnv:
    bank_path = os.path.join(data_dir, f"CircuitBank_{exp_name}.pkl")
    resetter = Resetter_CircuitBank(
        bank_path=bank_path,
        seed=None if resetter_seed < 0 else resetter_seed,
        shuffle=bool(shuffle_bank),
    )
    env_config = OptCircuitEnvConfig(
            base=ZXEnvConfig(
                max_steps=env_max_steps,
                resetter=resetter,
                valid_stop_step=valid_stop_step,
                model_extractor=extractor_path,
            ),
            reward=reward_config,
            extractor_stochastic=bool(extractor_stochastic),
            extractor_temperature=extractor_temperature,
            extractor_max_steps=extractor_max_steps,
        )
    env = OptCircuitEnv(env_config)
    return env

def continue_with_expert(env,steps,max_iters):
    expert_env = copy.deepcopy(env)
    initial_steps = steps.copy()
    data,mask = expert_env.get_observation()
    state = StepState(
            data=data,
            mask=mask,
            all_steps=initial_steps,
            frontier=[],
            extracted_nodes=set(),
            qubit_map={},
            neighbor_set=set(),
            gadgets={}
        )
    full_reduce(expert_env,state)
    extracted = extract(expert_env,state, max_iters=max_iters)
    if extracted:
        steps = state.all_steps
        return steps
    else:
        return None


def build_dagger_data(
        out_dir: str,
        model_path: str,
        exp_name: str,
        data_dir: str,
        extractor_path: str,
        reward_config: RewardConfig,
        device: torch.device = None,
        env_max_steps: int = 1000,
        max_episodes: int = 100,
        rollin_steps: int = 100,
        max_labels_per_episode: int = 0,
        label_every: int = 1,
        max_iters: int = 1000,
        greedy: bool = False,
        action_temperature: float = 1.0,
        resetter_seed: int = -1,
        shuffle_bank: bool = False,    
        valid_stop_step: int = 0,
        extractor_stochastic: bool = True,
        extractor_temperature: float = 1.0,
        extractor_max_steps: int = 500,
        ):
    device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
    net = build_network(pretrained_path=model_path, device=device)
    env = build_env(
        exp_name=exp_name,
        data_dir=data_dir,
        resetter_seed=resetter_seed,
        shuffle_bank=shuffle_bank,
        env_max_steps=env_max_steps,
        valid_stop_step=valid_stop_step,
        extractor_path=extractor_path,
        reward_config=reward_config,
        extractor_stochastic=extractor_stochastic,
        extractor_temperature=extractor_temperature,
        extractor_max_steps=extractor_max_steps 
        )



    trajectories = []
    total_labels = 0
    total_saved_steps = 0

    for ep in range(int(max_episodes)):
        data, mask = env.reset()
        h_in = net.init_history_state(1, device, dtype=torch.float32)
        abstract_obs_steps = max(0, int(getattr(net, "abstract_obs_stack_len", 1)) - 1)
        prev_obs = torch.zeros(1, abstract_obs_steps, 2 * net.gnn_in_dim, device=device, dtype=torch.float32)
        prev_action = None
        labels_this_ep = 0
        steps: List[Dict[str, any]] = []
        for t in range(int(rollin_steps)):
            if max_labels_per_episode > 0 and labels_this_ep >= int(max_labels_per_episode):
                # already collected enough labels for this episode, skip the rest of the roll-in steps
                break
            if int(label_every) <= 1 or (t % int(label_every) == 0):
                trajectory = continue_with_expert(env,steps,max_iters)

                if trajectory is not None:
                    trajectories.append(trajectory)
                    labels_this_ep += 1
                    total_labels += 1
                    total_saved_steps += len(trajectory)

            action, _logprob, _value, h_out, _ = select_action(
                net,
                data,
                mask,
                device,
                greedy=bool(greedy),
                temperature=action_temperature,
                h_in=h_in,
                prev_obs=prev_obs,
                prev_action=prev_action,
            )
            steps.append({
                "data": data,
                "mask": mask,
                "action": action
            })
            current_raw = summarize_raw_obs(data).to(device=device, dtype=torch.float32)
            data, mask, _reward, done, info = env.step(action)
            h_in = h_out.detach() if torch.is_tensor(h_out) else h_in
            if abstract_obs_steps > 0:
                prev_obs = torch.roll(prev_obs, shifts=1, dims=1)
                prev_obs[:, 0, :] = current_raw.unsqueeze(0)
            prev_action = torch.tensor([float(action)], device=device, dtype=torch.float32)

            if done or bool(info.get("truncated", False)):
                break

        
        print(
            f"[DAGGER-OPT] ep={ep + 1}/{max_episodes} traj={len(trajectories)} saved_steps={total_saved_steps}",
            flush=True,
        )

    out_path = os.path.join(
        out_dir,
        f"DAgger_{exp_name}.pkl"
    )
    with open(out_path, "wb") as f:
        pickle.dump(trajectories, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nSaved {len(trajectories)} trajectories ({total_saved_steps} steps) to: {out_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect DAgger trajectories for the end-to-end optimizer.")
    io_group = parser.add_argument_group("paths")
    io_group.add_argument("--model_path", type=str, required=True)
    io_group.add_argument("--extractor_path", type=str, required=True)
    io_group.add_argument("--data_dir", type=str, default="./data")
    io_group.add_argument("--out_dir", type=str, default="./dagger_data")
    io_group.add_argument("--device", type=str, default="")

    rollout_group = parser.add_argument_group("dagger rollout")
    rollout_group.add_argument("--max_episodes", type=int, default=200)
    rollout_group.add_argument("--rollin_steps", type=int, default=32)
    rollout_group.add_argument("--label_every", type=int, default=2)
    rollout_group.add_argument("--max_labels_per_episode", type=int, default=4)
    rollout_group.add_argument("--max_iters", type=int, default=1000)
    rollout_group.add_argument("--greedy", type=int, default=1)
    rollout_group.add_argument("--temperature", type=float, default=1.0)

    dataset_group = parser.add_argument_group("circuit bank")
    dataset_group.add_argument("--num_qubits_min", type=int, default=3)
    dataset_group.add_argument("--num_qubits_max", type=int, default=5)
    dataset_group.add_argument("--min_gates", type=int, default=20)
    dataset_group.add_argument("--max_gates", type=int, default=30)
    dataset_group.add_argument("--p_t", type=float, default=0.0)
    dataset_group.add_argument("--p_h", type=float, default=0.3)
    dataset_group.add_argument("--p_s", type=float, default=0.1)
    dataset_group.add_argument("--p_cnot", type=float, default=0.5)
    dataset_group.add_argument("--p_not", type=float, default=0.1)
    dataset_group.add_argument("--bank_length", type=int, default=10)
    dataset_group.add_argument("--circuit_seed", type=int, default=0)
    dataset_group.add_argument("--resetter_seed", type=int, default=42)
    dataset_group.add_argument("--shuffle_bank", type=int, default=0)

    env_group = parser.add_argument_group("environment")
    env_group.add_argument("--env_max_steps", type=int, default=300)
    env_group.add_argument("--valid_stop_step", type=int, default=20)
    env_group.add_argument("--extractor_stochastic", type=int, default=0)
    env_group.add_argument("--extractor_temperature", type=float, default=1.0)
    env_group.add_argument("--extractor_max_steps", type=int, default=300)

    reward_group = parser.add_argument_group("reward")
    reward_group.add_argument("--step_penalty", type=float, default=0.01)
    reward_group.add_argument("--cnot_reward", type=float, default=0.3)
    reward_group.add_argument("--t_reward", type=float, default=0.3)
    reward_group.add_argument("--gate_reward", type=float, default=0.4)
    reward_group.add_argument("--finish_bonus_base", type=float, default=1.0)
    reward_group.add_argument("--reward_normalized", type=int, default=0)
    reward_group.add_argument("--amplify", type=float, default=10.0)
    args = parser.parse_args()

    exp_name =(
            f"nq[{args.num_qubits_min}-{args.num_qubits_max}]_gates[{args.min_gates}-{args.max_gates}]_T{args.p_t}_H{args.p_h}_S{args.p_s}_CX{args.p_cnot}_X{args.p_not}_length{args.bank_length}_seed{args.circuit_seed}")
    reward_config = RewardConfig(
                step_penalty=args.step_penalty,
                cnot_reward=args.cnot_reward,
                t_reward=args.t_reward,
                gate_reward=args.gate_reward,
                finish_bonus_base=args.finish_bonus_base,
                reward_normalized=bool(args.reward_normalized),
                amplify=args.amplify,
            )

    build_dagger_data(
        out_dir=args.out_dir,
        model_path=args.model_path,
        exp_name=exp_name,
        data_dir=args.data_dir,
        resetter_seed=args.resetter_seed,
        shuffle_bank=bool(args.shuffle_bank),
        env_max_steps=args.env_max_steps,
        valid_stop_step=args.valid_stop_step,
        extractor_path=args.extractor_path,
        reward_config=reward_config,
        max_episodes=args.max_episodes,
        rollin_steps=args.rollin_steps,
        max_labels_per_episode=args.max_labels_per_episode,
        label_every=args.label_every,
        max_iters=args.max_iters,
        greedy=bool(args.greedy),
        action_temperature=args.temperature,
        extractor_stochastic=bool(args.extractor_stochastic),
        extractor_temperature=args.extractor_temperature,
        extractor_max_steps=args.extractor_max_steps,
        device=torch.device(args.device) if args.device else None,
    )
