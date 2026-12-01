import os
import pickle
from Training.zxenv.Resetters_Graph import Resetter_TransformedGraphBank
from Training.zxenv.env_configs import ZXEnvConfig
from Training.zxenv.env_zx import ZXCalculus
from Training.data.data_gen.traj_utils import StepState,extract_random
from Training.zxenv.read_circuit import read_circuit_like2circuit
def build_env(
        exp_name: str,
        data_dir: str,
        data_steps: int,
    ):
    bank_path = os.path.join(data_dir, f"TransformedGraphBank_{exp_name}_steps{data_steps}.pkl")
    resetter = Resetter_TransformedGraphBank(bank_path = bank_path)
    env = ZXCalculus(ZXEnvConfig(resetter=resetter))
    return env

def build_extract_traj(
        out_dir: str,
        exp_name: str,
        data_dir: str,
        data_steps: int,
        max_episodes: int = 1000
):
    env = build_env(exp_name=exp_name, data_dir=data_dir, data_steps=data_steps)
    trajectories = []
    saved_steps=0
    for ep in range(int(max_episodes)):
        data, mask = env.reset()
        state = StepState(
            data=data,
            mask=mask,
            all_steps=[],
            frontier=[],
            extracted_nodes=set(),
            qubit_map={},
            neighbor_set=set(),
            gadgets={}
        )
        from func_timeout import func_timeout, FunctionTimedOut
        try:
            try:
                extracted = func_timeout(30, extract_random, args=(env,state))
            except:
                continue
        except FunctionTimedOut:
            continue
        # extracted = extract_random(env,state)
        extracte_steps = len(state.all_steps)
        if extracted:
            g = env.graph.copy()
            final_circuit = read_circuit_like2circuit(g, max_loops = 1000, debug = True)
            trajectory =  state.all_steps
            trajectories.append(trajectory)
            saved_steps += len(state.all_steps)
        else:
            continue
        print(f"Processed graph {ep} / {max_episodes}: "
              f"episodes collected = {len(trajectories)}, "
              f"extract steps = {extracte_steps}, "
              f"total saved steps = {saved_steps}")
    out_path = os.path.join(out_dir, f"ExtractTraj_{exp_name}_steps{data_steps}_maxep{max_episodes}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(trajectories, f)
    print(f"Saved {len(trajectories)} trajectories to {out_path}")



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing graph bank.")
    parser.add_argument("--data_length", type=int, required=True,
                        help="Number of graphs in the bank.")
    parser.add_argument("--num_qubits_min", type=int, default=3)
    parser.add_argument("--num_qubits_max", type=int, default=6)
    parser.add_argument("--min_gates", type=int, default=10)
    parser.add_argument("--max_gates", type=int, default=20)
    parser.add_argument("--p_t", type=float, default=0.3)
    parser.add_argument("--p_h", type=float, default=0.3)
    parser.add_argument("--p_s", type=float, default=0.3)
    parser.add_argument("--p_cnot", type=float, default=0.3)
    parser.add_argument("--p_not", type=float, default=0.3)
    parser.add_argument("--circuit_seed", type=int, default=0,
                        help="Seed for generating circuits in the bank.")
    parser.add_argument("--max_episodes", type=int, default=1000,
                        help="Maximum iterations for extraction in trajectory generation.")
    parser.add_argument("--data_steps", type=int, default=10)
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output directory for supervised dataset, e.g. 'data/'")
    

    args = parser.parse_args()
    exp_name =(
        f"nq[{args.num_qubits_min}-{args.num_qubits_max}]_gates[{args.min_gates}-{args.max_gates}]_T{args.p_t}_H{args.p_h}_S{args.p_s}_CX{args.p_cnot}_X{args.p_not}_length{args.data_length}_seed{args.circuit_seed}")
    max_episodes = min(args.data_length, args.max_episodes)
    build_extract_traj(
        out_dir=args.out_dir,
        exp_name=exp_name,
        data_dir=args.data_dir,
        data_steps=args.data_steps,
        max_episodes = max_episodes
    )
