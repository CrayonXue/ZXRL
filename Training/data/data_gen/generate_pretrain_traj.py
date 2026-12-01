import os
import pickle
from typing import List, Dict, Any
from Training.zxenv.Resetters_Circuit import Resetter_CircuitBank
from Training.zxenv.env_configs import ZXEnvConfig
from Training.zxenv.env_zx import ZXCalculus
from Training.data.data_gen.traj_utils import StepState, full_reduce, extract
from Training.zxenv.read_circuit import read_circuit_like2circuit
def build_pyzx_traj(
        out_dir: str,
        exp_name: str,
        data_dir: str,
        data_length: int,
        resetter_seed: int = -1,
        max_iters: int = 1000,
):
    bank_path = os.path.join(data_dir, f"CircuitBank_{exp_name}.pkl")
    resetter = Resetter_CircuitBank(
        bank_path=bank_path,
        seed=None if resetter_seed < 0 else resetter_seed,
    )
    env = ZXCalculus(
        ZXEnvConfig(resetter=resetter)
    )
    all_trajectories: List[List[Dict[str, Any]]] = []
    saved_steps = 0

    for circuit_idx in range(data_length):
        steps: List[Dict[str, Any]] = []
        data, mask = env.reset()
        initial_circuit = env.initial_circuit
        state = StepState(
            data=data,
            mask=mask,
            all_steps=steps,
            frontier=[],
            extracted_nodes=set(),
            qubit_map={},
            neighbor_set=set(),
            gadgets={}
        )
        from func_timeout import func_timeout, FunctionTimedOut
        try:
            func_timeout(30, full_reduce, args=(env,state))
        except FunctionTimedOut:
            continue
        # full_reduce(env,state)
        full_reduce_steps = len(state.all_steps)
        try:
            extracted = func_timeout(30, extract, args=(env,state), kwargs={"max_iters": max_iters})
        except FunctionTimedOut:
            continue
        # extracted = extract(env,state, max_iters=max_iters)
        extract_steps = len(state.all_steps) - full_reduce_steps
        
        if extracted:
            g = env.graph.copy()
            final_circuit = read_circuit_like2circuit(g, max_loops = 1000, debug = True)
            trajectory =  state.all_steps
            
            all_trajectories.append(trajectory)
            saved_steps += len(state.all_steps)
        else:
            continue

        print(f"Processed graph {circuit_idx} / {data_length}: "
              f"episodes collected = {len(all_trajectories)}, "
              f"full_reduce steps = {full_reduce_steps}, extract steps = {extract_steps}, "
              f"total supervised steps so far = {saved_steps}"
              )

    out_path = os.path.join(
        out_dir,
        f"Expert_{exp_name}.pkl"
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(all_trajectories, f)
    print(f"\nSaved {len(all_trajectories)} trajectories ({saved_steps} steps) to: {out_path}")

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
    parser.add_argument("--max_iters", type=int, default=1000,
                        help="Maximum iterations for the extract function.")
    parser.add_argument("--resetter_seed", type=int, default=-1,
                        help="Seed for Resetter_GraphBank; -1 means no seed.")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output directory for supervised dataset, e.g. 'data/'")
    

    args = parser.parse_args()
    exp_name =(
        f"nq[{args.num_qubits_min}-{args.num_qubits_max}]_gates[{args.min_gates}-{args.max_gates}]_T{args.p_t}_H{args.p_h}_S{args.p_s}_CX{args.p_cnot}_X{args.p_not}_length{args.data_length}_seed{args.circuit_seed}")
    build_pyzx_traj(
        out_dir=args.out_dir,
        exp_name=exp_name,
        data_dir=args.data_dir,
        data_length=args.data_length,
        resetter_seed=args.resetter_seed,
        max_iters=args.max_iters
    )
