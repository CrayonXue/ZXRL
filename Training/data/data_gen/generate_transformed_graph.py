"""Generate a bank of graphs by rewriting circuits from an existing circuit-bank.

Steps:
1) Reset the environment using the existing circuit-bank.
2) Transform the environment's graph using a random policy.
3) Save the end graphs into a bank.
"""

import os
import pickle
from typing import Optional, List
import numpy as np

from Training.zxenv.env_configs import ZXEnvConfig
from Training.zxenv.env_zx import ZXCalculus
from Training.zxenv.Resetters_Circuit import Resetter_CircuitBank

class RewriteEnv:
    """Cleaner environment wrapper focused only on rewriting graphs."""

    def __init__(self, resetter: Resetter_CircuitBank, max_steps: int = 20):
        self._env = ZXCalculus(
            ZXEnvConfig(max_steps=max_steps, resetter=resetter, allow_stop=False)
        )
    
    def reset(self):
        """Reset with circuit-bank and return current graph."""
        self._env.reset()
        self.circuit = self._env.circuit
        return self._env.graph

    def valid_actions(self) -> np.ndarray:
        """Return valid action indices."""
        mask = self._env.get_action_mask()
        return np.where(mask == 1)[0]

    def step(self, action: int) -> bool:
        """Apply action. Returns done flag (always False for core env)."""
        self._env.step(int(action))
        return False

    @property
    def graph(self):
        return self._env.graph



def build_transformed_graph_bank(
    bank_path: str,
    output_path: Optional[str],
    max_steps: int = 20,
    seed: int = 123,
) -> List[object]:
    """Generate transformed graphs from a circuit bank using a random policy."""
    rng = np.random.default_rng(seed)

    if not os.path.exists(bank_path):
        raise FileNotFoundError(f"Circuit bank not found: {bank_path}")

    resetter = Resetter_CircuitBank(bank_path=bank_path, seed=seed, shuffle=False)
    env = RewriteEnv(resetter=resetter, max_steps=max_steps)

    total = len(resetter.circuits)

    transformed_graphs = {}
    transformed_graphs['circuits'] = []
    transformed_graphs['graphs'] = []
    for _ in range(total):
        env.reset()
        for _ in range(max_steps):
            valid = env.valid_actions()
            if len(valid) == 0:
                break
            action = rng.choice(valid)
            env.step(action)
        transformed_graphs['circuits'].append(env.circuit)
        transformed_graphs['graphs'].append(env.graph)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(transformed_graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(transformed_graphs['graphs'])} transformed graphs to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Rewrite graphs from an existing circuit bank using a random policy."
    )
    parser.add_argument("--data_dir",type=str,help="dir to save bank",)
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--data_length", type=int, default=1000, help="Number of graphs to keep in the bank.")
    parser.add_argument("--num_qubits_min", type=int, default=2)
    parser.add_argument("--num_qubits_max", type=int, default=6)
    parser.add_argument("--min_gates", type=int, default=5)
    parser.add_argument("--max_gates", type=int, default=30)
    parser.add_argument("--p_t", type=float, default=0.2)
    parser.add_argument("--p_h", type=float, default=0.2)
    parser.add_argument("--p_s", type=float, default=0.2)
    parser.add_argument("--p_cnot", type=float, default=0.2)
    parser.add_argument("--p_not", type=float, default=0.2)
    parser.add_argument("--circuit_seed", type=int, default=123)
    parser.add_argument("--seed", type=int, default=123)

    args = parser.parse_args()

    exp_name = f"nq[{args.num_qubits_min}-{args.num_qubits_max}]_gates[{args.min_gates}-{args.max_gates}]_T{args.p_t}_H{args.p_h}_S{args.p_s}_CX{args.p_cnot}_X{args.p_not}_length{args.data_length}_seed{args.circuit_seed}"
    circuits_path = os.path.join(args.data_dir, f"CircuitBank_{exp_name}.pkl")
    graphs_path = os.path.join(args.data_dir, f"TransformedGraphBank_{exp_name}_steps{args.max_steps}.pkl")


    build_transformed_graph_bank(
        bank_path=circuits_path,
        output_path=graphs_path,
        max_steps=args.max_steps,
        seed=args.seed,
    )
