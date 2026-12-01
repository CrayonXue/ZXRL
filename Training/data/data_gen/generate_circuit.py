import numpy as np
from typing import Optional
import os, pickle
from pyzx.circuit import Circuit
import random, types
from fractions import Fraction
from typing import Optional, Union


def random_circuit(        
        qubits: int,
        depth: int,
        p_cnot: float = 0.3,
        p_had: float = 0.1,
        p_t: float = 0.2,
        p_s: float = 0.1,
        p_not: float = 0.1,
        seed:Optional[int]=None
        ) -> Circuit:
    
    rand: Union[random.Random, types.ModuleType]
    if (seed is not None): rand = random.Random(seed)
    else: rand = random
    if p_cnot + p_had + p_t + p_s + p_not> 1:
        raise ValueError("Probabilities add up to more than 1.")
    p_not = 1 - (p_cnot + p_had + p_t + p_s)
    c = Circuit(qubits)
    while len(c.to_basic_gates()) < depth:
        r = rand.random()
        if r < p_cnot:
            # CNOT, 2 qubit gate
            tgt = rand.randrange(qubits)
            while True:
                ctrl = rand.randrange(qubits)
                if ctrl!=tgt: break
            c.add_gate("CNOT",tgt,ctrl)
        elif r < p_cnot + p_had:
            # Hadamard
            c.add_gate("HAD",rand.randrange(qubits))
        elif r < p_cnot + p_had + p_t:
            # T, phase=pi/4
            color = rand.random()
            if color < 0.5: c.add_gate("T",rand.randrange(qubits))
            else: c.add_gate("XPhase",rand.randrange(qubits),Fraction(1,4))
        elif r < p_cnot + p_had + p_t + p_s:
            # S, phase=pi/2
            color = rand.random()
            if color < 0.5: c.add_gate("S",rand.randrange(qubits))
            else: c.add_gate("SX",rand.randrange(qubits))
        else:
            # NOT, phase=pi
            color = rand.random()
            if color < 0.5: c.add_gate("NOT",rand.randrange(qubits))
            else: c.add_gate("Z",rand.randrange(qubits))
    return c 

def build_circuit_bank(
    out_dir: str,
    exp_name: str,
    length: int = 1000,
    num_qubits_min: int = 2,
    num_qubits_max: int = 6,
    min_gates: int = 5,
    max_gates: int = 30,
    p_s: float = 0.1,
    p_cnot: float = 0.2,
    p_not: float = 0.1,
    p_t: float = 0.2,
    p_h: float = 0.2,
    seed: int = 123,
    ):
    rng = np.random.default_rng(seed)
    circuits = []
    i=0
    while i < length:
        n_qubits = rng.integers(low=num_qubits_min, high=num_qubits_max+1)
        n_gates = rng.integers(low=min_gates, high=max_gates+1)
        fresh_seed = int(rng.integers(0, 2**31 - 1))
        c = random_circuit(n_qubits, n_gates,p_had=p_h, p_t=p_t, p_s=p_s, p_cnot=p_cnot, p_not = p_not, seed=fresh_seed)
        circuits.append(c)
        i += 1
    
    circuits_out_path = os.path.join(out_dir, f"CircuitBank_{exp_name}.pkl")
    os.makedirs(os.path.dirname(circuits_out_path) or ".", exist_ok=True)
    with open(circuits_out_path, "wb") as f:
        pickle.dump(circuits, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(circuits)} circuits to {circuits_out_path}")


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build a bank of random quantum circuits.")
    parser.add_argument("--out_dir", type=str, required=True, help="Ex:./data Directory to save the circuit bank (pickle file).")
    parser.add_argument("--length", type=int, default=1000, help="Number of circuits to keep in the bank.")
    parser.add_argument("--num_qubits_min", type=int, default=2)
    parser.add_argument("--num_qubits_max", type=int, default=6)
    parser.add_argument("--min_gates", type=int, default=5)
    parser.add_argument("--max_gates", type=int, default=30)
    parser.add_argument("--p_t", type=float, default=0.2)
    parser.add_argument("--p_h", type=float, default=0.2)
    parser.add_argument("--p_s", type=float, default=0.2)
    parser.add_argument("--p_cnot", type=float, default=0.2)
    parser.add_argument("--p_not", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)


    args = parser.parse_args()
    exp_name = f"nq[{args.num_qubits_min}-{args.num_qubits_max}]_gates[{args.min_gates}-{args.max_gates}]_T{args.p_t}_H{args.p_h}_S{args.p_s}_CX{args.p_cnot}_X{args.p_not}_length{args.length}_seed{args.seed}"
    

    build_circuit_bank(
        out_dir=args.out_dir,
        exp_name=exp_name,
        length=args.length,
        num_qubits_min=args.num_qubits_min,
        num_qubits_max=args.num_qubits_max,
        min_gates=args.min_gates,
        max_gates=args.max_gates,
        p_t=args.p_t,
        p_h=args.p_h,
        p_s=args.p_s,
        p_cnot=args.p_cnot,
        p_not=args.p_not,
        seed=args.seed,
    )