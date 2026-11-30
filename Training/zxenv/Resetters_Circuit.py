import pickle
import numpy as np

class Resetter_CircuitBank:
    def __init__(self, bank_path: str, seed: int | None = None, shuffle: bool = True):
        with open(bank_path, "rb") as f:
            self.circuits = pickle.load(f)  # list[pyzx Circuit]

        if not isinstance(self.circuits, list) or len(self.circuits) == 0:
            raise ValueError("Empty or invalid circuit bank.")
        self.rng = np.random.default_rng(seed)
        self.shuffle = shuffle
        self._idx = 0


    def reset(self):
        # sample
        if self.shuffle:
            idx = self.rng.integers(0, len(self.circuits))  
        else:
            idx = self._idx % len(self.circuits)
            self._idx += 1
        c = self.circuits[idx]
        g = c.to_graph()
        return g.copy(),c

class Resetter_Circuit:
    def __init__(self, c):
        self.circuit = c  # Wrap the single circuit in a list

    def reset(self):
        c = self.circuit
        g = c.to_graph()
        return g.copy(),c