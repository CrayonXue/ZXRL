import pickle
import numpy as np


class Resetter_TransformedGraphBank:
    """Resetter that samples from a dictionary D with
     D['graphs'] a list of transformed zx-diagrams
     D['circuits'] a list of corresponding circuits"""
    
    def __init__(self, bank_path: str, seed: int | None = None, shuffle: bool = True):
        with open(bank_path, "rb") as f:
            self.data = pickle.load(f)  # dict with 'graphs' and 'circuits' lists
        if not isinstance(self.data, dict) or 'graphs' not in self.data or 'circuits' not in self.data:
            raise ValueError("Invalid graph bank format. Expected dict with 'graphs' and 'circuits' keys.")
        if len(self.data['graphs']) == 0 or len(self.data['circuits']) == 0:
            raise ValueError("Empty graph bank.")
        if len(self.data['graphs']) != len(self.data['circuits']):
            raise ValueError("Mismatched number of graphs and circuits in bank.")
        self.rng = np.random.default_rng(seed)
        self.shuffle = shuffle
        self._idx = 0


    def reset(self):
        # sample
        if self.shuffle:
            idx = self.rng.integers(0, len(self.data['graphs']))  
        else:
            idx = self._idx % len(self.data['graphs'])
            self._idx += 1
        g = self.data['graphs'][idx]
        c = self.data['circuits'][idx]
        # Important: return a fresh copy so env mutations don’t leak
        return g.copy(),c


class Resetter_TransformedGraphBankCurriculum:
    """Resetter that samples from easy/hard graph banks with a dynamic hard ratio."""

    def __init__(
        self,
        easy_bank_path: str,
        hard_bank_path: str,
        hard_ratio: float = 0.0,
        seed: int | None = None,
        shuffle: bool = True,
    ):
        self.easy_resetter = Resetter_TransformedGraphBank(
            bank_path=easy_bank_path,
            seed=seed,
            shuffle=shuffle,
        )
        hard_seed = None if seed is None else int(seed) + 1
        self.hard_resetter = Resetter_TransformedGraphBank(
            bank_path=hard_bank_path,
            seed=hard_seed,
            shuffle=shuffle,
        )
        self.rng = np.random.default_rng(seed)
        self._hard_ratio = 0.0
        self.set_hard_ratio(hard_ratio)

    def set_hard_ratio(self, hard_ratio: float):
        self._hard_ratio = float(np.clip(float(hard_ratio), 0.0, 1.0))

    def get_hard_ratio(self) -> float:
        return float(self._hard_ratio)

    def reset(self):
        if float(self.rng.random()) < self._hard_ratio:
            return self.hard_resetter.reset()
        return self.easy_resetter.reset()


class Resetter_TransformedGraphBankMulti:
    """Resetter that samples from multiple graph banks according to configurable weights."""

    def __init__(
        self,
        bank_items: list[tuple[str, str, float]],
        seed: int | None = None,
        shuffle: bool = True,
    ):
        if not bank_items:
            raise ValueError("bank_items must be a non-empty list of (tag, bank_path, weight).")

        self.rng = np.random.default_rng(seed)
        self.tags = []
        self.resetters = {}
        self.sample_counts = {}
        self._weights = {}
        self._last_source_tag = ""

        for idx, (tag, bank_path, weight) in enumerate(bank_items):
            tag_str = str(tag)
            if not tag_str:
                raise ValueError("Each bank tag must be a non-empty string.")
            if tag_str in self.resetters:
                raise ValueError(f"Duplicated bank tag: {tag_str}")
            bank_seed = None if seed is None else int(seed) + idx
            self.resetters[tag_str] = Resetter_TransformedGraphBank(
                bank_path=bank_path,
                seed=bank_seed,
                shuffle=shuffle,
            )
            self.tags.append(tag_str)
            self.sample_counts[tag_str] = 0
            self._weights[tag_str] = float(weight)

        self._normalize_weights()

    def _normalize_weights(self):
        vals = np.array([max(0.0, float(self._weights[t])) for t in self.tags], dtype=np.float64)
        s = float(vals.sum())
        if s <= 0.0:
            vals = np.ones_like(vals) / max(1, len(vals))
        else:
            vals = vals / s
        for i, t in enumerate(self.tags):
            self._weights[t] = float(vals[i])

    def set_source_weights(self, weights: dict[str, float]):
        if not isinstance(weights, dict):
            raise ValueError("weights must be a dict[str, float].")
        for t, w in weights.items():
            if t in self._weights:
                self._weights[t] = float(w)
        self._normalize_weights()

    def get_source_weights(self) -> dict[str, float]:
        return {t: float(self._weights[t]) for t in self.tags}

    def get_source_sample_counts(self) -> dict[str, int]:
        return {t: int(self.sample_counts.get(t, 0)) for t in self.tags}

    def get_last_source_tag(self) -> str:
        return str(self._last_source_tag)

    def reset(self):
        probs = np.array([self._weights[t] for t in self.tags], dtype=np.float64)
        idx = int(self.rng.choice(len(self.tags), p=probs))
        tag = self.tags[idx]
        self._last_source_tag = tag
        self.sample_counts[tag] = int(self.sample_counts.get(tag, 0)) + 1
        return self.resetters[tag].reset()


class Resetter_GraphBank:
    def __init__(self, graph_bank_path: str,circuit_bank_path: str, seed: int | None = None, shuffle: bool = True):
        with open(graph_bank_path, "rb") as f:
            self.graphs = pickle.load(f)  # list[pyzx Graph]
        with open(circuit_bank_path, "rb") as f:
            self.circuits = pickle.load(f)  # list[pyzx Circuit]

        if not isinstance(self.graphs, list) or len(self.graphs) == 0:
            raise ValueError("Empty or invalid graph bank.")
        self.rng = np.random.default_rng(seed)
        self.shuffle = shuffle
        self._idx = 0


    def reset(self):
        # sample
        if self.shuffle:
            idx = self.rng.integers(0, len(self.graphs))  
        else:
            idx = self._idx % len(self.graphs)
            self._idx += 1
        g = self.graphs[idx]
        c = self.circuits[idx]
        # Important: return a fresh copy so env mutations don’t leak
        return g.copy(),c
    
class Resetter_graph:
    def __init__(self, circuit,graph=None):
        self.circuit = circuit
        if graph is not None:
            self.graph = graph
        else:
            self.graph = circuit.to_graph()

    def reset(self):
        return self.graph.copy(),self.circuit
