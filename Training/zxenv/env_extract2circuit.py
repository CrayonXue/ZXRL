"""Extraction-only environment built on the pure ZXCalculus core."""

from typing import Optional, Dict, Set
import pickle
from pyzx.utils import VertexType
from Training.zxenv.env_configs import Extract2CircuitEnvConfig, ZXEnvConfig
from Training.zxenv.env_zx import ZXCalculus
from Training.zxenv.read_circuit import read_circuit_like2circuit


class Extract2CircuitEnv(ZXCalculus):
    """environment for transforming graphs to circuit-like diagram."""

    def __init__(self, config: Extract2CircuitEnvConfig):
        self.config = config
        self.base_config = config.base
        self.reward_config = config.reward
        base_config = ZXEnvConfig(
            max_steps=config.base.max_steps,
            cycle_count_cap=config.base.cycle_count_cap,
            resetter=config.base.resetter,
            max_graph_nodes=config.base.max_graph_nodes,
            max_graph_edges=config.base.max_graph_edges,
            oversize_resample_attempts=config.base.oversize_resample_attempts,
            add_global_node=config.base.add_global_node,
            valid_stop_step=0,
            allow_stop=False,
            model_extractor=config.base.model_extractor,
        )
        super().__init__(base_config)
        self.step_penalty = config.reward.step_penalty
        self.cnot_reward = config.reward.cnot_reward
        self.t_reward = config.reward.t_reward
        self.gate_reward = config.reward.gate_reward
        self.finish_bonus_base = config.reward.finish_bonus_base
        self.allow_stop = False
        self.amplify = config.reward.amplify
        self.incompatibility_weight = config.reward.incompatibility_weight
        self._last_reward_components: Dict[str, float] = {}
        self._visited_signatures: Set[tuple] = set()
        self.reward_normalized = config.reward.reward_normalized
        self.score_normalized = config.score_normalized

    def circuit_like_metrics(self):
        num_uncovered = self.num_nodes_uncovered
        is_acyclic, cycle_length = self.exist_directed_cycle
        num_incompatible = self.num_incompatible_connections
        distance = (
            num_uncovered / max(1, self.initial_nodes)
            + cycle_length / max(1, self.initial_edges)
            + self.incompatibility_weight * num_incompatible / max(1, self.initial_edges)
        )
        is_circuit_like = bool(num_uncovered == 0 and is_acyclic and num_incompatible == 0)
        return distance, num_uncovered, cycle_length, is_circuit_like


    def circuit_like_distance(self):
        distance, num_uncovered, cycle_length, _ = self.circuit_like_metrics()
        return distance, num_uncovered, cycle_length

    def delta_distance(self, metrics=None):
        self.update_stats(metrics=metrics)
        delta_dist = self.previous_distance - self.current_distance
        delta_uncovered = self.previous_num_uncovered - self.current_num_uncovered
        delta_cycle = self.previous_cycle_length - self.current_cycle_length
        self._delta_incompatible_connections = (
            self.previous_num_incompatible_connections - self.current_num_incompatible_connections
        )
        self._delta_incompatible_connections_norm = (
            self.previous_incompatible_connections_norm - self.current_incompatible_connections_norm
        )
        self.previous_distance = self.current_distance
        self.previous_num_uncovered = self.current_num_uncovered
        self.previous_cycle_length = self.current_cycle_length
        self.previous_num_incompatible_connections = self.current_num_incompatible_connections
        self.previous_incompatible_connections_norm = self.current_incompatible_connections_norm
        return delta_dist, delta_uncovered, delta_cycle

    def _initialize_reward_baseline(self):
        self.update_stats()
        self.previous_distance = self.current_distance
        self.previous_num_uncovered = self.current_num_uncovered
        self.previous_cycle_length = self.current_cycle_length
        self.previous_num_incompatible_connections = self.current_num_incompatible_connections
        self.previous_incompatible_connections_norm = self.current_incompatible_connections_norm
        self._delta_incompatible_connections = 0
        self._delta_incompatible_connections_norm = 0.0
        self._last_reward_components = {}


    def reset(self):
        data, mask = super().reset()
        self.allow_stop = False
        self.current_data_source = "unknown"
        if hasattr(self.resetter, "get_last_source_tag"):
            try:
                self.current_data_source = str(self.resetter.get_last_source_tag())
            except Exception:
                self.current_data_source = "unknown"

        self.initial_circuit = self.circuit.to_basic_gates()
        stats = self.initial_circuit.stats_dict()
        self.initial_t = stats["tcount"]
        self.initial_cnot = stats["twoqubit"]
        self.initial_gates = stats["gates"]
        self.initial_nodes = self.n_spiders
        self.initial_edges = self.n_edges

        self._initialize_reward_baseline()

        self.initial_circuit_distance = self.current_distance

        return data, mask

    def update_stats(self, metrics=None):
        self.current_nodes = self.n_spiders
        if metrics is None:
            self.current_distance, self.current_num_uncovered, self.current_cycle_length = self.circuit_like_distance()
        else:
            self.current_distance, self.current_num_uncovered, self.current_cycle_length = metrics[:3]
        self.current_num_incompatible_connections = self.num_incompatible_connections
        self.current_incompatible_connections_norm = (
            self.current_num_incompatible_connections / max(1, self.initial_edges)
        )

    def reward_function(self, metrics=None):
        delta_dist, delta_uncovered, delta_cycle = self.delta_distance(metrics=metrics)
        if self.reward_normalized:
            reward = self.amplify*delta_dist - self.step_penalty
        else:
            reward = (
                delta_uncovered + delta_cycle
                + self.incompatibility_weight * self._delta_incompatible_connections
                - self.step_penalty
            )

        self._last_reward_components = {"delta_distance": float(delta_dist)}
        self._last_reward_components.update({"delta_uncovered": float(delta_uncovered)})
        self._last_reward_components.update({"delta_cycle": float(delta_cycle)})
        self._last_reward_components.update({
            "delta_incompatible_connections": float(self._delta_incompatible_connections),
            "delta_incompatible_connections_norm": float(self._delta_incompatible_connections_norm),
        })
        return reward

    def step(self, action: int):
        self.step_counter += 1
        if self.step_counter >= self.max_steps or self._graph_exceeds_budget():
            metrics = self.circuit_like_metrics()
            self.update_stats(metrics=metrics)
            final_circuit_distance, final_uncovered, final_cycle_length, _ = metrics
            
            # use classical method to extract circuit
            self.graph_before_extraction = self.graph.copy()
            self._rebuild_order_cache()
            data, mask = self.get_observation()
            reward = -1
            done = 1
            
            info = {
                "terminated": True,
                "truncated": True,
                "data_source": self.current_data_source,
                "step_count": self.step_counter,
                "initial_distance": self.initial_circuit_distance,
                "final_circuit_distance": final_circuit_distance,
                "distance_to_initial": final_circuit_distance - self.initial_circuit_distance,
                "final_uncovered": final_uncovered,
                "final_cycle_length": final_cycle_length,
                "incompatible_connections": self.current_num_incompatible_connections,
                "incompatible_connections_norm": self.current_incompatible_connections_norm,
                "final_incompatible_connections": self.current_num_incompatible_connections,
                "final_incompatible_connections_norm": self.current_incompatible_connections_norm,
                "delta_incompatible_connections": (
                    self.previous_num_incompatible_connections - self.current_num_incompatible_connections
                ),
                "delta_incompatible_connections_norm": (
                    self.previous_incompatible_connections_norm - self.current_incompatible_connections_norm
                ),
            }
            # reward, info = self.get_final_circuit_info(final_circuit, reward, info)
            return data, mask, reward, done, info
        
        data, mask, _, _, _ = super().step(action)
        metrics = self.circuit_like_metrics()
        reward = self.reward_function(metrics=metrics)
        distance, num_uncovered, cycle_length, is_circuit_like = metrics
        done = 1 if is_circuit_like else 0
        info = {
            "terminated": bool(done),
            "truncated": False,
            "data_source": self.current_data_source,
            "step_count": self.step_counter,
            "circuit_like_distance": distance,
            "uncovered_nodes": num_uncovered,
            "cycle_length": cycle_length,
            "incompatible_connections": self.current_num_incompatible_connections,
            "incompatible_connections_norm": self.current_incompatible_connections_norm,
        }
        info.update(self._last_reward_components)

        if done:
            self.graph_before_extraction = self.graph.copy()
            self.final_circuit = read_circuit_like2circuit(self.graph, paths=self.disjoint_paths)
            if self.final_circuit is not None:
                reward += self.finish_bonus_base
            reward, info = self.get_final_circuit_info(self.final_circuit, reward, info)


        return data, mask, reward, done, info

    def get_final_circuit_info(self, final_circuit, reward, info):
        if final_circuit is not None:
            # check whether the final circuit is identical to the initial circuit
            import pyzx as zx
            if len(self.graph.inputs()) <= 5:
                is_identical = zx.compare_tensors(final_circuit, self.initial_circuit)
                if not is_identical:
                    state = {
                        "graph": self.graph,
                        "initial_circuit": self.initial_circuit,
                        "graph_before_extraction": self.graph_before_extraction,

                    }
                    with open("extraction_failure_debug_state.pkl", "wb") as f:
                        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
                    
                    raise ValueError("Extracted circuit is not identical to the initial circuit, which should never happen.")
            final_circuit = final_circuit.to_basic_gates()
            final_t = final_circuit.stats_dict()["tcount"]
            final_cnot = final_circuit.stats_dict()["twoqubit"]
            final_gates = final_circuit.stats_dict()["gates"]
            final_score = self.t_reward * (self.initial_t - final_t) + self.cnot_reward * (
                self.initial_cnot - final_cnot) + self.gate_reward * (self.initial_gates - final_gates)
            final_score_norm = self.t_reward * (self.initial_t - final_t) / max(
                1, self.initial_t
            ) + self.cnot_reward * (self.initial_cnot - final_cnot) / max(
                1, self.initial_cnot
            ) + self.gate_reward * (self.initial_gates - final_gates) / max(
                1, self.initial_gates
                )
            
            if self.score_normalized:
                reward += final_score_norm
            else:
                reward += final_score
            
            info.update(
                {
                    "final_t": final_t,
                    "final_cnot": final_cnot,
                    "final_gates": final_gates,
                    "final_score": final_score,
                    "final_score_norm": final_score_norm,
                    "initial_t": self.initial_t,
                    "initial_cnot": self.initial_cnot,
                    "initial_gates": self.initial_gates,
                    "initlal_distance": self.initial_circuit_distance,
                    "extracted": True,
                }
            )
        else:
            info.update(
                {
                    "extracted": False,
                }
            )
            state = {
                    "graph": self.graph,
                    "initial_circuit": self.initial_circuit,
                    "graph_before_extraction": self.graph_before_extraction,
                }
            with open("read_failure_debug_state.pkl", "wb") as f:
                pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

        return reward, info
    
    def export_state(self) -> dict:
        state = super().export_state()
        state["extraction_reward_state"] = {
            "initial_nodes": self.initial_nodes,
            "initial_edges": self.initial_edges,
            "initial_circuit_distance": self.initial_circuit_distance,
            "data_source": self.current_data_source,
        }
        return state

    def import_state(self, state: dict):
        super().import_state(state)
        reward_state = state.get("extraction_reward_state", {})
        # Legacy snapshots omitted the episode denominators. Preserve an existing
        # episode's scale, or fix it once from the imported graph in a fresh env.
        self.initial_nodes = reward_state.get("initial_nodes", getattr(self, "initial_nodes", self.n_spiders))
        self.initial_edges = reward_state.get("initial_edges", getattr(self, "initial_edges", self.n_edges))
        stats = self.initial_circuit.stats_dict()
        self.initial_t = stats["tcount"]
        self.initial_cnot = stats["twoqubit"]
        self.initial_gates = stats["gates"]
        self.current_data_source = reward_state.get("data_source", getattr(self, "current_data_source", "unknown"))
        self._initialize_reward_baseline()
        self.initial_circuit_distance = reward_state.get(
            "initial_circuit_distance", getattr(self, "initial_circuit_distance", self.current_distance)
        )


    def stop_action(self):          
        raise NotImplementedError("stop_action is not implemented in Extract2CircuitEnv.")
