"""Optimize circuit environment built on the pure ZXCalculus core."""
from typing import Optional, Dict, Set
from collections import Counter
import pickle
import signal
import numpy as np
import pyzx as zx
from pyzx.utils import VertexType, EdgeType
from Training.zxenv.env_configs import OptCircuitEnvConfig, ZXEnvConfig
from Training.zxenv.env_zx import ZXCalculus
import Training.zxenv.extractor as EXT

VT_Z = VertexType.Z
VT_X = VertexType.X
VT_H = VertexType.H_BOX
VT_BOUNDARY = VertexType.BOUNDARY

ET_S = EdgeType.SIMPLE
ET_H = EdgeType.HADAMARD


class OptCircuitEnv(ZXCalculus):
    """Environment for optimizing quantum circuits using ZX-calculus transformations."""
    def __init__(self, config: OptCircuitEnvConfig):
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
            valid_stop_step=config.base.valid_stop_step,
            allow_stop=True,
            model_extractor=config.base.model_extractor,
        )
        super().__init__(base_config)

        self.step_penalty = config.reward.step_penalty
        self.cnot_reward = config.reward.cnot_reward  # reward per reduced CNOT count
        self.t_reward = config.reward.t_reward  # reward per reduced T count
        self.gate_reward = config.reward.gate_reward  # reward per reduced total gate count
        self.finish_bonus_base = config.reward.finish_bonus_base
        self.truncation_penalty = float(max(0.0, config.reward.truncation_penalty))
        self.reference_gap_reward = float(config.reward.reference_gap_reward)
        self.reference_gap_loss_penalty = float(max(0.0, config.reward.reference_gap_loss_penalty))
        self.t_ref_loss_penalty = float(max(0.0, config.reward.t_ref_loss_penalty))
        self.cnot_ref_loss_penalty = float(max(0.0, config.reward.cnot_ref_loss_penalty))
        self.gate_ref_loss_penalty = float(max(0.0, config.reward.gate_ref_loss_penalty))
        self.reward_normalized = config.reward.reward_normalized
        self.amplify = config.reward.amplify
        self.extractor_stochastic = config.extractor_stochastic
        self.extractor_temperature = config.extractor_temperature
        self.extractor_max_steps = config.extractor_max_steps
        self.extractor_timeout_s = float(max(0.0, config.extractor_timeout_s))
        self.allow_stop = True

        self.revisit_penalty = float(max(0.0, config.revisit_penalty))
        self.stall_steps_limit = int(max(0, config.stall_steps_limit))
        self._stall_steps = 0
        self._last_graph_signature: tuple | None = None
        self._visited_signatures: Set[tuple] = set()
        self._revisit_steps = 0

    def _state_signature(self) -> tuple:
        verts = self._verts
        n_nodes = len(verts)
        n_edges = len(list(self.graph.edges()))

        z_count = 0
        x_count = 0
        phase_hist = [0] * (len(self._phase_buckets) + 1)
        
        degree_hist: Dict[int, int] = Counter()

        for v in verts:
            v = int(v)
            ty = self.types.get(v, self.graph.type(v))
            deg = int(self.graph.vertex_degree(v))
            degree_hist[deg] += 1
            if ty in (VT_Z, VT_X):
                if ty == VT_Z:
                    z_count += 1
                else:
                    x_count += 1
                phase = self.phases.get(v, self.graph.phase(v))
                phase_idx = self._phase_bucket_index(phase)
                phase_hist[phase_idx] += 1

        max_deg = max(degree_hist.keys()) if degree_hist else 0
        degree_tuple = tuple(degree_hist.get(d, 0) for d in range(max_deg + 1))

        edge_simple = 0
        edge_hadamard = 0
        for (u_raw, v_raw) in self.graph.edges():
            et = self.graph.edge_type((u_raw, v_raw))
            if et == ET_S:
                edge_simple += 1
            elif et == ET_H:
                edge_hadamard += 1

        return (
            n_nodes,
            n_edges,
            z_count,
            x_count,
            degree_tuple,
            tuple(phase_hist),
            edge_simple,
            edge_hadamard,
        )


    def reset(self)-> tuple:
        data, mask = super().reset()
        self.initial_circuit = self.circuit.to_basic_gates()
        stats = self.initial_circuit.stats_dict()
        self.initial_t = stats["tcount"]
        self.initial_cnot = stats["twoqubit"]
        self.initial_gates = stats["gates"]
        self.initial_nodes = self.n_spiders
        self.initial_edges = self.n_edges

        reference = self.compute_reference_stats()
        self.ref_final_t = reference['t']
        self.ref_final_cnot = reference['twoqubit']
        self.ref_final_gates = reference['gates']
        self.ref_final_nodes = reference['nodes']

        self.ref_score = self.score_function(self.ref_final_t, self.ref_final_cnot, self.ref_final_gates)
        self.ref_score_norm = self.score_norm_function(self.ref_final_t, self.ref_final_cnot, self.ref_final_gates)

    
        self._visited_signatures = set()
        self._revisit_steps = 0
        self._stall_steps = 0
        self._last_graph_signature = (
            self._state_signature()
            if self.revisit_penalty > 0.0 or self.stall_steps_limit > 0 else None
        )
        if self.revisit_penalty > 0.0:
            self._visited_signatures.add(self._last_graph_signature)

        return data, mask

    def compute_reference_stats(self):
        """Default training baseline; evaluators may supply precomputed counts."""
        ref_graph = self.initial_circuit.to_graph()
        zx.hsimplify.from_hypergraph_form(ref_graph)
        zx.simplify.full_reduce(ref_graph)
        final = zx.extract_circuit(ref_graph, up_to_perm=False).to_basic_gates()
        stats = final.stats_dict()
        return dict(t=stats['tcount'], twoqubit=stats['twoqubit'],
                    gates=stats['gates'], nodes=len(ref_graph.vertices()))

    def score_function(self, tcount, cnotcount, gatecount) -> float:
        t_reduced = self.initial_t - tcount
        cnot_reduced = self.initial_cnot - cnotcount
        gate_reduced = self.initial_gates - gatecount

        score = (
            self.t_reward * t_reduced +
            self.cnot_reward * cnot_reduced +
            self.gate_reward * gate_reduced
        )
        return score
    
    def score_norm_function(self, tcount, cnotcount, gatecount) -> float:
        t_reduced = self.initial_t - tcount
        cnot_reduced = self.initial_cnot - cnotcount
        gate_reduced = self.initial_gates - gatecount

        denom_t = max(1, int(self.initial_t))
        denom_cnot = max(1, int(self.initial_cnot))
        denom_gate = max(1, int(self.initial_gates))

        score_norm = (
            self.t_reward * t_reduced / denom_t +
            self.cnot_reward * cnot_reduced / denom_cnot +
            self.gate_reward * gate_reduced / denom_gate
        )
        return score_norm

    def step(self, action: int) -> tuple[int, int]:
        '''action: int, action to be applied to the environment,
        returns: (data,mask, reward, done)
        '''
        self.step_counter += 1
        _, _, _,_,_, stop_index, _ = self._action_layout()
        if action == stop_index or self.step_counter >= self.max_steps or self._graph_exceeds_budget():
            self.graph_before_extraction = self.graph.copy()
            self.apply_action(stop_index)
            self._rebuild_order_cache()
            data, mask = self.get_observation()

            done = 1
            info = {
                "terminated": True, 
                "truncated": not(action == stop_index), 
                "step_count": self.step_counter,
                }
            reward = self.finish_bonus_base
            if info["truncated"] and self.truncation_penalty > 0.0:
                reward -= self.truncation_penalty
                info["truncation_penalty_applied"] = self.truncation_penalty
            reward, info = self.get_final_circuit_info(self.final_circuit, reward, info)
            return data,mask, reward, done, info
        else:
            data, mask, _, _, _ = super().step(action)
            reward = 0
            done = 0
            info = {
                "terminated": done, 
                "truncated": False,
                "step_count": self.step_counter,
                "Current_T": self.current_t_count,
                "Current_Nodes": self.n_spiders,
                }

            signature = None
            if self.revisit_penalty > 0.0 or self.stall_steps_limit > 0:
                signature = self._state_signature()
            info["revisit_hit"] = 0
            if self.revisit_penalty > 0.0:
                if signature in self._visited_signatures:
                    reward -= self.revisit_penalty
                    self._revisit_steps += 1
                    info["revisit_hit"] = 1
                else:
                    self._visited_signatures.add(signature)

            if self.stall_steps_limit > 0:
                if self._last_graph_signature is not None and signature == self._last_graph_signature:
                    self._stall_steps += 1
                else:
                    self._stall_steps = 0
                self._last_graph_signature = signature
            info["stall_steps"] = self._stall_steps

            if self.stall_steps_limit > 0 and self._stall_steps >= self.stall_steps_limit:
                self.graph_before_extraction = self.graph.copy()
                self.final_circuit = self.stop_action()
                self._rebuild_order_cache()
                data, mask = self.get_observation()
                done = 1
                info.update(terminated=True, truncated=True, stall_truncated=True)
                reward += self.finish_bonus_base
                if self.truncation_penalty > 0.0:
                    reward -= self.truncation_penalty
                    info["truncation_penalty_applied"] = self.truncation_penalty
                reward, info = self.get_final_circuit_info(self.final_circuit, reward, info)

            return data, mask, reward, done, info

    def get_final_circuit_info(self, final_circuit, reward, info):
        if final_circuit is not None:
            # check whether the final circuit is identical to the initial circuit
            is_identical = zx.compare_tensors(final_circuit, self.initial_circuit)
            if not is_identical:
                state = {
                    "graph": self.graph,
                    "initial_circuit": self.initial_circuit,
                    "graph_before_extraction": self.graph_before_extraction,

                }
                with open("extraction_failure_debug_state.pkl", "wb") as f:
                    pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
                
                print(f"Warning: Final circuit does not match initial circuit! This may indicate an error in the extraction process. Debug state saved to extraction_failure_debug_state.pkl")
                return reward, info
                # Optionally,
            final_stats = self.final_circuit.stats_dict()
            self.final_t = final_stats['tcount'] 
            self.final_cnot = final_stats['twoqubit']
            self.final_gates = final_stats['gates']
            self.final_score = self.score_function(self.final_t, self.final_cnot, self.final_gates)
            self.final_score_norm = self.score_norm_function(self.final_t, self.final_cnot, self.final_gates)
            if self.reward_normalized:
                reward += self.final_score_norm
            else:
                reward += self.final_score * self.amplify

            # Reference terms use normalized scores and initial gate counts,
            # independently of reward_normalized and amplify.
            reference_gap = self.final_score_norm - self.ref_score_norm
            reference_gap_loss = max(0.0, -reference_gap)
            t_ref_loss_norm = max(0.0, self.final_t - self.ref_final_t) / max(1.0, self.initial_t)
            cnot_ref_loss_norm = max(0.0, self.final_cnot - self.ref_final_cnot) / max(1.0, self.initial_cnot)
            gate_ref_loss_norm = max(0.0, self.final_gates - self.ref_final_gates) / max(1.0, self.initial_gates)
            reference_reward = self.reference_gap_reward * reference_gap
            reference_penalty_total = (
                self.reference_gap_loss_penalty * reference_gap_loss
                + self.t_ref_loss_penalty * t_ref_loss_norm
                + self.cnot_ref_loss_penalty * cnot_ref_loss_norm
                + self.gate_ref_loss_penalty * gate_ref_loss_norm
            )
            reward += reference_reward - reference_penalty_total

            info.update(
                {
                    "final_t": self.final_t,
                    "final_cnot": self.final_cnot,
                    "final_gates": self.final_gates,
                    "final_score": self.final_score,
                    "final_score_norm": self.final_score_norm,
                    "initial_t": self.initial_t,
                    "initial_cnot": self.initial_cnot,
                    "initial_gates": self.initial_gates,
                    "T_reduced": self.initial_t - self.final_t, 
                    "CNOT_reduced": self.initial_cnot - self.final_cnot,
                    "nodes_reduced": self.initial_nodes - self.n_spiders,
                    "gates_reduced": self.initial_gates - self.final_gates,
                    "ref_final_t": self.ref_final_t,
                    "ref_final_cnot": self.ref_final_cnot,
                    "ref_final_gates": self.ref_final_gates,
                    "ref_score": self.ref_score,
                    "ref_score_norm": self.ref_score_norm,
                    "reference_gap": reference_gap,
                    "reference_gap_loss": reference_gap_loss,
                    "t_ref_loss_norm": t_ref_loss_norm,
                    "cnot_ref_loss_norm": cnot_ref_loss_norm,
                    "gate_ref_loss_norm": gate_ref_loss_norm,
                    "reference_reward": reference_reward,
                    "reference_penalty_total": reference_penalty_total,
                    "extracted": True,
                }
            )
        else:
            info.update(
                {
                    "extracted": False,
                }
            )
        return reward, info
    
    def stop_action(self):
        def _run_stop_action():
            if self.model_extractor is not None:
                return EXT.model_stop_action(
                    self.initial_circuit,
                    self.graph,
                    path=self.model_extractor,
                    stochastic=self.extractor_stochastic,
                    temperature=self.extractor_temperature,
                    max_steps=self.extractor_max_steps,
                )
            return EXT.stop_action(self.graph)

        if self.extractor_timeout_s <= 0.0 or not hasattr(signal, "setitimer"):
            return _run_stop_action()

        previous_handler = signal.getsignal(signal.SIGALRM)

        def _raise_timeout(signum, frame):
            raise TimeoutError(f"stop_action timed out after {self.extractor_timeout_s:.1f}s")

        try:
            signal.signal(signal.SIGALRM, _raise_timeout)
            signal.setitimer(signal.ITIMER_REAL, self.extractor_timeout_s)
            return _run_stop_action()
        except TimeoutError as exc:
            print(f"[WARN] {exc}", flush=True)
            return None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)
