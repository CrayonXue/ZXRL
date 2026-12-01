
# This file contains the ZXCalculus environment class and functions to apply actions to the diagram
import statistics
import pickle
import numpy as np
from collections import defaultdict
import torch
from torch_geometric.data import Data
from typing import List, Optional, Tuple, Dict, Set
from fractions import Fraction
from pyzx.graph.base import VT
from pyzx.utils import EdgeType, VertexType

from .env_configs import ZXEnvConfig
from .own_constants import (INPUT, OUTPUT, GREEN, RED, HADAMARD,SIMPLE_EDGE,HADAMARD_EDGE,N_EDGE_ATTR, NODE_FEATURE_DIM, encode_phase)
from .own_constants import (N_NODE_ACTIONS, N_EDGE_ACTIONS)
from .own_constants import (SELECT_NODE_START, REMOVE_NODE_START,REMOVE_HADAMARD_START, COLOR_CHANGE_START, PI_COMMUTE_START, COPY_START,   SPLIT_H_START, UNFUSE_START, FUSE_2_H_START, CHANGE_S_COLOR_START)
from .own_constants import (FUSE_START, CONVERT_H2SIMP_START,  ADD_NODE_START, CONVERT_SIMP2H_START, BIALGEBRA_START, LCOMP_START)
from .own_constants import (SELECT_NODE_SPACE, SPLIT_H_SPACE, UNFUSE_SPACE,ADD_NODE_SPACE, CONVERT_SIMP2H_SPACE)
from . import actions as AC
from .circuit_like_condition import (
    to_networkx_graph, get_disjoint_paths, get_oriented_cycles,
    count_incompatible_connections,
)


VT_Z = VertexType.Z
VT_X = VertexType.X
VT_H = VertexType.H_BOX
VT_BOUNDARY = VertexType.BOUNDARY

ET_S = EdgeType.SIMPLE
ET_H = EdgeType.HADAMARD


class ZXCalculus():
    """Pure ZX-calculus graph class with actions and observations."""
    def __init__(self, config: ZXEnvConfig):
        """max_steps: maximum number of steps per trajectory,
        resetter: object that can reset the environment,
        """
        self.config = config
        self.max_steps = int(config.max_steps)
        if not isinstance(config.cycle_count_cap, int) or config.cycle_count_cap < 0:
            config.cycle_count_cap=0
        self.cycle_count_cap = config.cycle_count_cap
        self.resetter = config.resetter
        self.allow_stop = bool(config.allow_stop)
        self.step_counter: int = 0
        self.new_nodes: List[int] = []

        self.valid_stop_step = int(config.valid_stop_step)  # earliest step to allow stopping
        self.max_graph_nodes = int(config.max_graph_nodes) if (isinstance(config.max_graph_nodes, int) and config.max_graph_nodes > 0) else None
        self.max_graph_edges = int(config.max_graph_edges) if (isinstance(config.max_graph_edges, int) and config.max_graph_edges > 0) else None
        self.oversize_resample_attempts = max(1, int(config.oversize_resample_attempts))
        self.add_global_node = bool(config.add_global_node)

        self._phase_buckets = [
            Fraction(0, 1),
            Fraction(1, 4),
            Fraction(1, 2),
            Fraction(3, 4),
            Fraction(1, 1),
            Fraction(5, 4),
            Fraction(3, 2),
            Fraction(7, 4),
        ]

        self.model_extractor = config.model_extractor  # Placeholder for a model-based extractor, if used

        self._cache = {}

    def _clear_step_cache(self) -> None:
        self._cache = {}

    def _cached(self, key, build_fn):
        cache = getattr(self, "_cache", None)
        if cache is None:
            cache = self._cache = {}
        if key not in cache:
            cache[key] = build_fn()
        return cache[key]

    def _graph_exceeds_budget(self) -> bool:
        if self.max_graph_nodes is not None and self.n_spiders > self.max_graph_nodes:
            return True
        if self.max_graph_edges is not None and self.n_edges > self.max_graph_edges:
            return True
        return False

    def _initialize_graph_from_resetter(self) -> None:
        if self.resetter is None:
            return
        attempts = 0
        while True:
            self.graph, self.circuit = self.resetter.reset()
            self._clear_step_cache()
            self._rebuild_order_cache()
            if not self._graph_exceeds_budget():
                return
            attempts += 1
            if attempts >= self.oversize_resample_attempts:
                raise RuntimeError(
                    "Unable to sample a graph that satisfies the max-node/edge budget."
                    " Consider relaxing the limits or providing a smaller graph bank."
                )

    def _initialize_state_from_graph(self) -> None:
        self.inputs = self.graph.inputs()
        self.outputs = self.graph.outputs()

        self._selected_nodes = defaultdict(int)
        for v in self._verts:
            self._selected_nodes[int(v)] = 0

        self.current_nodes = self.n_spiders
        self.previous_nodes = self.current_nodes
        self.previous_cnot_proxy = self.current_cnot_proxy
        self.previous_t_count = self.current_t_count

    @property
    def _verts(self)-> List[VT]:
        return self._cached(
            "verts",
            lambda: sorted(
                map(int, self.graph.vertices()),
                key=lambda v: (self.graph.qubit(v), self.graph.row(v), int(v)),
            ),
        )
    @property
    def _id2pos(self)-> Dict[int,int]:
        return self._cached("id2pos", lambda: {int(v): i for i, v in enumerate(self._verts)})
    @property
    def _pos2id(self)-> Dict[int,int]:
        return self._cached("pos2id", lambda: {i: int(v) for i, v in enumerate(self._verts)})
    
    @property 
    def _edges(self)-> List[Tuple[int,int]]:
        def build_edges():
            E = []
            id2pos = self._id2pos
            for (u, v) in self.graph.edges():
                u, v = int(u), int(v)
                if u == v: continue
                E.append((u, v))
                E.append((v, u))
            return sorted(set(E), key=lambda p: (id2pos[p[0]], id2pos[p[1]]))
        return self._cached("edges", build_edges)

    @property
    def _edge_pos(self)-> Dict[Tuple[int,int],int]:
        return self._cached("edge_pos", lambda: { (int(u),int(v)): idx for idx, (u,v) in enumerate(self._edges)})

    @property
    def current_cnot_proxy(self)-> int:
        return sum([self.degrees[v]-2 for v in self._verts if self.degrees[v] > 2])/2
    
    @property
    def current_t_count(self)-> int:
        return self.count_T_nodes()

    @property
    def selected_nodes(self):
        """Dict-like mapping for selection flags with auto-zero for new nodes.

        Accessing `selected_nodes[v]` for any vertex `v` will return 0 if
        `v` was not previously present (i.e., newly created nodes).
        """
        # Ensure all current vertices are present and default to 0
        for v in self._verts:
            _ = self._selected_nodes[int(v)]  # populates missing keys with 0
        return self._selected_nodes

    @selected_nodes.setter
    def selected_nodes(self, value):
        """Allow assigning a dict; wrap into defaultdict(int)."""
        dd = defaultdict(int)
        for k, v in value.items():
            dd[int(k)] = int(v)
        self._selected_nodes = dd
        
    @property
    def n_spiders(self)->int:
        """Number of nodes in diagram"""
        return len(self._verts)
    
    @property
    def n_edges(self):
        """Number of edges in diagram"""
        return self._cached("n_edges", lambda: len(list(self.graph.edges())))

    @property
    def _nbrs(self):
        def build_nbrs():
            _nbrs = {}
            for v in self._verts:
                nbrs = list(map(int, self.graph.neighbors(v)))
                nbrs.sort(key=lambda n: (-self.graph.row(n), self.graph.qubit(n), int(n)))
                _nbrs[v] = nbrs
            return _nbrs
        return self._cached("nbrs", build_nbrs)

    @property
    def nodes_degrees(self):
        return [self.degrees[v] for v in self._verts]
    
    @property
    def G_nx(self):
        return self._cached("G_nx", lambda: to_networkx_graph(self.graph))

    @property
    def disjoint_paths(self):
        return self._cached("disjoint_paths", lambda: get_disjoint_paths(self.G_nx, self.inputs, self.outputs))

    @property
    def directed_cycles(self):
        return self._cached("directed_cycles", lambda: get_oriented_cycles(
            self.G_nx, self.disjoint_paths, cycle_count_cap=self.cycle_count_cap
        ))

    @property
    def exist_directed_cycle(self):
        def build_exist_directed_cycle():
            acyclic, cycle = self.directed_cycles
            if acyclic:
                return True, 0
            return False, (len(cycle) if cycle is not None else 0)
        return self._cached("exist_directed_cycle", build_exist_directed_cycle)

    @property
    def num_nodes_uncovered(self):
        def build_num_nodes_uncovered():
            covered_nodes = set().union(*self.disjoint_paths)
            uncovered_nodes = set(self._verts) - covered_nodes
            uncovered = [v for v in uncovered_nodes if self.types[v] != VertexType.H_BOX]
            return len(uncovered)
        return self._cached("num_nodes_uncovered", build_num_nodes_uncovered)

    @property
    def num_incompatible_connections(self) -> int:
        def build_count():
            return count_incompatible_connections(
                self.graph,
                self.disjoint_paths,
                types=self._cache.get("compatibility_types"),
                neighbors=self._nbrs,
                edge_types=self._cache.get("compatibility_edge_types"),
            )
        return self._cached("num_incompatible_connections", build_count)

    def is_circuit_like(self) -> bool:
        # Circuit-like when all conditions are met:
        # 1) All nodes are covered by disjoint IO paths
        # 2) The component graph from path edges is acyclic (no directed cycles)
        cond_paths = (self.num_nodes_uncovered == 0)
        cond_cycles, _ = self.exist_directed_cycle
        # 3) Effective cross-path connections match supported two-qubit gates.
        return bool(cond_paths and cond_cycles and self.num_incompatible_connections == 0)

    def _rebuild_order_cache(self):
        # self.graph.my_normalize()  # rearrange nodes position(qubit, row) in the graph
        self._clear_step_cache()
        verts = self._verts
        self.types ={v: self.graph.type(v) for v in verts}
        self.phases = {v: self.graph.phase(v) for v in verts}
        self.degrees = {v: self.graph.vertex_degree(v) for v in verts}
        self.incident_edge_counts = {v: len(self.graph.incident_edges(v)) for v in verts}
        self.edge_type_cache = {}
        for (u_raw, v_raw) in self.graph.edges():
            u = int(u_raw)
            v = int(v_raw)
            et = self.graph.edge_type((u_raw, v_raw))
            self.edge_type_cache[(u, v)] = et
            self.edge_type_cache[(v, u)] = et
        _nbrs = self._nbrs
        for v in verts:
            if self.types[v] != VT_BOUNDARY:
                r = statistics.mean([self.graph.row(n) for n in _nbrs[v]]+[self.graph.row(v)])
                self.graph.set_row(v, r)
        self._clear_step_cache()

        # Reuse fresh metadata for compatibility checks. Ordinary action methods
        # clear these entries, so a check before the next rebuild reads the graph
        # instead of reusing stale self.types / self.edge_type_cache attributes.
        self._cache["compatibility_types"] = self.types
        self._cache["compatibility_edge_types"] = self.edge_type_cache

    def _phase_bucket_index(self, phase) -> int:
        if phase is None:
            return len(self._phase_buckets)
        if isinstance(phase, Fraction):
            p = phase
        else:
            try:
                p = Fraction(float(phase)).limit_denominator(8)
            except Exception:
                return len(self._phase_buckets)
        for i, b in enumerate(self._phase_buckets):
            if p == b or np.isclose(float(p), float(b), atol=1e-6):
                return i
        return len(self._phase_buckets)

    def get_observation(self)-> tuple:
        """ observation
        Get data,mask from the environment's graph"""
        nodes_features = []
        verts = self._verts
        # Precompute normalizers
        max_row = self.graph.row(self.outputs[0])
        n_qubits = len(self.inputs)
        step_frac = float(self.step_counter) / max(1, self.max_steps)
        paths = self.disjoint_paths
        path_first_qubit_by_node: Dict[int, float] = {}
        path_node_set = set()
        for p in paths:
            if not p:
                continue
            first = int(p[0])
            first_qubit = float(self.graph.qubit(first))
            for node in p:
                path_node_set.add(int(node))
                # self.graph.set_qubit(node, first_qubit)
                path_first_qubit_by_node[int(node)] = first_qubit
        path_edges = {
            frozenset((int(a), int(b)))
            for p in paths
            for a, b in zip(p, p[1:])
        }
        directed_path_edges = {
            (int(a), int(b))
            for p in paths
            for a, b in zip(p, p[1:])
        }
        for v in verts:
            if v in self.inputs:
                node_type = INPUT
                node_phase = encode_phase(None)
            elif v in self.outputs:
                node_type = OUTPUT
                node_phase = encode_phase(None)
            elif self.types[v] == VT_Z:
                node_type = GREEN
                node_phase = encode_phase(self.phases[v])
            elif self.types[v] == VT_X:
                node_type = RED
                node_phase = encode_phase(self.phases[v])
            elif self.types[v] == VT_H:
                node_type = HADAMARD
                node_phase = encode_phase(None)
            
            degree = self.degrees[v]
            is_boundary = int(v in self.inputs or v in self.outputs)
            row_norm = self.graph.row(v) / max_row
            in_path = int(v in path_node_set and self.types[v] != VT_H)
            path_first_qubit = path_first_qubit_by_node.get(int(v), -1.0)


            node_feasture = (
                node_type
                + node_phase
                + [degree, is_boundary, row_norm, in_path]
                + [self.selected_nodes[int(v)]]
                + [path_first_qubit]
            )  # 5+10+4+1+1+1
            nodes_features.append(node_feasture)

        feature_dim = len(nodes_features[0]) if nodes_features else NODE_FEATURE_DIM
        if self.add_global_node:
            global_node_feat = [0] * feature_dim
            global_node_feat[-1] = step_frac
            nodes_features.append(global_node_feat)
        x = torch.tensor(nodes_features, dtype=torch.float32)
        if x.numel() == 0:
            raw_obs_summary = torch.zeros(2 * feature_dim, dtype=torch.float32)
        else:
            raw_obs_summary = torch.cat([x.mean(dim=0), x.max(dim=0).values], dim=0)


        id2pos = self._id2pos
        edge_list = self._edges

        if not edge_list:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, N_EDGE_ATTR), dtype=torch.float32)
            edge_action_index = torch.empty((2, 0), dtype=torch.long)
            edge_action_attr = torch.empty((0, N_EDGE_ATTR), dtype=torch.float32)

        else:
            uv: List[tuple[int,int]] = []
            ea: List[List[float]] = []

            def feat(a: int, b: int):
                et = self.graph.edge_type((a, b))
                if et == ET_S:
                    edge_type = SIMPLE_EDGE
                elif et == ET_H:
                    edge_type = HADAMARD_EDGE
                else:
                    edge_type = SIMPLE_EDGE
                same_color = int(
                    (self.types[a] in (VT_Z, VT_X)) and (self.types[a] == self.types[b])
                )
                in_path = int(
                    frozenset((a, b)) in path_edges and self.types[a] != VT_H and self.types[b] != VT_H
                )
                path_direction = 0
                if (a, b) in directed_path_edges:
                    path_direction = 1
                elif (b, a) in directed_path_edges:
                    path_direction = -1

                return edge_type + [same_color, in_path, path_direction]

            for (u, v) in edge_list:
                u, v = int(u), int(v)
                ui, vi = id2pos[u], id2pos[v]
                # u->v
                uv.append((ui, vi))
                ea.append(feat(u, v))
                # # v->u
                # uv.append((vi, ui))
                # ea.append(feat(v, u))

            N = len(verts)
            edge_action_count = len(uv)
            if self.add_global_node:
                nodes = torch.arange(N, dtype=torch.long)
                gidx = torch.full((N,), N, dtype=torch.long)
                uv += list(zip(nodes.tolist(), gidx.tolist()))
                uv += list(zip(gidx.tolist(), nodes.tolist()))
                ea += [[0]*N_EDGE_ATTR] * (2 * N)

            edge_index = torch.tensor(uv, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(ea, dtype=torch.float32)                  # [E, N_EDGE_ATTR]
            if edge_action_count > 0:
                edge_action_index = torch.tensor(uv[:edge_action_count], dtype=torch.long).t().contiguous()
                edge_action_attr = torch.tensor(ea[:edge_action_count], dtype=torch.float32)
            else:
                edge_action_index = torch.empty((2, 0), dtype=torch.long)
                edge_action_attr = torch.empty((0, N_EDGE_ATTR), dtype=torch.float32)
        # Precompute feasibility mask (variable length: N*node_act + E*edge_act + 1)
        mask = torch.from_numpy(self.get_action_mask().astype(np.int8))  # [A_var]
        data = Data(
            x=x, 
            edge_index=edge_index,
            edge_attr=edge_attr)
        data.edge_action_index = edge_action_index
        data.edge_action_attr = edge_action_attr
        data.global_node_count = 1 if self.add_global_node else 0
        data.raw_obs_summary = raw_obs_summary
        return data, mask

    def reset(self)-> tuple:
        '''
        returns: (data,mask)
        Resets the environment:
        1. Sample ZX_diagram.
        2. Set the step counter to zero.
        Return new initial observation
        '''
        self._clear_step_cache()
        self._initialize_graph_from_resetter()
        self.initial_circuit = self.circuit.to_basic_gates()
        self._initialize_state_from_graph()

        self.new_nodes = []
        self.step_counter = 0

        return self.get_observation()

    def _action_layout(self):
        verts = self._verts
        edges = self._edges
        N = len(verts)
        E = len(edges)
        node_action_limit = N * N_NODE_ACTIONS
        node_slot_limit = node_action_limit + (N_NODE_ACTIONS if self.add_global_node else 0)
        edge_total = E * N_EDGE_ACTIONS
        stop_index = node_slot_limit + edge_total  # <--- new: final single action
        total = stop_index + 1
        return N, E, node_action_limit, node_slot_limit, edge_total, stop_index, total

    def step(self, action: int) -> tuple:
        self.new_nodes = self.apply_action(action)
        self._clear_step_cache()
        self._rebuild_order_cache()
        data, mask = self.get_observation()
        return data, mask, 0, False, {}

    def delta_t_nodes(self):
        delta = self.previous_t_count - self.current_t_count
        self.previous_t_count = self.current_t_count
        return delta
    
    def delta_cnot_proxy(self):
        delta = self.previous_cnot_proxy - self.current_cnot_proxy
        self.previous_cnot_proxy = self.current_cnot_proxy
        return delta

    def delta_nodes(self):
        delta = self.previous_nodes - self.current_nodes
        self.previous_nodes = self.current_nodes
        return delta

    def count_T_nodes(self) -> int:
        return sum(1 for v in self._verts
               if self.types[v] in (VT_Z, VT_X) and is_t_like(self.phases[v]))

    # ==================import and export state=========================
    def export_state(self) -> dict:
        state = {
            "graph": pickle.dumps(self.graph, protocol=pickle.HIGHEST_PROTOCOL),
            "initial_circuit": pickle.dumps(self.initial_circuit, protocol=pickle.HIGHEST_PROTOCOL),

        }
        return state

    def import_state(self, state: dict):
        self.graph = pickle.loads(state["graph"])
        self.initial_circuit = pickle.loads(state["initial_circuit"])
        self._clear_step_cache()
        self._rebuild_order_cache()
        self._initialize_state_from_graph()


    # ==================Actions=========================
    def apply_action(self, action:int):
        verts = self._verts
        edges = self._edges
        N = len(verts)
        E = len(edges)
        node_action_limit = N * N_NODE_ACTIONS
        node_slot_limit = node_action_limit + (N_NODE_ACTIONS if self.add_global_node else 0)
        edge_total = E * N_EDGE_ACTIONS
        stop_index = node_slot_limit + edge_total
        if action < node_action_limit:
            node_pos = action // N_NODE_ACTIONS
            a = action % N_NODE_ACTIONS
            if a >= SELECT_NODE_START and a < SELECT_NODE_START+SELECT_NODE_SPACE:
                select = bool(a - SELECT_NODE_START)
                new_nodes = self.select_node(node_pos, select)
            elif a == REMOVE_NODE_START:
                new_nodes = self.remove_node(node_pos)
            elif a == REMOVE_HADAMARD_START:
                new_nodes = self.remove_hadamard(node_pos)
            elif a == COLOR_CHANGE_START:
                new_nodes = self.color_change(node_pos)
            elif a == PI_COMMUTE_START:
                new_nodes = self.pi_commute(node_pos)
            elif a == COPY_START:
                new_nodes = self.copy(node_pos)
            elif a >= SPLIT_H_START and a < SPLIT_H_START+SPLIT_H_SPACE:
                action_idx = a - SPLIT_H_START
                new_nodes = self.split_hadamard(node_pos, action_idx)
            elif a >= UNFUSE_START and a < UNFUSE_START + UNFUSE_SPACE:
                action_idx = a - UNFUSE_START
                new_nodes = self.unfuse(node_pos, action_idx)
            elif a == FUSE_2_H_START:
                action_idx = a - FUSE_2_H_START
                new_nodes = self.fuse_2_h(node_pos)
            elif a == CHANGE_S_COLOR_START:
                action_idx = a - CHANGE_S_COLOR_START
                new_nodes = self.change_s_color(node_pos)
            else:
                raise ValueError(f"Invalid node action {a} at node position {node_pos}.")
        elif action < node_slot_limit:
            raise ValueError(f"Action {action} falls inside a padded node slot and cannot be executed.")
        elif action < (node_slot_limit + edge_total):
            edge_action = action - node_slot_limit
            edge_pos = edge_action // N_EDGE_ACTIONS
            a = edge_action % N_EDGE_ACTIONS
            if a == FUSE_START:
                new_nodes = self.fuse_nodes(edge_pos)
            elif a == CONVERT_H2SIMP_START:
                new_nodes = self.convert_edge_H2simp(edge_pos)
            elif a >= CONVERT_SIMP2H_START and a < CONVERT_SIMP2H_START + CONVERT_SIMP2H_SPACE:
                action_idx = a - CONVERT_SIMP2H_START
                new_nodes = self.convert_edge_simp2H(edge_pos, action_idx)
            elif a>=ADD_NODE_START and a < ADD_NODE_START + ADD_NODE_SPACE:
                action_idx = a - ADD_NODE_START
                new_nodes = self.add_node(edge_pos, action_idx)
            elif a == BIALGEBRA_START:
                new_nodes = self.bialgebra_rule(edge_pos)
            elif a == LCOMP_START:
                new_nodes = self.lcomp(edge_pos)
            else:
                raise ValueError(f"Invalid edge action {a} at edge position {edge_pos}.")
        elif action == stop_index:
            new_nodes = []
            self.final_circuit = self.stop_action()
        else:
            raise ValueError(f"Invalid action {action} for current graph with {N} nodes and {E} edges.")
        return new_nodes


    def decode_action(self, action:int)-> tuple:
        verts = self._verts
        edges = self._edges
        N = len(verts)
        E = len(edges)
        node_action_limit = N * N_NODE_ACTIONS
        node_slot_limit = node_action_limit + (N_NODE_ACTIONS if self.add_global_node else 0)
        edge_total = E * N_EDGE_ACTIONS
        stop_index = node_slot_limit + edge_total
        if action < node_action_limit:
            node_pos = action // N_NODE_ACTIONS
            a = action % N_NODE_ACTIONS
            if a >= SELECT_NODE_START and a < SELECT_NODE_START+SELECT_NODE_SPACE:
                action_name = "select_node"
            elif a == REMOVE_NODE_START:
                action_name = "remove_node"
            elif a == REMOVE_HADAMARD_START:
                action_name = "remove_hadamard"
            elif a == COLOR_CHANGE_START:
                action_name = "color_change"
            elif a == PI_COMMUTE_START:
                action_name = "pi_commute"
            elif a == COPY_START:
                action_name = "copy"
            elif a >= SPLIT_H_START and a < SPLIT_H_START+SPLIT_H_SPACE:
                action_name = "split_hadamard"
            elif a >= UNFUSE_START and a < UNFUSE_START + UNFUSE_SPACE:
                action_name = "unfuse"
            elif a == FUSE_2_H_START:
                action_name = "fuse_2_h"
            elif a == CHANGE_S_COLOR_START:
                action_name = "change_s_color"
            else:
                raise ValueError(f"Invalid node action {a} at node position {node_pos}.")
            action_info = {"action_name": action_name,
                "node_pos": node_pos,
                "node_id": int(self._pos2id[node_pos]),
                "node_type": self.types[self._pos2id[node_pos]],
                "node_phase": self.phases[self._pos2id[node_pos]]}
            
        elif action < node_slot_limit:
            raise ValueError("Padding slot selected; no action to decode.")
        elif action < (node_slot_limit + edge_total):
            edge_action = action - node_slot_limit
            edge_pos = edge_action // N_EDGE_ACTIONS
            a = edge_action % N_EDGE_ACTIONS
            if a == FUSE_START:
                action_name = "fuse"
            elif a == CONVERT_H2SIMP_START:
                action_name = "convert_H2simp"
            elif a >= CONVERT_SIMP2H_START and a < CONVERT_SIMP2H_START + CONVERT_SIMP2H_SPACE:
                action_name = "convert_simp2H"
            elif a>=ADD_NODE_START and a < ADD_NODE_START + ADD_NODE_SPACE:
                action_name = "add_node"
            elif a == BIALGEBRA_START:
                action_name = "bialgebra_rule"
            elif a == LCOMP_START:
                action_name = "lcomp"
            else:
                raise ValueError(f"Invalid edge action {a} at edge position {edge_pos}.")
            if a == LCOMP_START:
                u , v = self._edges[edge_pos]
                _nbrs = self._nbrs
                u_ty = self.types[u]
                u_phase = self.phases[u]
                if u_ty == VT_Z and u_phase == 0:
                    nbrs_u = list(_nbrs[u])
                    nbrs_u.remove(v)
                    valid1 = (all(self.graph.edge_type((u, m)) == ET_H for m in nbrs_u))
                    valid2 = all(self.graph.type(m) == VT_Z for m in nbrs_u)
                    valid = valid1 and valid2
            action_info = {"action_name": action_name,
                "edge_pos": edge_pos,
                "edge": self._edges[edge_pos],
                "edge_type": self.graph.edge_type(self._edges[edge_pos]),
                "nodes_types": (self.types[self._edges[edge_pos][0]], self.types[self._edges[edge_pos][1]]),
                "nodes_phases": (self.phases[self._edges[edge_pos][0]], self.phases[self._edges[edge_pos][1]]),
                "nodes_degrees": (self.degrees[self._edges[edge_pos][0]], self.degrees[self._edges[edge_pos][1]]),
                "action_index": action,
                "masked": self.get_action_mask()[action],
                "lcomp_valid": (valid1, valid2,valid,nbrs_u) if a == LCOMP_START else None}
        elif action == stop_index:
            action_info = {"action_name": "stop_action"}
        else:
            raise ValueError(f"Invalid action {action} for current graph with {N} nodes.")
        

        return action_info
    # ----------------Action-----------------------
    def select_node(self, node_pos, select: int):
        v = self._verts[node_pos]
        self.selected_nodes[int(v)] = 1 if bool(select) else 0
        return []

    def remove_node(self, node_pos):
        # a = 0
        AC.remove_node(self.graph, self._verts[node_pos])
        self._clear_step_cache()
        return []

    def remove_hadamard(self, node_pos):
        # a = 1
        AC.remove_hadamard(self.graph, self._verts[node_pos])
        self._clear_step_cache()
        return []

    def color_change(self, node_pos):
        # a = 2
        AC.color_change(self.graph, self._verts[node_pos])
        self._clear_step_cache()
        return []

    def pi_commute(self, node_pos):
        # a = 3
        v = self._verts[node_pos]
        AC.pi_commute(self.graph, v)
        self._clear_step_cache()
        return []

    def copy(self,node_pos):
        # a = 4
        v = self._verts[node_pos]
        w = self._nbrs[v][0]   
        e = self.graph.edge(v, w)
        et = self.graph.edge_type(e)
        if et == ET_H:
            self.color_change(node_pos)
        
        new_nodes = AC.copy(self.graph, v) # return list of new nodes created
        self._clear_step_cache()
        return new_nodes

    def fuse_nodes(self, edge_pos):
        s, t = self._edges[edge_pos]
        AC.fuse_nodes(self.graph, s, t)
        self._clear_step_cache()
        return []

    def convert_edge_H2simp(self, edge_pos):
        s, t = self._edges[edge_pos]
        h = AC.convert_edge_H2simp(self.graph, s, t)
        self._clear_step_cache()
        return [h]

    def split_hadamard(self, node_pos,action_idx):
        """Hadamard unfuse action"""
        v = self._verts[node_pos]
        mode = action_idx %2 # 0:XZX, 1: ZXZ
        u1, u2, u3 = AC.split_hadamard(self.graph, v, mode)
        self._clear_step_cache()
        return [u1, u2, u3]

    def fuse_2_h(self, node_pos):
        """ convert a Z spider with phase 1/2 to X(-1/2) -- H -- X(-1/2)"""
        v = self._verts[node_pos]
        u1,u2 = AC.fuse_to_hadamard(self.graph, v)
        self._clear_step_cache()
        return [u1,u2]

    def change_s_color(self, node_pos):
        """ change Z(1/2) with only one neighbor to X(-1/2)"""
        v = self._verts[node_pos]
        AC.change_s_color(self.graph, v)
        self._clear_step_cache()
        return []

    def add_node(self,edge_pos, action_idx):
        ty=VT_Z if (action_idx %2)==0 else VT_X
        s,t = self._edges[edge_pos]
        new_node = AC.add_node(self.graph, s, t, ty)
        self._clear_step_cache()
        return [new_node]

    def convert_edge_simp2H(self, edge_pos, action_idx):
        ty=VT_Z if (action_idx %2)==0 else VT_X
        s,t = self._edges[edge_pos]
        v = AC.convert_edge_simp2H(self.graph, s, t, ty)
        self._clear_step_cache()
        return [v]

    def unfuse(self, node_pos, action_idx):
        
        v = self._verts[node_pos]
        nbrs = self._nbrs[v]
        if action_idx == 0:
            new_phase = 0
        else:
            new_phase = self.graph.phase(v)
        # phase_idx = action_idx % 8
        # new_phase = phase_idx*0.25
        new_node_neighbors =  [nbrs[i] for i in range(len(nbrs)) if self.selected_nodes[int(nbrs[i])]==1]
        child = AC.unfuse(self.graph, v, new_phase, new_node_neighbors)
        self._clear_step_cache()
        return [child]

    def bialgebra_rule(self, edge_pos):
        _nbrs = self._nbrs
        e = self._edges[edge_pos]
        v_i, v_j = e
        vt_i = self.types[v_i]
        vt_j = self.types[v_j]
        vp_i = self.phases[v_i]
        vp_j = self.phases[v_j]
        et = self.graph.edge_type(e)

        if et == ET_H:
            AC.color_change(self.graph, v_i)
            self._clear_step_cache()
            vt_i = self.graph.type(v_i)
            self.types[v_i] = vt_i
            e = self.graph.edge(v_i, v_j)
            et = self.graph.edge_type(e)
        if et == ET_S:
            if (vt_i, vt_j) in [(VT_Z, VT_X), (VT_X, VT_Z)]:

                vn_i = [n for n in _nbrs[v_i] if not n == v_j]
                vn_j = [n for n in _nbrs[v_j] if not n == v_i]

                if vp_i != 0 or len(vn_i) !=2:
                    child = AC.unfuse(self.graph, v_i, vp_i, vn_i[1:])
                    self._clear_step_cache()
                    vp_i = 0
                    self.phases[v_i] = vp_i
                    self.degrees[v_i] = self.graph.vertex_degree(v_i)
                    self.types[child] = self.graph.type(child)
                    self.phases[child] = self.graph.phase(child)
                    self.degrees[child] = self.graph.vertex_degree(child)
                    _nbrs = self._nbrs  # refresh neighbors after possible unfuse
                    vn_i = [n for n in _nbrs[v_i] if not n == v_j]
                    if len(vn_i) == 1:
                        child = AC.unfuse(self.graph, v_i, 0, [])
                        self._clear_step_cache()
                        vp_i = 0
                        self.phases[v_i] = vp_i
                        self.degrees[v_i] = self.graph.vertex_degree(v_i)
                        self.types[child] = self.graph.type(child)
                        self.phases[child] = self.graph.phase(child)
                        self.degrees[child] = self.graph.vertex_degree(child)
                        _nbrs = self._nbrs  # refresh neighbors after possible unfuse
                        vn_i = [n for n in _nbrs[v_i] if not n == v_j]
                    
                elif vp_j != 0 or len(vn_j) !=2:
                    child = AC.unfuse(self.graph, v_j, vp_j, vn_j[1:])
                    self._clear_step_cache()
                    vp_j = 0
                    self.phases[v_j] = vp_j
                    self.degrees[v_j] = self.graph.vertex_degree(v_j)
                    self.types[child] = self.graph.type(child)
                    self.phases[child] = self.graph.phase(child)
                    self.degrees[child] = self.graph.vertex_degree(child)
                    _nbrs = self._nbrs  # refresh neighbors after possible unfuse
                    vn_j = [n for n in _nbrs[v_j] if not n == v_i]
                    if len(vn_j) == 1:
                        child = AC.unfuse(self.graph, v_j, 0, [])
                        self._clear_step_cache()
                        vp_j = 0
                        self.phases[v_j] = vp_j
                        self.degrees[v_j] = self.graph.vertex_degree(v_j)
                        self.types[child] = self.graph.type(child)
                        self.phases[child] = self.graph.phase(child)
                        self.degrees[child] = self.graph.vertex_degree(child)
                        _nbrs = self._nbrs
                        vn_j = [n for n in _nbrs[v_j] if not n == v_i]
                # The above ensures both vn_i and vn_j have length 2 and phase 0 on v_i and v_j
                if self.graph.num_edges(v_i, v_j) != 1 or self.graph.num_edges(v_i, v_i) != 0 or self.graph.num_edges(v_j, v_j) != 0:
                    raise ValueError("There are self loops or multiple edges between v_i and v_j.")
                    
                vn_i = [n for n in _nbrs[v_i] if not n == v_j]
                vn_j = [n for n in _nbrs[v_j] if not n == v_i]
                if (len(vn_i) == 2 and len(vn_j) == 2 and vp_i == 0 and vp_j == 0):
                    u_i,u_j = AC.bialgebra(self.graph, v_i, v_j, vn_i[1], vn_j[1])
                    self._clear_step_cache()
                    return [u_i,u_j]
            
            else:
                raise ValueError("Bialgebra rule can only be applied between a Z and an X node.")
        else:
            raise ValueError("Unsupported edge type for bialgebra rule.", et)

    def lcomp(self, edge_pos):
        e = self._edges[edge_pos]
        v,o = e
        u = AC.lcomp(self.graph, v,o)
        self._clear_step_cache()
        return [u]


    def stop_action(self):
        pass
     
    # ==================Action mask=========================
    def get_action_mask(self) -> np.ndarray:
        verts = self._verts
        edges = self._edges
        N = len(verts)
        E = len(edges)
        node_slots = N + (1 if self.add_global_node else 0)
        node_total = node_slots * N_NODE_ACTIONS 
        edge_total = E * N_EDGE_ACTIONS
        global_mask = np.zeros(1, dtype=np.int32)
        if self.allow_stop and self.step_counter >= self.valid_stop_step:
            global_mask[0] = 1
        node_mask = np.zeros(node_total, dtype=np.int32)
        edge_mask = np.zeros(edge_total, dtype=np.int32)
        node_types = self.types
        node_phases = self.phases
        incident_edge_counts = getattr(self, "incident_edge_counts", {})
        edge_type_cache = getattr(self, "edge_type_cache", {})
        _nbrs = self._nbrs
        
        for i, v in enumerate(verts):
            base = i * N_NODE_ACTIONS
            neighbors_v = _nbrs[v]
            deg = len(neighbors_v)
            in_edges = incident_edge_counts.get(v, deg)
            ty = node_types[v]
            phase = node_phases[v]
            node_mask[base+SELECT_NODE_START:base+SELECT_NODE_START + SELECT_NODE_SPACE] = 1  # select/deselect always valid

            if ty in (VT_Z, VT_X):
                node_mask[base+COLOR_CHANGE_START] = 1
                node_mask[base+PI_COMMUTE_START] = 1
                node_mask[base+UNFUSE_START: base+UNFUSE_START + UNFUSE_SPACE] = 1 
                if phase in (Fraction(1,2), Fraction(3,2)):
                    if deg == 1:
                        node_mask[base+CHANGE_S_COLOR_START] = 1
                    elif deg == 2:
                        node_mask[base+FUSE_2_H_START] = 1
                if deg==1 and phase in (0,1):
                    nb = neighbors_v[0]
                    nb_ty = node_types.get(nb, self.types[nb])
                    et = edge_type_cache.get((v, nb))
                    if nb_ty in (VT_Z, VT_X):
                        if (et == ET_H and ty == nb_ty) or (et == ET_S and ty != nb_ty):
                            node_mask[base+COPY_START] = 1
                if in_edges==2 and phase == 0:
                    node_mask[base+REMOVE_NODE_START] = 1

            elif ty == VT_H:
                node_mask[base + REMOVE_HADAMARD_START] = 1
                node_mask[base+SPLIT_H_START: base+SPLIT_H_START+SPLIT_H_SPACE] = 1  # both split hadamard actions are always valid

        for e_idx, (u, v) in enumerate(edges):
            base = e_idx * N_EDGE_ACTIONS
            et = edge_type_cache.get((u, v))
            u_ty = node_types[u]
            v_ty = node_types[v]
            u_phase = node_phases[u]

            edge_mask[base + ADD_NODE_START: base + ADD_NODE_START + ADD_NODE_SPACE] = 1  # all add node actions are always valid
            if u_ty == VT_Z and u_phase == 0:
                nbrs_u = list(_nbrs[u])
                nbrs_u.remove(v)
                if (all(edge_type_cache.get((u, m)) == ET_H for m in nbrs_u)) and all(node_types.get(m, self.types[m]) == VT_Z for m in nbrs_u): 
                    edge_mask[base + LCOMP_START] = 1

            if et == ET_S:
                edge_mask[base + CONVERT_SIMP2H_START:base + CONVERT_SIMP2H_START + CONVERT_SIMP2H_SPACE] = 1
                if u_ty == v_ty and u_ty in (VT_Z, VT_X):
                    edge_mask[base + FUSE_START] = 1
                elif u_ty != v_ty and u_ty in (VT_Z, VT_X) and v_ty in (VT_Z, VT_X):
                    edge_mask[base + BIALGEBRA_START] = 1
            elif et == ET_H:
                edge_mask[base + CONVERT_H2SIMP_START] = 1
                if u_ty == v_ty and u_ty in (VT_Z, VT_X):
                    edge_mask[base + BIALGEBRA_START] = 1
        mask = np.concatenate([node_mask, edge_mask, global_mask])
        return mask

# The following functions are stand-alone functions to potentially make them jit compatible in the future
def is_t_like(phase):
    # Treat phase in multiples of 0.5 with tolerance
    try:
        p = float(phase)
    except Exception:
        p = phase  # if fraction-like, handle accordingly
    return any(np.isclose(p, k * 0.5+0.25, atol=1e-6) for k in (0,1,2,3))


def get_bit(n: int, idx: int) -> int:
    """Return the bit at index idx (LSB=0) for integer n. Works for n >= 0."""
    if idx < 0:
        raise ValueError("idx must be non-negative")
    return (n >> idx) & 1

