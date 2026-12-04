# my_extract_circuit is adapted from PyZX's pyzx.extract.extract_circuit.
# Upstream: https://github.com/zxcalc/pyzx/blob/master/pyzx/extract.py
# PyZX - Python library for quantum circuit rewriting
#        and optimization using the ZX-calculus
# Copyright (C) 2018 - Aleks Kissinger and John van de Wetering
#
# The PyZX-derived portions are licensed under the Apache License, Version 2.0.
# You may not use those portions except in compliance with the License.
# A copy is provided in LICENSES/PyZX-Apache-2.0.txt, or may be obtained at:
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by ZXRL contributors: the classical extraction routine uses local
# graph-rewrite helpers, bounded iterations, and circuit-like readout.
# This attribution concerns the classical routine, not model_stop_action.

from .actions import *
import torch
from Training.zxenv.Resetters_Graph import Resetter_graph
from Training.zxenv.env_configs import Extract2CircuitEnvConfig, RewardConfig, ZXEnvConfig
from Training.zxenv.env_extract2circuit import Extract2CircuitEnv
from Training.zxenv.own_constants import NODE_FEATURE_DIM, N_EDGE_ATTR
from Training.zxenv.read_circuit import read_circuit_like2circuit
from Training.model_arch.net_utils import build_network, get_device
from Training.model_arch.policy_utils import select_action, summarize_raw_obs

def model_stop_action(initial_c, g, path, stochastic: bool = True, temperature: float = 1.0, max_steps: int = 1000, device: str | None = None):
    ''' extract circuit from graph using the trained model '''

    @torch.no_grad()
    def _select_action(net, data, mask, device, h_in, prev_obs, prev_action, prev_reward, prev_done, greedy: bool, temp: float):
        action, _logprob, _value, h_out, info = select_action(
            net,
            data,
            mask,
            device,
            greedy=greedy,
            temperature=temp,
            h_in=h_in,
            prev_obs=prev_obs,
            prev_action=prev_action,
            prev_reward=prev_reward,
            prev_done=prev_done,
        )
        return action, h_out


    run_device = torch.device(device) if device is not None else get_device()

    net = build_network(
        gnn_in_dim= NODE_FEATURE_DIM,
        edge_in_dim=N_EDGE_ATTR,
        device=run_device,
        pretrained_path=path,
    )
    net.eval()

    env = Extract2CircuitEnv(
        Extract2CircuitEnvConfig(
            base=ZXEnvConfig(
                max_steps=max_steps,
                resetter=Resetter_graph(initial_c, g),
            ),
            reward=RewardConfig(
                step_penalty=0.01,
                gate_reward=0.1,
                cnot_reward=0.5,
                t_reward=0.5,
                finish_bonus_base=5.0,
                reward_normalized=False,
                amplify=10.0,
            ),
        )
    )

    data, mask = env.reset()
    done = False
    info = {}
    steps = 0

    h_in = net.init_history_state(1, run_device, dtype=torch.float32)
    abstract_obs_steps = max(0, int(getattr(net, "abstract_obs_stack_len", 1)) - 1)
    prev_obs = torch.zeros(1, abstract_obs_steps, 2 * net.gnn_in_dim, device=run_device, dtype=torch.float32)
    prev_action = None
    prev_reward = None
    prev_done = None
    greedy = not bool(stochastic)

    while not done and steps < env.max_steps:
        action, h_out = _select_action(
            net,
            data,
            mask,
            run_device,
            h_in,
            prev_obs,
            prev_action,
            prev_reward,
            prev_done,
            greedy=greedy,
            temp=temperature,
        )
        h_in = h_out.detach() if torch.is_tensor(h_out) else h_in
        current_raw = summarize_raw_obs(data).to(device=run_device, dtype=torch.float32)
        data, mask, reward, done, info = env.step(action)
        if abstract_obs_steps > 0:
            prev_obs = torch.roll(prev_obs, shifts=1, dims=1)
            prev_obs[:, 0, :] = current_raw.unsqueeze(0)
        prev_action = torch.tensor([float(action)], device=run_device, dtype=torch.float32)
        prev_reward = torch.tensor([float(reward)], device=run_device, dtype=torch.float32)
        prev_done = torch.tensor([1.0 if done else 0.0], device=run_device, dtype=torch.float32)
        steps += 1

    if bool(info.get("extracted", False)):
        circuit = env.final_circuit
        if circuit is not None:
            return circuit.to_basic_gates()
    return None

def stop_action(g,max_iterations: int = 100, max_inner_loops: int = 100):
    ''' Extract to circuit using PyZX'''
    for v in list(g.vertices()):
        g.set_phase(v, Fraction(g.phase(v)))
        if g.type(v) == VertexType.H_BOX:
            remove_hadamard(g,v)
    circuit = my_extract_circuit(g,max_iterations=max_iterations, max_inner_loops=max_inner_loops)
    if circuit is not None:
        circuit = circuit.to_basic_gates()
    return circuit


def clean_frontier(g, frontier, extracted_nodes, qubit_map, max_loops: int = 1000, debug: bool = False):
    DID = True
    loops = 0
    while DID:
        did_single = clean_frontier_single(g, frontier, extracted_nodes, qubit_map)
        did_two = clean_frontier_two(g, frontier, extracted_nodes, qubit_map)
        DID = did_single or did_two
        loops += 1
        if loops >= max_loops:
            if debug:
                print(f"[extract] clean_frontier reached max_loops={max_loops}, frontier={len(frontier)}, extracted={len(extracted_nodes)}")
            break

def try_clean_and_get_neighbors(g, frontier, extracted_nodes, qubit_map, max_loops: int = 1000, debug: bool = False):
    DID = True
    neighbor_set, frontier = neighbors_of_frontier(g, frontier, extracted_nodes)
    loops = 0
    while (neighbor_set & set(frontier)) or DID:
        did_single = clean_frontier_single(g, frontier, extracted_nodes, qubit_map)
        did_two = clean_frontier_two(g, frontier, extracted_nodes, qubit_map)
        DID = did_single or did_two
        neighbor_set, frontier = neighbors_of_frontier(g, frontier, extracted_nodes)
        loops += 1
        if loops >= max_loops:
            if debug:
                print(f"[extract] try_clean_and_get_neighbors reached max_loops={max_loops}, frontier={len(frontier)}, neighbor_set={len(neighbor_set)}")
            break
    return neighbor_set, frontier

def my_extract_circuit(g, max_iterations: int = 100, max_inner_loops: int = 100, debug: bool = True):
    """Classical extraction adapted from PyZX's ``extract_circuit``.

    Uses local graph rewrites followed by circuit-like readout. See the
    module header for upstream attribution and Apache-2.0 license details.
    """
    inputs = g.inputs()
    outputs = g.outputs()
    extracted_nodes = set(outputs)
    
    qubit_map = dict()
    frontier = []
    for i, o in enumerate(outputs):
        v = list(g.neighbors(o))[0]
        if v not in inputs:
            frontier.append(v)
            qubit_map[v] = i

    for it in range(max_iterations):

        for _ in range(max_inner_loops):
            if not remove_hangings(g):
                break
        else:
            if debug:
                print(f"[extract] remove_hangings reached max_inner_loops={max_inner_loops}")
            return None

        frontier = [v for v in frontier if v in g.vertices()]

        clean_frontier(g, frontier, extracted_nodes, qubit_map, max_loops=max_inner_loops, debug=debug)
        neighbor_set, frontier = try_clean_and_get_neighbors(g, frontier, extracted_nodes, qubit_map, max_loops=max_inner_loops, debug=debug)
        if not frontier:
            break

        gadgets = get_gadgets(g)
        removed_gadget, frontier, gadgets, qubit_map = remove_gadget(g, frontier, neighbor_set, gadgets, extracted_nodes, qubit_map)   
        if removed_gadget:
            continue   
    
        neighbor_set, frontier = try_clean_and_get_neighbors(g, frontier, extracted_nodes, qubit_map, max_loops=max_inner_loops, debug=debug)
        
        apply_pivot(g, frontier, neighbor_set, extracted_nodes)
        extracted_nodes, qubit_map = clean_unused_nodes(g, frontier, extracted_nodes, qubit_map)
    else:
        return None
    # remove all identity nodes and remove all H-box
    for v in list(g.vertices()):
        nbr = list(g.neighbors(v))
        if g.type(v) in (VertexType.X, VertexType.Z) and g.phase(v) == 0 and len(nbr) == 2:
            remove_node(g,v)
        elif g.type(v) == VertexType.H_BOX:
            remove_hadamard(g,v)
    remove_scalar_nodes(g)
    c = read_circuit_like2circuit(g)
    return c

#  The following functions are helper functions used in my_extract_circuit
def remove_scalar_nodes(g):
    ''' Removes all scalar nodes those have no neighbors from the graph.'''
    scalar_nodes = [v for v in g.vertices() if g.vertex_degree(v) == 0]
    for v in scalar_nodes:
        phase = g.phase(v)
        if phase == 1:
            raise ValueError("Scalar node has phase 1, get zero scalar, something is wrong")
        g.remove_vertex(v)

def remove_hangings(g):
    ''' Removes all removable hanging nodes (degree 1) from the graph.'''
    hanging_nodes = [v for v in g.vertices() if g.vertex_degree(v) == 1 and v not in g.inputs() and v not in g.outputs()]
    removed = False
    for v in hanging_nodes:
        freshed_hanging_nodes = [u for u in g.vertices() if g.vertex_degree(u) == 1 and u not in g.inputs() and u not in g.outputs()]
        if v not in freshed_hanging_nodes:
            continue
        n = list(g.neighbors(v))[0]
        v_t = g.type(v)
        n_t = g.type(n)
        e = (v, n)
        et = g.edge_type(e)
        while n_t == VertexType.H_BOX:
            remove_hadamard(g,n)
            n = list(g.neighbors(v))[0]
            v_t = g.type(v)
            n_t = g.type(n)
            e = (v, n)
            et = g.edge_type(e)

        if et == EdgeType.SIMPLE:
            if n_t == v_t:
                fuse_nodes(g,n,v)
                removed = True
            elif n_t != v_t:
                if g.phase(v) in (0,1):
                    color_change(g,v)
                    copy(g,v)
                    removed = True
                elif g.phase(v) in (Fraction(1,2), Fraction(3,2)):
                    change_s_color(g,v)
                    fuse_nodes(g,n,v)
                    removed = True
        elif et == EdgeType.HADAMARD:
            if v_t == n_t:
                if g.phase(v) in (0,1):
                    color_change(g,v)
                    copy(g,v)
                    removed = True
                elif g.phase(v) in (Fraction(1,2), Fraction(3,2)):
                    color_change(g,v)
                    change_s_color(g,v)
                    fuse_nodes(g,n,v)
                    removed = True
            elif v_t != n_t:
                color_change(g,v)
                fuse_nodes(g,n,v)
                removed = True
    return removed

def get_gadgets(g):
    gadgets = {}
    for v in list(g.vertices()):
        if v not in g.vertices():
            continue
        if g.vertex_degree(v) == 1 and g.type(v) in (VertexType.Z, VertexType.X) and g.phase(v) in (Fraction(1,4), Fraction(3,4), Fraction(5,4), Fraction(7,4)):
            n = list(g.neighbors(v))[0]
            while g.type(n) == VertexType.H_BOX:
                remove_hadamard(g,n)
                n = list(g.neighbors(v))[0]
            if g.type(n) == VertexType.BOUNDARY:
                continue

            v_t = g.type(v)
            n_t = g.type(n)
            et = g.edge_type((v, n))
            if et == EdgeType.SIMPLE and n_t == v_t or et == EdgeType.HADAMARD and n_t != v_t:
                if et == EdgeType.HADAMARD:
                    color_change(g,v)
                fuse_nodes(g,n,v)
            elif et == EdgeType.SIMPLE and n_t != v_t or et == EdgeType.HADAMARD and n_t == v_t:
                if v_t == VertexType.X: color_change(g,v)
                if n_t == VertexType.X: color_change(g,n)
                if n in gadgets:
                    gadgets[n].append(v)
                else:
                    gadgets[n] = [v]
    return gadgets

def remove_gadget(g,frontier,neighbor_set,gadgets,extracted_nodes,qubit_map):
    removed_gadget = False
    for w in neighbor_set:
        if w not in gadgets: continue
        for v in g.neighbors(w):
            if v in frontier:
                w_b = unfuse(g,w,new_node_phase=g.phase(w), new_node_neighbors=[])
                v_b = [o for o in g.neighbors(v) if o in extracted_nodes][0]
                pivot_composation(g,w,v,w_b,v_b)
                del gadgets[w]
                removed_gadget = True
                _ = clean_frontier_single(g,frontier,extracted_nodes,qubit_map)
                _ = clean_frontier_two(g,frontier,extracted_nodes,qubit_map)
                break
    return removed_gadget,frontier,gadgets,qubit_map


def clean_unused_nodes(g,frontier,extracted_nodes,qubit_map):
    left_nodes = list(set(g.vertices())-set(frontier))
    for v in left_nodes:
        v_t = g.type(v)
        v_phase = g.phase(v)
        if v_t == VertexType.H_BOX:
            if v_phase != 0:
                raise ValueError(f"Illegal H-box {v} with non_zero phase {v_phase}")
            remove_hadamard(g,v)
            if v in extracted_nodes:
                extracted_nodes.remove(v)
                qubit_map.pop(v, None)
        elif v_t in [VertexType.Z, VertexType.X]:
            if len(g.neighbors(v))==2 and v_phase==0:
                remove_node(g,v)
                if v in extracted_nodes:
                    extracted_nodes.remove(v)
                    qubit_map.pop(v, None)
    return extracted_nodes, qubit_map

def clean_frontier_single(g,frontier,extracted_nodes,qubit_map):
    DID = False
    for v in list(frontier):
        if v not in g.vertices():
            frontier.remove(v)
            continue
        if len(g.neighbors(v))==2:
            frontier.remove(v)
            extracted_nodes.update([v])
            for w in g.neighbors(v):
                if w not in extracted_nodes and w not in frontier and w not in g.inputs():
                    frontier.append(w)
                    qubit_map[w] = qubit_map[v]
                    DID = True
            continue
    for v in frontier:
        extracted_nbrs = [o for o in g.neighbors(v) if o in extracted_nodes]
        while len(extracted_nbrs) > 1:
            w = unfuse(g,v, new_node_phase=g.phase(v), new_node_neighbors=extracted_nbrs[:2])
            extracted_nodes.update([w])
            qubit_map[w] = qubit_map[v]
            extracted_nbrs = [o for o in g.neighbors(v) if o in extracted_nodes]
        b=extracted_nbrs[0]
        e = g.edge(v, b)
        
        if g.edge_type(e) == EdgeType.HADAMARD:
            h = convert_edge_H2simp(g,v,b)
            extracted_nodes.update([h])
            qubit_map[h] = qubit_map[v]
            b=[o for o in g.neighbors(v) if o in extracted_nodes][0]
            e = g.edge(v, b)
            DID = True

        phases = g.phases()
        if phases[v]:
            b=[o for o in g.neighbors(v) if o in extracted_nodes][0]
            w = unfuse(g,v, new_node_phase=g.phase(v), new_node_neighbors=[b])
            extracted_nodes.update([w])
            qubit_map[w] = qubit_map[v]
            DID = True
    return DID

def clean_frontier_two(g,frontier,extracted_nodes,qubit_map):
    DID = False
    for v in frontier:
        for w in list(g.neighbors(v)):
            if w in frontier:
                v0 = [o for o in g.neighbors(v) if o in extracted_nodes][0]
                w0 = [o for o in g.neighbors(w) if o in extracted_nodes][0]
                v1 = unfuse(g,v,new_node_phase=g.phase(v), new_node_neighbors=[v0,w])
                qubit_map[v1] = qubit_map[v]
                w1 = unfuse(g,w,new_node_phase=g.phase(w), new_node_neighbors=[w0,v1])
                qubit_map[w1] = qubit_map[w]
                extracted_nodes.update([v1,w1])
                DID = True
    return DID

def neighbors_of_frontier(g, frontier,extracted_nodes):
    # print("Getting neighbors of frontier, frontier:", frontier)
    neighbor_set = set()
    # Iterate over a snapshot to avoid skipping due to in-loop removals
    for v in list(frontier):
        if v not in g.vertices():
            frontier.remove(v)
            continue
        v_t = g.type(v)
        d = [w for w in g.neighbors(v) if w not in extracted_nodes]
        d_check = [w for w in d]
        while d_check:
            n = d_check.pop()
            if n not in g.vertices():
                d.remove(n)
                continue
            n_t = g.type(n)
            e = (v, n)
            et = g.edge_type(e)
            if n_t == VertexType.H_BOX:
                n_neighbors = [o for o in g.neighbors(n) if (o not in (extracted_nodes))]
                remove_hadamard(g,n)
                d.remove(n)
                d.extend(n_neighbors)
                d_check.extend(n_neighbors)
                continue
            if n_t == VertexType.BOUNDARY:
                if len(g.neighbors(v))==2:
                    frontier.remove(v)
                    extracted_nodes.update([v])
                    d.remove(n)
                    continue
                et = g.edge_type((v,n))
                if et == EdgeType.HADAMARD:
                    w = add_node(g, v, n, ty = v_t)
                elif et == EdgeType.SIMPLE:
                    w = convert_edge_simp2H(g,v,n,ty=v_t)
                d.remove(n)
                d.append(w)
                d_check.append(w)
                continue
            if n_t == v_t and et == EdgeType.SIMPLE or n_t != v_t and et == EdgeType.HADAMARD:
                if et == EdgeType.HADAMARD:
                    color_change(g,n)
                n_neighbors = [o for o in g.neighbors(n) if (o not in (extracted_nodes))]
                fuse_nodes(g,v,n)

                d.remove(n)
                d.extend(n_neighbors)
                d_check.extend(n_neighbors)
        neighbor_set.update(d)
    return neighbor_set,frontier


def apply_pivot(g,frontier,neighbor_set,extracted_nodes):
    frontier_types = list(g.type(v) for v in frontier)
    neighbor_types = list(g.type(v) for v in neighbor_set)
    if VertexType.H_BOX in frontier_types or VertexType.H_BOX in neighbor_types:
        raise ValueError("Hadamard node in frontier or neighbors, frontier " + str(frontier) + " with types " + str(frontier_types) + " and neighbors " + str(neighbor_set) + " with types " + str(neighbor_types))
    for v in frontier:
        vt = g.type(v)
        nbrs = [o for o in g.neighbors(v) if o in neighbor_set]
        for n in nbrs:
            nt = g.type(n)
            et = g.edge_type((v,n))
            if (vt == nt and et == EdgeType.SIMPLE) or (vt != nt and et == EdgeType.HADAMARD):
                raise ValueError("Invalid edge between frontier and neighbor, frontier " + str(frontier) + " with types " + str(frontier_types) + " and neighbors " + str(neighbor_set) + " with types " + str(neighbor_types) + " and edge type " + str(et))

    neighbors = list(neighbor_set)
    from pyzx.extract import bi_adj
    m = bi_adj(g, neighbors, list(frontier))
    if all(sum(row) != 1 for row in m.data):  # No easy vertex
        best_frontier_idx, best_neighbor_idx = greedy_pivot_selection(m)
        f = frontier[best_frontier_idx]
        n = neighbors[best_neighbor_idx]
        f_nb = [o for o in list(g.neighbors(f)) if o in extracted_nodes][0]
        out_neighbor = [o for o in g.neighbors(n) if o not in (frontier+neighbors)]
        n_nb = out_neighbor[0] if len(out_neighbor)>0 else None
        if g.phase(n)!=0:
            out_neighbor = [o for o in g.neighbors(n) if o not in (frontier+neighbors)]
            if len(out_neighbor)>0:
                out_neighbor_inputs = [o for o in out_neighbor if o in g.inputs()]
                n_nb = out_neighbor_inputs[0] if len(out_neighbor_inputs)>0 else out_neighbor[0]
                selected_nodes = [n_nb]
            else:
                selected_nodes = []
            n_nb = unfuse(g,n, new_node_phase=g.phase(n), new_node_neighbors=selected_nodes)
        if n_nb==None:
            n_nb = unfuse(g,n, new_node_phase=g.phase(n), new_node_neighbors=[])

        pivot_composation(g,f,n,f_nb,n_nb)

def greedy_pivot_selection(m):
    import numpy as np
    arr = np.array(m.data, dtype=int)
    row_sums = arr.sum(axis=1)
    col_sums = arr.sum(axis=0)

    best_frontier, best_neighbor, best_val = -1, -1, -1
    for i_idx in range(arr.shape[0]):
        for j_idx in range(arr.shape[1]):
            val = row_sums[i_idx] + col_sums[j_idx]
            if (val > best_val) and (arr[i_idx, j_idx] == 1):
                best_val = val
                best_frontier, best_neighbor = i_idx, j_idx
    return best_frontier, best_neighbor

def pre_lcomp(g,u,u_b):
    ''' Ensure type of u is Z, all neighbors of u except u_b are Z type, and all edges between u and its neighbors except u_b are Hadamard.'''
    u_neighbors = list(g.neighbors(u))
    u_neighbors.remove(u_b)
    while True:
        h_neighbors = [n for n in u_neighbors if g.type(n) == VertexType.H_BOX]
        if not h_neighbors:
            break
        for n in h_neighbors:
            remove_hadamard(g, n)
        u_neighbors = list(g.neighbors(u))
        u_neighbors.remove(u_b)    
    for o in u_neighbors:
        if g.type(o) == VertexType.X:
            color_change(g,o)
        if g.edge_type((u,o)) == EdgeType.SIMPLE:
            convert_edge_simp2H(g,u,o,ty=VertexType.Z)
        u_neighbors = list(g.neighbors(u))
        u_neighbors.remove(u_b) 
    for o in u_neighbors:
        if g.type(o) == VertexType.BOUNDARY:
            new_o = add_node(g,u,o,ty=VertexType.Z)
            if g.edge_type((u,new_o)) == EdgeType.SIMPLE:
                convert_edge_simp2H(g,u,new_o,ty=VertexType.Z)
    return u_b

def pivot_composation(g,u,v,u_b,v_b):
    """pivot can be decomposed into three lcomp"""
    if g.type(u) == VertexType.X:
        color_change(g,u)
    if g.type(v) == VertexType.X:
        color_change(g,v)
    if g.type(u) != VertexType.Z or g.type(v) != VertexType.Z or g.edge_type((u,v)) != EdgeType.HADAMARD:
        raise ValueError("u and v should be Z type with a Hadamard edge, but for now u type is " + str(g.type(u)) + " and v type is " + str(g.type(v)) + " and edge type is " + str(g.edge_type((u,v))))
    # first lcomp on u
    if g.phase(u) != 0:
        new_ub = unfuse(g,u, new_node_phase=g.phase(u), new_node_neighbors=[u_b])
        u_b = new_ub
    u_b =pre_lcomp(g,u,u_b)
    u_1 = lcomp(g,u,u_b)

    # second lcomp on v
    v_1 = unfuse(g,v, new_node_phase=g.phase(v), new_node_neighbors=[v_b])
    v_1 = pre_lcomp(g,v,v_1)
    v_2 = lcomp(g,v,v_1)

    # third lcomp on u
    u_2 = unfuse(g,u, new_node_phase=g.phase(u), new_node_neighbors=[u_1])
    u_2 = pre_lcomp(g,u,u_2)
    u_3 = lcomp(g,u,u_2)

    # fuse to hadamard
    u_21,u_22 = fuse_to_hadamard(g,u_2)
    v_21,v_22 = fuse_to_hadamard(g,v_2)
    # fuse neighbors with same color
    if u_21 in g.neighbors(u_1):
        fuse_e1 = (u_1, u_21)
        fuse_e2 = (u_3, u_22)
    else:
        fuse_e1 = (u_1, u_22)
        fuse_e2 = (u_3, u_21)
    if v_22 in g.neighbors(v_1):
        fuse_e3 = (v_1, v_22)
        fuse_e4 = (v, v_21)
    else:
        fuse_e3 = (v_1, v_21)
        fuse_e4 = (v, v_22)
    fuse_nodes(g, fuse_e1[0], fuse_e1[1])
    fuse_nodes(g, fuse_e2[0], fuse_e2[1])
    fuse_nodes(g, fuse_e3[0], fuse_e3[1])
    fuse_nodes(g, fuse_e4[0], fuse_e4[1])

    color_change(g,u_1)
    pi_commute(g,u)
    if g.phase(u_3) == 0:
        remove_node(g,u_3)
    fuse_nodes(g,u,u_1)
    pi_commute(g,v)
    if g.phase(v_1) == 0:
        remove_node(g,v_1)

    if len(g.neighbors(u_b)) == 1 and g.type(u_b) in (VertexType.Z, VertexType.X) and g.phase(u_b) in (0,1):
        # print(f"u_b{u_b} only have one neighbor, try to remove it")
        u_b_ty = g.type(u_b)
        nb = list(g.neighbors(u_b))[0]
        nb_ty = g.type(nb)
        et = g.edge_type((u_b,nb))
        if u_b_ty == nb_ty and et == EdgeType.HADAMARD or u_b_ty != nb_ty and et == EdgeType.SIMPLE:
            copy(g,u_b)
        elif u_b_ty == nb_ty and et == EdgeType.SIMPLE:
            fuse_nodes(g, u_b, nb)

    if len(g.neighbors(v_b)) == 1 and g.type(v_b) in (VertexType.Z, VertexType.X) and g.phase(v_b) in (0,1):
        v_b_ty = g.type(v_b)
        nb = list(g.neighbors(v_b))[0]
        nb_ty = g.type(nb)
        et = g.edge_type((v_b,nb))
        if v_b_ty == nb_ty and et == EdgeType.HADAMARD or v_b_ty != nb_ty and et == EdgeType.SIMPLE:
            copy(g,v_b)
        elif v_b_ty == nb_ty and et == EdgeType.SIMPLE:
            fuse_nodes(g, v_b, nb)



