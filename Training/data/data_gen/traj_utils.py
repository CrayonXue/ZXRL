'''
This module contains utility functions for transforming classical algorithms into trajectories of ZX graph transformations, specifically for the purpose of pre-training expert policies to optimize quantum circuits and extract graphs to circuits. 
'''

from pyzx.utils import EdgeType, VertexType
from pyzx.graph.base import VT
from pyzx.extract import bi_adj
from typing import List, Set, Dict, Any
import torch 
import numpy as np
from Training.zxenv.own_constants import (N_NODE_ACTIONS, SELECT_NODE_START, REMOVE_NODE_START,REMOVE_HADAMARD_START, COLOR_CHANGE_START, PI_COMMUTE_START, COPY_START,   SPLIT_H_START, UNFUSE_START, FUSE_2_H_START, CHANGE_S_COLOR_START)
from Training.zxenv.own_constants import ( FUSE_START, CONVERT_H2SIMP_START,  ADD_NODE_START, CONVERT_SIMP2H_START, BIALGEBRA_START, LCOMP_START,N_EDGE_ACTIONS)
from fractions import Fraction
from collections import Counter
from dataclasses import dataclass
from Training.zxenv.env_configs import ZXEnvConfig

@dataclass
class StepState:
    frontier: List[int]
    extracted_nodes: Set[Any]
    qubit_map: Dict[Any, int]
    neighbor_set: Set[Any]
    gadgets: Dict[Any, Any]
    data: Any
    mask: Any
    all_steps: Any

def get_action_idx(name, N, node_pos=None, edge_pos = None,ty_idx=None,phase_idx=None, selected = 0):
    action=None
    # ---------------node action----------------
    if name == "select_node":
        action = node_pos*N_NODE_ACTIONS + SELECT_NODE_START + (1 if selected else 0)
    elif name == "remove_node":
        action = node_pos*N_NODE_ACTIONS + REMOVE_NODE_START
    elif name == "remove_hadamard":
        action = node_pos*N_NODE_ACTIONS + REMOVE_HADAMARD_START
    elif name == "color_change":
        action = node_pos*N_NODE_ACTIONS + COLOR_CHANGE_START
    elif name == "pi_commute":
        action = node_pos*N_NODE_ACTIONS + PI_COMMUTE_START
    elif name == "copy":
        action = node_pos*N_NODE_ACTIONS + COPY_START
    elif name == "split_hadamard":
        action = node_pos*N_NODE_ACTIONS + ty_idx + SPLIT_H_START
    elif name == "fuse_2_h":
        action = node_pos*N_NODE_ACTIONS  + FUSE_2_H_START
    elif name == "change_s_color":
        action = node_pos*N_NODE_ACTIONS + CHANGE_S_COLOR_START
    elif name == "unfuse":
        action = node_pos*N_NODE_ACTIONS +  phase_idx + UNFUSE_START

    # --------------edge action----------------
    elif name == "fuse":
        action = (N+1)*N_NODE_ACTIONS + edge_pos*N_EDGE_ACTIONS + FUSE_START
    elif name == "convert_H2simple":
        action = (N+1)*N_NODE_ACTIONS + edge_pos*N_EDGE_ACTIONS + CONVERT_H2SIMP_START
    elif name == "add_node":
        action = (N+1)*N_NODE_ACTIONS + edge_pos*N_EDGE_ACTIONS + ty_idx + ADD_NODE_START
    elif name == "convert_simp2H":
        action = (N+1)*N_NODE_ACTIONS + edge_pos*N_EDGE_ACTIONS + ty_idx + CONVERT_SIMP2H_START
    elif name == "bialgebra":
        action = (N+1)*N_NODE_ACTIONS + edge_pos*N_EDGE_ACTIONS + BIALGEBRA_START
    elif name == "lcomp":
        action = (N+1)*N_NODE_ACTIONS + edge_pos*N_EDGE_ACTIONS + LCOMP_START 
    else:
        raise ValueError(f"Unknown action name: {name}")
    
    return action



def do_action(env, action_idx,state: StepState, mute=True):
    if not mute:
        action_info = env.decode_action(action_idx)
        print(f"Performing action: {action_info}")

    if isinstance(state.mask, torch.Tensor):
        mask_np = state.mask.cpu().numpy().astype(np.int8)
    else:
        mask_np = np.asarray(state.mask, dtype=np.int8)

    if action_idx<0 or action_idx>=mask_np.size or mask_np[action_idx]==0:
        raise ValueError(f"Invalid action index: {action_idx}, N = {env.n_spiders}, E = {env.n_edges}, mask size = {mask_np.size}")
    new_data, new_mask, _, _, _ = env.step(action_idx)
    state.all_steps.append(
        {
            "data": state.data,
            "mask": mask_np,
            "action": action_idx
        })
    state.data = new_data
    state.mask = new_mask

def remove_HBox(env, state: StepState):
    for v in env._verts:
        if env.graph.type(v) == VertexType.H_BOX:
            node_pos = env._id2pos[v]
            action = get_action_idx("remove_hadamard",N = env.n_spiders,node_pos=node_pos)
            do_action(env, action,state)


def unfuse_composition(env, node_pos, selected_nodes:list, phase_idx, state: StepState):
    v = env._pos2id[node_pos]
    for o in env._nbrs[v]:
        if (env.selected_nodes[o]==0 and (o not in selected_nodes)) or (env.selected_nodes[o]==1 and (o in selected_nodes)):
            continue
        elif env.selected_nodes[o]==1 and (o not in selected_nodes):
            action = get_action_idx("select_node",N = env.n_spiders,node_pos = env._id2pos[o],selected=0)
            do_action(env, action,state)
        elif env.selected_nodes[o]==0 and (o in selected_nodes):
            action = get_action_idx("select_node",N = env.n_spiders,node_pos = env._id2pos[o],selected=1)
            do_action(env, action,state)              

    action = get_action_idx("unfuse",N = env.n_spiders,node_pos=env._id2pos[v],phase_idx=phase_idx)
    do_action(env, action,state)

def pre_lcomp(env,u,u_b,state: StepState):
    num_neighbors = len(env._nbrs[u])
    nbrs = list(env._nbrs[u])
    for i in range(num_neighbors):
        o = nbrs[i]
        if o == u_b: continue
        if env.graph.type(o) == VertexType.X:
            action = get_action_idx("color_change",N = env.n_spiders,node_pos=env._id2pos[o])
            do_action(env, action,state)
        elif env.graph.type(o) != VertexType.Z:
            action = get_action_idx("add_node",N = env.n_spiders,edge_pos = env._edge_pos[(u,o)],ty_idx=0)
            do_action(env, action,state)
            if o in state.extracted_nodes:
                state.extracted_nodes.add(env.new_nodes[0])
        if env.graph.edge_type((u,o)) == EdgeType.SIMPLE:
            action = get_action_idx("convert_simp2H",N = env.n_spiders,edge_pos = env._edge_pos[(u,o)],ty_idx=0)
            do_action(env, action,state)
    num_neighbors = len(env._nbrs[u])
    nbrs = list(env._nbrs[u])
    for i in range(num_neighbors):
        o = nbrs[i]
        if o == u_b: continue
        if o not in env.graph.vertices():
            continue
        for j in range(i+1, num_neighbors):
            p = nbrs[j]
            if p == u_b: continue
            if p in env._nbrs[o]:
                if env.graph.edge_type((o,p)) == EdgeType.SIMPLE:
                    action = get_action_idx("fuse",N = env.n_spiders, edge_pos = env._edge_pos[(o,p)])
                    do_action(env, action,state)

def pivot_composition(env,u,v,u_b,v_b,state: StepState):
    # """pivot can be decomposed into three lcomp"""
    if env.graph.type(u) == VertexType.X:
        action = get_action_idx("color_change",N = env.n_spiders,node_pos=env._id2pos[u])
        do_action(env, action,state)
    if env.graph.type(v) == VertexType.X:
        action = get_action_idx("color_change",N = env.n_spiders,node_pos=env._id2pos[v])
        do_action(env, action,state)
    # first lcomp on u
    e1 = (u,u_b)
    pre_lcomp(env,u,u_b,state)
    if u not in env.graph.neighbors(v):
        return 
    action = get_action_idx("lcomp", N = env.n_spiders, edge_pos = env._edge_pos[e1])
    do_action(env, action,state)
    u_1 = env.new_nodes[0]
    # second lcomp on v

    unfuse_composition(env, node_pos=env._id2pos[v], selected_nodes=[v_b], phase_idx=1, state=state)
    v_1 = env.new_nodes[0]
    e2 = (v,v_1)
    pre_lcomp(env,v,v_1,state=state)
    if u not in env.graph.neighbors(v):
        return 
    action = get_action_idx("lcomp", N = env.n_spiders, edge_pos = env._edge_pos[e2])
    do_action(env, action,state)
    v_2 = env.new_nodes[0]
    # third lcomp on u
    unfuse_composition(env, node_pos=env._id2pos[u], selected_nodes=[u_1], phase_idx=1, state=state)
    u_2 = env.new_nodes[0]
    e1 = (u,u_2)
    pre_lcomp(env,u,u_2,state=state)
    action = get_action_idx("lcomp", N = env.n_spiders, edge_pos = env._edge_pos[e1])
    do_action(env, action,state)
    u_3 = env.new_nodes[0]
 
    # fuse to hadamard
    action = get_action_idx("fuse_2_h",N = env.n_spiders,node_pos=env._id2pos[u_2])
    do_action(env, action,state)
    u_21 = env.new_nodes[0]
    u_22 = env.new_nodes[1]
    action = get_action_idx("fuse_2_h",N = env.n_spiders,node_pos=env._id2pos[v_2])
    do_action(env, action,state)
    v_21 = env.new_nodes[0]
    v_22 = env.new_nodes[1]
    # fuse neighbors with same color
    if u_21 in env.graph.neighbors(u_1):
        fuse_e1 = (u_1, u_21)
        fuse_e2 = (u_3, u_22)
    else:
        fuse_e1 = (u_1, u_22)
        fuse_e2 = (u_3, u_21)
    if v_22 in env.graph.neighbors(v_1):
        fuse_e3 = (v_1, v_22)
        fuse_e4 = (v, v_21)
    else:
        fuse_e3 = (v_1, v_21)
        fuse_e4 = (v, v_22)
    action = get_action_idx("fuse",N = env.n_spiders, edge_pos = env._edge_pos[fuse_e1])
    do_action(env, action,state)
    action = get_action_idx("fuse",N = env.n_spiders, edge_pos = env._edge_pos[fuse_e2])
    do_action(env, action,state)
    action = get_action_idx("fuse",N = env.n_spiders, edge_pos = env._edge_pos[fuse_e3])
    do_action(env, action,state)
    action = get_action_idx("fuse",N = env.n_spiders, edge_pos = env._edge_pos[fuse_e4])
    do_action(env, action,state)

    action = get_action_idx("color_change",N = env.n_spiders,node_pos=env._id2pos[u_1])
    do_action(env, action,state)
    action = get_action_idx("pi_commute",N = env.n_spiders,node_pos=env._id2pos[u])
    do_action(env, action,state)
    action = get_action_idx("remove_node",N = env.n_spiders,node_pos=env._id2pos[u_3])
    do_action(env, action,state)
    action = get_action_idx("fuse", N = env.n_spiders, edge_pos = env._edge_pos[(u,u_1)])
    do_action(env, action,state)

    action = get_action_idx("pi_commute",N = env.n_spiders,node_pos=env._id2pos[v])
    do_action(env, action,state)
    action = get_action_idx("remove_node",N = env.n_spiders,node_pos=env._id2pos[v_1])
    do_action(env, action,state)


    if len(env._nbrs[u_b]) == 1 and env.graph.type(u_b) in (VertexType.Z, VertexType.X) and env.graph.phase(u_b) in (0,1):
        u_b_ty = env.graph.type(u_b)
        nb = list(env.graph.neighbors(u_b))[0]
        nb_ty = env.graph.type(nb)
        et = env.graph.edge_type((u_b,nb))
        if u_b_ty == nb_ty and et == EdgeType.HADAMARD or u_b_ty != nb_ty and et == EdgeType.SIMPLE:
            action = get_action_idx("copy",N = env.n_spiders,node_pos=env._id2pos[u_b])
            do_action(env, action,state)
        elif u_b_ty == nb_ty and et == EdgeType.SIMPLE:
            action = get_action_idx("fuse",N = env.n_spiders, edge_pos = env._edge_pos[(u_b,nb)])
            do_action(env, action,state)
    if len(env._nbrs[v_b]) == 1 and env.graph.type(v_b) in (VertexType.Z, VertexType.X) and env.graph.phase(v_b) in (0,1):
        v_b_ty = env.graph.type(v_b)
        nb = list(env.graph.neighbors(v_b))[0]
        nb_ty = env.graph.type(nb)
        et = env.graph.edge_type((v_b,nb))
        if v_b_ty == nb_ty and et == EdgeType.HADAMARD or v_b_ty != nb_ty and et == EdgeType.SIMPLE:
            action = get_action_idx("copy",N = env.n_spiders,node_pos=env._id2pos[v_b])
            do_action(env, action,state)
        elif v_b_ty == nb_ty and et == EdgeType.SIMPLE:
            action = get_action_idx("fuse",N = env.n_spiders, edge_pos = env._edge_pos[(v_b,nb)])
            do_action(env, action,state)


def get_gadgets(env,state: StepState):
    state.gadgets = {}
    for v in env._verts:
        if env.graph.vertex_degree(v) == 1 and v not in env.inputs and v not in env.outputs:
            n = list(env.graph.neighbors(v))[0]
            v_t = env.graph.type(v)
            n_t = env.graph.type(n)
            e = (v, n)
            et = env.graph.edge_type(e)
            
            while n_t == VertexType.H_BOX:
                action = get_action_idx("remove_hadamard",N = env.n_spiders, node_pos=env._id2pos[n])
                do_action(env, action,state)
                n = list(env.graph.neighbors(v))[0]
                v_t = env.graph.type(v)
                n_t = env.graph.type(n)
                e = (v, n)
                et = env.graph.edge_type(e)
            if et == EdgeType.SIMPLE:
                if n_t != v_t:
                    (a,b) = (n,v) if n_t == VertexType.Z else (v,n)
                
                    action = get_action_idx("color_change",N = env.n_spiders,node_pos=env._id2pos[b])
                    do_action(env, action,state)
                    state.gadgets[n] = v
                
            elif et == EdgeType.HADAMARD:
                if v_t == n_t:
                    if v_t == VertexType.X:
                        action = get_action_idx("color_change",N = env.n_spiders,node_pos=env._id2pos[n])
                        do_action(env, action,state)
                        action = get_action_idx("color_change",N = env.n_spiders,node_pos=env._id2pos[v])
                        do_action(env, action,state)
                    state.gadgets[n] = v


def clean_frontier_single(env,state: StepState):
    g = env.graph
    DID = False
    for v in list(state.frontier):
        if len(env._nbrs[v])==2:
            state.frontier.remove(v)
            state.extracted_nodes.update([v])
            for w in env._nbrs[v]:
                if w not in state.extracted_nodes and w not in state.frontier and w not in g.inputs():
                    state.frontier.append(w)
                    state.qubit_map[w] = state.qubit_map[v]
                    DID = True
            continue
    for v in state.frontier:
        extracted_nbrs = [o for o in env._nbrs[v] if o in state.extracted_nodes]
        while len(extracted_nbrs) > 1:
            node_pos = env._id2pos[v]
            selected_nodes=extracted_nbrs[:2]
            phase_idx = 1
            unfuse_composition(env, node_pos, selected_nodes=selected_nodes, phase_idx=phase_idx, state=state)
            w = env.new_nodes[0]
            state.extracted_nodes.update([w])
            state.qubit_map[w] = state.qubit_map[v]
            extracted_nbrs = [o for o in env._nbrs[v] if o in state.extracted_nodes]
        b=extracted_nbrs[0]
        e = g.edge(v, b)
        
        if g.edge_type(e) == EdgeType.HADAMARD:
            # node_pos = env._id2pos[v]
            # nb_idx = env._nbrs[v].index(b)
            edge_pos = env._edge_pos[e]
            action = get_action_idx("convert_H2simple",N = env.n_spiders,edge_pos=edge_pos)
            # env.step(action)
            do_action(env, action,state)
            h = env.new_nodes[0]
            state.extracted_nodes.update([h])
            state.qubit_map[h] = state.qubit_map[v]
            b=[o for o in env._nbrs[v] if o in state.extracted_nodes][0]
            e = g.edge(v, b)
            DID = True

        phases = g.phases()
        if phases[v]:
            node_pos = env._id2pos[v]
            b=[o for o in env._nbrs[v] if o in state.extracted_nodes][0]
            selected_nodes = [b]
            phase_idx = 1
            unfuse_composition(env,node_pos=node_pos, selected_nodes=selected_nodes, phase_idx=phase_idx, state=state)
            w = env.new_nodes[0]
            state.extracted_nodes.update([w])
            state.qubit_map[w] = state.qubit_map[v]
            DID = True
    return DID


def clean_frontier_two(env,state: StepState):
    DID = False
    for v in state.frontier:
        for w in list(env._nbrs[v]):
            if w in state.frontier:
                v0 = [o for o in env._nbrs[v] if o in state.extracted_nodes][0]
                w0 = [o for o in env._nbrs[w] if o in state.extracted_nodes][0]
                node_pos = env._id2pos[v]
                phase_idx = 1
                selected_nodes = [v0, w]
                unfuse_composition(env, node_pos=node_pos, selected_nodes=selected_nodes, phase_idx=phase_idx, state=state)
                v1 = env.new_nodes[0]
                env.graph.set_row(v1, -1+env.graph.row([o for o in env._nbrs[v1] if o in state.extracted_nodes][0]))
                state.qubit_map[v1] = state.qubit_map[v]
                node_pos = env._id2pos[w]
                phase_idx=1
                selected_nodes = [w0,v1]
                unfuse_composition(env, node_pos=node_pos, selected_nodes=selected_nodes, phase_idx=phase_idx, state=state)
                w1 = env.new_nodes[0]
                state.qubit_map[w1] = state.qubit_map[w]
                state.extracted_nodes.update([v1,w1])
                DID = True
    return DID

def clean_frontier(env,state: StepState):
    DID = True 
    while DID:
        did_single = clean_frontier_single(env,state)
        did_two = clean_frontier_two(env,state)
        DID = did_single or did_two    

def neighbors_of_frontier(env, state: StepState):
    state.neighbor_set = set()
    # Iterate over a snapshot to avoid skipping due to in-loop removals
    for v in list(state.frontier):
        v_t = env.graph.type(v)
        d = [w for w in env._nbrs[v] if w not in state.extracted_nodes]
        for n in d:
            n_t = env.graph.type(n)
            e = (v, n)
            et = env.graph.edge_type(e)
            if n_t == v_t and et == EdgeType.SIMPLE:
                n_neighbors = [o for o in env._nbrs[n] if o not in (state.extracted_nodes)]
                edge_pos = env._edge_pos[e]
                action = get_action_idx("fuse",N = env.n_spiders,edge_pos=edge_pos)
                do_action(env, action, state)
                d.remove(n)
                d.extend(n_neighbors)
            if n_t != v_t and n_t in (VertexType.Z, VertexType.X) and et == EdgeType.HADAMARD:
                # change color of n first
                action = get_action_idx("color_change",N = env.n_spiders,node_pos=env._id2pos[n])
                do_action(env, action, state)
                # then convert simple to H by adding a same type node
                ty = 0 if v_t == VertexType.Z else 1
                action = get_action_idx("convert_simp2H",N = env.n_spiders,edge_pos=env._edge_pos[(v,n)],ty_idx=ty)
                do_action(env, action, state)
                new_n = env.new_nodes[0]
                d.remove(n)
                d.append(new_n)
        if any(w in env.inputs for w in d):
            if len(d)==1:
                state.frontier.remove(v)
                state.extracted_nodes.update([v])
                continue
            b = [w for w in d if w in env.inputs][0]
            e = (v, b)
            et = env.graph.edge_type(e)
            if et == EdgeType.HADAMARD:
                ty_idx = 0
                edge_pos = env._edge_pos[e]
                action = get_action_idx("add_node",N=env.n_spiders,edge_pos=edge_pos,ty_idx=ty_idx)
                do_action(env, action, state)
                w = env.new_nodes[0]
  
            elif et == EdgeType.SIMPLE:
                ty_idx = 0
                e = (v, b)
                edge_pos = env._edge_pos[e]
                action = get_action_idx("convert_simp2H",N=env.n_spiders,edge_pos=edge_pos,ty_idx=ty_idx)
                do_action(env, action, state)
                w = env.new_nodes[0]

            d.remove(b)
            d.append(w)

        state.neighbor_set.update(d)

def try_clean_and_get_neighbors(env,state: StepState):
    DID = True
    neighbors_of_frontier(env, state)

    while (state.neighbor_set & set(state.frontier) != set()) or DID:
        did_single = clean_frontier_single(env, state)
        did_two = clean_frontier_two(env, state)
        did_two = clean_frontier_two(env,state)
        DID = did_single or did_two
        neighbors_of_frontier(env, state)


def remove_gadget(env,state: StepState):
    removed_gadget = False
    for w in state.neighbor_set:
        if w not in state.gadgets: continue
        for v in env._nbrs[w]:
            if v in state.frontier:
                unfuse_composition(env, node_pos = env._id2pos[w], selected_nodes = [], phase_idx = 1, state=state)
                w_b = env.new_nodes[0]
                v_b = [o for o in env._nbrs[v] if o in state.extracted_nodes][0]
                pivot_composition(env,w,v,w_b,v_b,state=state)

                del state.gadgets[w]
                removed_gadget = True
                _ = clean_frontier_single(env, state)
                _ = clean_frontier_two(env,state)
                break
    return removed_gadget

def apply_pivot(env,state: StepState):
    neighbors = list(state.neighbor_set)
    m = bi_adj(env.graph, neighbors, list(state.frontier))
    if all(sum(row) != 1 for row in m.data):  # No easy vertex
        best_frontier_idx, best_neighbor_idx = greedy_pivot_selection(m)
        f = state.frontier[best_frontier_idx]
        n = neighbors[best_neighbor_idx]
        f_nb = [o for o in env._nbrs[f] if o in state.extracted_nodes][0]
        out_neighbor = [o for o in env._nbrs[n] if o not in (state.frontier+neighbors)]
        n_nb = out_neighbor[0] if len(out_neighbor)>0 else None
        if env.graph.phase(n)!=0:
            out_neighbor = [o for o in env._nbrs[n] if o not in (state.frontier+neighbors)]
            if len(out_neighbor)>0:
                out_neighbor_inputs = [o for o in out_neighbor if o in env.inputs]
                n_nb = out_neighbor_inputs[0] if len(out_neighbor_inputs)>0 else out_neighbor[0]
                selected_nodes = [n_nb]
            else:
                selected_nodes = []
            phase_idx=1
            unfuse_composition(env, node_pos=env._id2pos[n], selected_nodes=selected_nodes, phase_idx=phase_idx, state=state)
            n_nb = env.new_nodes[0]

        if n_nb==None:
            unfuse_composition(env, node_pos=env._id2pos[n], selected_nodes=[], phase_idx=1, state=state)
            n_nb = env.new_nodes[0]
        pivot_composition(env,f,n,f_nb,n_nb,state=state)


def clean_unused_nodes(env,state: StepState):
    left_nodes = list(set(env._verts)-set(state.frontier))
    for v in left_nodes:
        v_t = env.graph.type(v)
        v_phase = env.graph.phase(v)
        if v_t == VertexType.H_BOX:
            if v_phase != 0:
                raise ValueError(f"Illegal H-box {v} with non_zero phase {v_phase}")
            action = get_action_idx("remove_hadamard",N=env.n_spiders,node_pos=env._id2pos[v])
            do_action(env, action,state=state)
            if v in state.extracted_nodes:
                state.extracted_nodes.remove(v)
                state.qubit_map.pop(v, None)
        elif v_t in [VertexType.Z, VertexType.X]:
            if len(env._nbrs[v])==2 and v_phase==0:
                action = get_action_idx("remove_node",N=env.n_spiders,node_pos=env._id2pos[v])
                do_action(env, action,state=state)
                if v in state.extracted_nodes:
                    state.extracted_nodes.remove(v)
                    state.qubit_map.pop(v, None)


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

def h_simp(env, state: StepState):
    verts = env._verts
    for v in verts:
        if env.graph.type(v) == VertexType.H_BOX:
            action = get_action_idx("remove_hadamard",N=env.n_spiders,node_pos=env._id2pos[v])
            do_action(env, action,state=state)

def spider_simp(env, state: StepState):
    i = 0
    new_matches = True
    while new_matches:
        new_matches = False
        verts = list(env._verts)
        for v in verts:
            if v not in env._verts:
                continue
            ty = env.graph.type(v)
            if ty not in (VertexType.Z, VertexType.X):
                continue
            for n in env._nbrs[v]:
                if n not in env._verts:
                    continue
                n_ty = env.graph.type(n)
                et = env.graph.edge_type((v,n))
                if ty==n_ty and et == EdgeType.SIMPLE:
                    edge_pos = env._edge_pos[(v,n)]
                    action_idx = get_action_idx("fuse",N=env.n_spiders,edge_pos=edge_pos)
                    do_action(env, action_idx,state=state)
                    i+=1
                    new_matches = True
                else:
                    continue
    return i

def to_gh(env, state: StepState):
    i = 0
    new_matches = True
    while new_matches:
        new_matches = False
        for v in env._verts:
            if env.graph.type(v) == VertexType.X:
                action = get_action_idx("color_change",N=env.n_spiders,node_pos=env._id2pos[v])
                do_action(env, action,state=state)
                i+=1
                new_matches = True
    return i

def id_simp(env, state: StepState):
    i=0
    new_matches = True
    while new_matches:
        new_matches = False
        verts = list(env._verts)
        for v in verts:
            if v not in env._verts:
                continue
            if env.graph.type(v) not in (VertexType.Z, VertexType.X):
                continue
            if len(env.graph.incident_edges(v)) != 2:
                continue
            if env.phases[v] != 0:
                continue

            action = get_action_idx("remove_node",N=env.n_spiders,node_pos=env._id2pos[v])
            do_action(env, action,state=state)
            i+=1
            new_matches = True
    return i

def pivot_simp(env, state: StepState):
    i = 0
    # new_matches = True
    # while new_matches:
    #     new_matches = False
    candidates_set = env.graph.edge_set()
    candidates = list(Counter(candidates_set).elements())
    while len(candidates) > 0:
        g = env.graph
        types = g.types()
        e = candidates.pop()
        if g.edge_type(e) != EdgeType.HADAMARD: continue
        v0, v1 = e

        if not (types[v0] == VertexType.Z and types[v1] == VertexType.Z): continue

        v0a = g.phase(v0)
        v1a = g.phase(v1)
        if not ((v0a in (0,1)) and (v1a in (0,1))): continue

        invalid_edge = False

        v0n = list(g.neighbors(v0))
        v0b: List[VT] = []
        for n in v0n:
            if len(list(g.edges(v0,n))) != 1:
                invalid_edge = True
                break
            et = g.edge_type(g.edge(v0,n))
            if types[n] == VertexType.Z and et == EdgeType.HADAMARD: pass
            elif types[n] == VertexType.BOUNDARY:
                v0b.append(n)
            else:
                invalid_edge = True
                break

        if invalid_edge: continue

        v1n = list(g.neighbors(v1))
        v1b: List[VT] = []
        for n in v1n:
            et = g.edge_type(g.edge(v1,n))
            if types[n] == VertexType.Z and et == EdgeType.HADAMARD: pass
            elif types[n] == VertexType.BOUNDARY: 
                v1b.append(n)
            else:
                invalid_edge = True
                break

        if invalid_edge: continue
        if len(v0b) + len(v1b) > 1: continue
        # if len(v0n) == 2 or len(v1n) == 2:
        #     continue

        nb0 = list(g.neighbors(v0))
        nb1 = list(g.neighbors(v1))
        nb0.remove(v1)
        nb1.remove(v0)
        if len(v0b) != 0: 
            nb0.remove(v0b[0])
        if len(v1b) != 0:
            nb1.remove(v1b[0])
        if all(n in nb1 for n in nb0) or all(n in nb0 for n in nb1):
            continue

        for vn in [v0n, v1n]:
            for v in vn:
                for c in g.incident_edges(v):
                    if c in candidates:
                        candidates.remove(c)
        
        if len(v0b) == 0:
            unfuse_composition(env, node_pos=env._id2pos[v0], selected_nodes=[], phase_idx=1, state=state)
            v0_b = env.new_nodes[0]
        else:
            v0_b = v0b[0]
        if len(v1b) == 0:
            unfuse_composition(env, node_pos=env._id2pos[v1], selected_nodes=[], phase_idx=1, state=state)
            v1_b = env.new_nodes[0]
        else:
            v1_b = v1b[0]
        if env.graph.phase(v0) != 0:
            unfuse_composition(env, node_pos=env._id2pos[v0], selected_nodes=[v0_b], phase_idx=1, state=state)
            v0_b = env.new_nodes[0]
        if env.graph.phase(v1) != 0:
            unfuse_composition(env, node_pos=env._id2pos[v1], selected_nodes=[v1_b], phase_idx=1, state=state)
            v1_b = env.new_nodes[0]     

        pivot_composition(env,v0,v1,v0_b,v1_b,state=state)
        i+=1
        break
    return i

def lcomp_simp(env, state: StepState):
    i=0
    new_matches = True
    while new_matches:
        new_matches = False
        candidates = env.graph.vertex_set()
        while len(candidates) > 0:
            types = env.graph.types()
            v = candidates.pop()
            vt = types[v]
            va = env.graph.phase(v)

            if vt != VertexType.Z: continue
            if not (va == Fraction(1,2) or va == Fraction(3,2)): continue
            env.graph.set_phase(v,Fraction(va))
            if not (
                all(env.graph.edge_type(e) == EdgeType.HADAMARD for e in env.graph.incident_edges(v))
                ): continue

            vn = list(env.graph.neighbors(v))
            if not all(types[n] == VertexType.Z for n in vn): continue

            for n in vn: candidates.discard(n)
            
            unfuse_composition(env, node_pos=env._id2pos[v], selected_nodes=[], phase_idx=1, state=state)
            o = env.new_nodes[0]
            e = (v,o)
            action = get_action_idx("lcomp",N=env.n_spiders,edge_pos=env._edge_pos[e])
            do_action(env, action,state=state)
            o1 = env.new_nodes[0]
            action = get_action_idx("change_s_color",N=env.n_spiders,node_pos=env._id2pos[o])
            do_action(env, action,state=state)
            eo = (o,o1)
            action = get_action_idx("fuse",N=env.n_spiders,edge_pos=env._edge_pos[eo])
            do_action(env, action,state=state)
            action = get_action_idx("copy",N=env.n_spiders,node_pos=env._id2pos[o])
            do_action(env, action,state=state)
            i+=1
            new_matches = True
    return i

def pivot_gadget_simp(env, state: StepState):
    i_=0
    new_matches = True
    while new_matches:
        new_matches = False
        g=env.graph
        candidates_set = g.edge_set()
        candidates = list(Counter(candidates_set).elements())
        while len(candidates) > 0:
            g = env.graph
            types = g.types()
            phases = g.phases()
            e = candidates.pop()
            v0, v1 = g.edge_st(e)

            if not (g.edge_type(e) == EdgeType.HADAMARD): continue
            if not (types[v0] == VertexType.Z and types[v1] == VertexType.Z): continue

            v0a = phases[v0]
            v1a = phases[v1]

            if v0a not in (0,1):
                if v1a in (0,1):
                    v0, v1 = v1, v0
                    v0a, v1a = v1a, v0a
                else: continue
            elif v1a in (0,1): continue
            # Now v0 has a Pauli phase and v1 has a non-Pauli phase

            v0n = list(g.neighbors(v0))
            v1n = list(g.neighbors(v1))
            if len(v1n) == 1: continue # It is a phase gadget
            bad_match = False
            discard_edges = []
            for i,l in enumerate((v0n, v1n)):
                for n in l:
                    if types[n] != VertexType.Z:
                        bad_match = True
                        break
                    ne = list(g.incident_edges(n))
                    if i==0 and len(ne) == 1 and not (e == ne[0]): # v0 is a phase gadget
                        bad_match = True
                        break
                    discard_edges.extend(ne)
                if bad_match: break
            if bad_match: continue

            if any(types[w]!=VertexType.Z for w in v0n): continue
            if any(types[w]!=VertexType.Z for w in v1n): continue
            # Both v0 and v1 are interior

            phase_idx = 1
            unfuse_composition(env, node_pos=env._id2pos[v1], selected_nodes=[], phase_idx=phase_idx, state=state)

            v = env.new_nodes[0]
            v1b = v
            unfuse_composition(env, node_pos=env._id2pos[v0], selected_nodes=[], phase_idx=1, state=state)
            v0_b = env.new_nodes[0]
            pivot_composition(env,v0,v1,v0_b,v1b,state=state)
           
            i_+=1
            new_matches = True
            for c in discard_edges:
                if c in candidates:
                    candidates.remove(c)
    return i_

def pivot_boundary_simp(env, state: StepState):
    i = 0
    new_matches = True
    while new_matches:
        new_matches = False
        g = env.graph
        candidates = g.vertex_set()
        consumed_vertices : Set[VT] = set()
        while len(candidates) > 0:
            g = env.graph
            types = g.types()
            phases = g.phases()
            v = candidates.pop()
            if types[v] != VertexType.Z or phases[v] not in (0,1) or g.is_ground(v):
                continue
            good_vert = True
            w = None
            bound = None
            for n in g.neighbors(v):
                if types[n] != VertexType.Z:
                    good_vert = False
                    break
                if len(g.neighbors(n)) == 1: # v is a phase gadget
                    good_vert = False
                    break
                if n in consumed_vertices:
                    good_vert = False
                    break
                if g.is_ground(n) in consumed_vertices:
                    good_vert = False
                    break
                boundaries: List[VT] = []
                wrong_match = False
                for b in g.neighbors(n):
                    if types[b] == VertexType.BOUNDARY:
                        boundaries.append(b)
                    elif types[b] != VertexType.Z:
                        wrong_match = True
                if len(boundaries) != 1 or wrong_match: # n is not on the boundary,
                    continue             # has too many boundaries or has neighbors of wrong type
                if phases[n] and hasattr(phases[n], 'denominator') and phases[n].denominator == 2:
                    w = n
                    bound = boundaries[0]
                if not w:
                    w = n
                    bound = boundaries[0]
            if not good_vert or w is None: continue

            unfuse_composition(env, node_pos=env._id2pos[w], selected_nodes=[], phase_idx=1, state=state)
            v1 = env.new_nodes[0]
            e = (v1, w)
            edge_pos = env._edge_pos[e]
            action = get_action_idx("convert_simp2H",N=env.n_spiders, edge_pos=edge_pos,ty_idx=0)
            do_action(env, action,state=state)
            v2 = env.new_nodes[0]

            for n in g.neighbors(v): consumed_vertices.add(n)
            for n in g.neighbors(w): consumed_vertices.add(n)
            assert bound is not None

            v_neighbors = list(g.neighbors(v))
            w_neighbors = list(g.neighbors(w))

            wb = bound
            unfuse_composition(env, node_pos=env._id2pos[v], selected_nodes=[], phase_idx=1, state=state)
            vb = env.new_nodes[0]
            pivot_composition(env,v,w,vb,wb,state=state)
 
            i+=1
            new_matches = True
            for n in v_neighbors: candidates.discard(n)
            for n in w_neighbors: candidates.discard(n)
    return i

def interior_clifford_simp(env,state: StepState):
    """Keeps doing the simplifications ``id_simp``, ``spider_simp``,
    ``pivot_simp`` and ``lcomp_simp`` until none of them can be applied anymore."""
    _ = spider_simp(env, state=state)
    _ = to_gh(env, state=state)
    i = 0
    while True:
        i1 = id_simp(env, state=state)
        i2 = spider_simp(env, state=state)
        i3 = pivot_simp(env, state=state)
        i4 = lcomp_simp(env, state=state)
        if i1+i2+i3+i4==0: break
        i += 1
    return i

def clifford_simp(env,state: StepState):
    """Keeps doing rounds of :func:`interior_clifford_simp` and
    :func:`pivot_boundary_simp` until they can't be applied anymore."""
    i = 0
    while True:
        i = interior_clifford_simp(env,state=state)
        i2 = pivot_boundary_simp(env,state=state)
        if i2 == 0:
            break
    return i

def full_reduce(env,state: StepState):
    h_simp(env,state=state)
    _ = interior_clifford_simp(env,state=state)
    _ = pivot_gadget_simp(env,state=state)

    while True:
        _ = clifford_simp(env,state)
        _ = interior_clifford_simp(env,state)
        i = pivot_gadget_simp(env,state)
        if i==0:
            break

def extract(
        env,
        state: StepState,
        max_iters=1000
        ):
    g = env.graph
    inputs = g.inputs()
    outputs = g.outputs()
    extracted_nodes = set(outputs)

    qubit_map: Dict[VT,int] = dict()
    frontier = []
    for i, o in enumerate(outputs):
        v = list(g.neighbors(o))[0]
        if v not in inputs:
            frontier.append(v)
            qubit_map[v] = i
    state.frontier = frontier
    state.extracted_nodes = extracted_nodes
    state.qubit_map = qubit_map

    it = 0
    # while not env.is_circuit_like() and it < max_iters:
    while it < max_iters:
        clean_frontier(env,state=state)
        try_clean_and_get_neighbors(env,state=state)
        if not state.frontier:
            break

        get_gadgets(env,state=state)
        removed_gadget = remove_gadget(env,state=state)
        if removed_gadget:
            continue   
        try_clean_and_get_neighbors(env,state=state)
        if not state.frontier:
            break
        apply_pivot(env,state=state)
        clean_unused_nodes(env,state=state)
        it += 1

    if env.is_circuit_like():
        return True
    else:
        return False


def remove_hangings(env,state: StepState):
    ''' Removes all removable hanging nodes (degree 1) from the graph.'''
    hanging_nodes = [v for v in env._verts if env.degrees[v] == 1 and v not in env.inputs and v not in env.outputs]
    removed = False
    for v in hanging_nodes:
        freshed_hanging_nodes = [u for u in env._verts if env.degrees[u] == 1 and u not in env.inputs and u not in env.outputs]
        if v not in freshed_hanging_nodes:
            continue
        n = list(env.graph.neighbors(v))[0]
        v_t = env.types[v]
        n_t = env.types[n]
        e = (v, n)
        et = env.graph.edge_type(e)
        while n_t == VertexType.H_BOX:
            action = get_action_idx("remove_hadamard",N=env.n_spiders,node_pos=env._id2pos[n])
            do_action(env, action,state=state)
            n = list(env.graph.neighbors(v))[0]
            v_t = env.types[v]
            n_t = env.types[n]
            e = (v, n)
            et = env.graph.edge_type(e)

        if et == EdgeType.SIMPLE:
            if n_t == v_t:
                action = get_action_idx("fuse",N=env.n_spiders,edge_pos=env._edge_pos[e])
                do_action(env, action,state=state)
                removed = True
            elif n_t != v_t:
                if env.phases[v] in (0,1):
                    action = get_action_idx("color_change",N=env.n_spiders,node_pos=env._id2pos[v])
                    do_action(env, action,state=state)
                    action = get_action_idx("copy",N = env.n_spiders,node_pos=env._id2pos[v])
                    do_action(env, action,state)                    
                    removed = True
                elif env.phases[v] in (Fraction(1,2), Fraction(3,2)):
                    action = get_action_idx("change_s_color",N=env.n_spiders,node_pos=env._id2pos[v])
                    do_action(env, action,state=state)
                    action = get_action_idx("fuse",N=env.n_spiders,edge_pos=env._edge_pos[(n,v)])
                    do_action(env, action,state=state)
                    removed = True
        elif et == EdgeType.HADAMARD:
            if v_t == n_t:
                if env.phases[v] in (0,1):
                    action = get_action_idx("color_change",N=env.n_spiders,node_pos=env._id2pos[v])
                    do_action(env, action,state=state)
                    action = get_action_idx("copy",N = env.n_spiders,node_pos=env._id2pos[v])
                    do_action(env, action,state)    
                    removed = True
                elif env.phases[v] in (Fraction(1,2), Fraction(3,2)):
                    action = get_action_idx("color_change",N=env.n_spiders,node_pos=env._id2pos[v])
                    do_action(env, action,state=state)
                    action = get_action_idx("change_s_color",N=env.n_spiders,node_pos=env._id2pos[v])
                    do_action(env, action,state=state)
                    action = get_action_idx("fuse",N=env.n_spiders,edge_pos=env._edge_pos[(n,v)])
                    do_action(env, action,state=state)
                    removed = True
            elif v_t != n_t:
                action = get_action_idx("color_change",N=env.n_spiders,node_pos=env._id2pos[v])
                do_action(env, action,state=state)
                action = get_action_idx("fuse",N=env.n_spiders,edge_pos=env._edge_pos[(n,v)])
                do_action(env, action,state=state)
                removed = True
    return removed

def extract_random(env, state, max_iterations=1000):
    removed = True
    while removed:
        removed = remove_hangings(env,state=state)
    return extract(env,state=state,max_iters=max_iterations)


