import Training.patch._patches
import pyzx as zx
from pyzx.utils import EdgeType, VertexType
from fractions import Fraction

def remove_node(g, v):
    ''' Removes a degree-2 Z or X node with phase 0, connecting its neighbors directly.'''
    if len(g.incident_edges(v)) != 2:
        raise ValueError("Node is not degree 2")
    if g.phase(v) != 0:
        raise ValueError("Node phase is not 0")
    if g.type(v) not in (VertexType.Z, VertexType.X):
        raise ValueError("Node is not Z or X type")
    neigh = g.neighbors(v)
    if len(neigh) == 2:
        s,t = neigh
    else:
        s = list(neigh)[0]
        t = list(neigh)[0]
    e1 = g.edge(v, s)
    e2 = g.edge(v, t)
    if g.edge_type(e1) == g.edge_type(e2):
        et = EdgeType.SIMPLE
    else:
        et = EdgeType.HADAMARD
    g.remove_vertex(v)
    g.add_edge((s, t), et)

def remove_hadamard(g,v):
    ''' Removes an H box node with two neighbors, adjusting the edge types accordingly.'''
    if g.type(v) != VertexType.H_BOX:
        raise ValueError("Node is not H box")
    s,t = g.neighbors(v)
    e1 = g.edge(v, s)
    e2 = g.edge(v, t)
    if g.edge_type(e1) != g.edge_type(e2):
        g.remove_vertex(v)
        g.add_edge((s, t), EdgeType.SIMPLE)
    else:
        g.remove_vertex(v)
        g.add_edge((s, t), EdgeType.HADAMARD)


def add_node(g, s, t, ty: VertexType = VertexType.Z):
    ''' Adds a Z or X node between s and t, removing the edge between them. Edge type is preserved on edge (s, new_node), and simple edge added on (new_node, t).'''
    if ty not in (VertexType.Z, VertexType.X):
        raise ValueError("Node type must be Z or X")
    e = g.edge(s, t)
    et = g.edge_type(e)
    g.remove_edge(e)
    v = g.add_vertex(ty, qubit=(g.qubit(s)+g.qubit(t))/2,row=(g.row(s)+g.row(t))/2)
    g.add_edge((s, v), et)
    g.add_edge((v, t), EdgeType.SIMPLE)
    return v

def add_cnots(g,s_i, t_i, s_j, t_j):
    ''' Adds two parallel CNOTs between (s_i,t_i) and (s_j,t_j), where controls on (s_i,t_i) and targets on (s_j,t_j).'''
    if s_i not in g.neighbors(t_i):
        raise ValueError("No edge between s_i and t_i")
    if s_j not in g.neighbors(t_j):
        raise ValueError("No edge between s_j and t_j")
    ty_i = g.edge_type(g.edge(s_i, t_i))
    ty_j = g.edge_type(g.edge(s_j, t_j))

    i_1 = g.add_vertex(VertexType.Z, qubit=g.qubit(s_i), row=g.row(t_i)-2, phase=0)
    j_1 = g.add_vertex(VertexType.X, qubit=g.qubit(s_j), row=g.row(t_j)-2, phase=0)
    i_2 = g.add_vertex(VertexType.Z, qubit=g.qubit(s_i), row=g.row(t_i)-1, phase=0)
    j_2 = g.add_vertex(VertexType.X, qubit=g.qubit(s_j), row=g.row(t_j)-1, phase=0)

    g.add_edge((s_i, i_1), ty_i)
    g.add_edge((s_j, j_1), ty_j)
    g.add_edge((i_1, j_1), EdgeType.SIMPLE)
    g.add_edge((i_1, i_2), EdgeType.SIMPLE)
    g.add_edge((j_1, j_2), EdgeType.SIMPLE)
    g.add_edge((i_2, j_2), EdgeType.SIMPLE)
    g.add_edge((i_2, t_i), EdgeType.SIMPLE)
    g.add_edge((j_2, t_j), EdgeType.SIMPLE)
    g.remove_edge(g.edge(s_i, t_i))
    g.remove_edge(g.edge(s_j, t_j))
    return i_1,i_2,j_1,j_2


def convert_edge_H2simp(g,s,t):
    ''' Converts a Hadamard edge between s and t into a simple edge by adding H boxes.'''
    e = g.edge(s, t)
    if g.edge_type(e) != EdgeType.HADAMARD:
        raise ValueError("Edge is not Hadamard")
    g.remove_edge(e)
    h = g.add_vertex(VertexType.H_BOX,phase = 0, qubit=(g.qubit(s)+g.qubit(t))/2,row=(g.row(s)+g.row(t))/2)
    g.add_edge((s, h), EdgeType.SIMPLE)
    g.add_edge((h, t), EdgeType.SIMPLE)
    return h

def convert_edge_simp2H(g,s,t,ty: VertexType = VertexType.Z):
    ''' Converts a simple edge between s and t into a Hadamard edge by adding a node.'''
    e = g.edge(s, t)
    if g.edge_type(e) != EdgeType.SIMPLE:
        raise ValueError("Edge is not Simple")
    g.remove_edge(e)
    v = g.add_vertex(ty, qubit=(g.qubit(s)+g.qubit(t))/2,row=(g.row(s)+g.row(t))/2)
    g.add_edge((s, v), EdgeType.HADAMARD)
    g.add_edge((v, t), EdgeType.HADAMARD)
    return v

def color_change(g,v):
    ''' Changes the color of a Z or X node v, adjusting edges accordingly.'''
    if g.type(v) not in (VertexType.Z, VertexType.X):
        raise ValueError("Node is not Z or X type")
    zx.color_change(g, v)

def pi_commute(g,v):
    ''' Commutes a pi phase through a Z or X node v, equivalent to add a pi node to all the incidents of v and change the sign of phase of v.'''
    a =  zx.pi_commute(g, v)
    if not a:
        raise ValueError("Node is not Z or X type")

def fuse_nodes(g,v1,v2):
    ''' Fuses two connected Z or X nodes v1 and v2 into a single node.'''
    t1 = g.type(v1)
    t2 = g.type(v2)
    if t1 != t2:
        raise ValueError("Nodes are of different types")
    e = g.edge(v1, v2)
    et = g.edge_type(e)
    if et != EdgeType.SIMPLE:
        raise ValueError("Nodes are not connected by a simple edge")
    zx.fuse(g, v1, v2)

def bialgebra(g,v_i,v_j, t_i, t_j):
    ''' Applies the bialgebra rule to two connected nodes v1 and v2 of opposite colors.
        s_i -> v_i -> t_i 
        s_j -> v_j -> t_j
        where s_i,t_i are neighbors of v0 and s_j,t_j are neighbors of v1. and v_i,v_j are connected by a simple edge.'''
    vt_i = g.type(v_i)
    vt_j = g.type(v_j)
    vp_i = g.phase(v_i)
    vp_j = g.phase(v_j)
    e = g.edge(v_i, v_j)
    et = g.edge_type(e)
    neib0 = list(g.neighbors(v_i))
    neib1 = list(g.neighbors(v_j))
    if (vt_i, vt_j) not in [(VertexType.Z, VertexType.X), (VertexType.X, VertexType.Z)]:
        raise ValueError("Nodes are not of opposite colors")
    if (vp_i != 0) or (vp_j != 0):
        raise ValueError("One of the nodes has non-zero phase")
    if et != EdgeType.SIMPLE:
        raise ValueError("Nodes are not connected by a simple edge")
    if len(neib0) != 3 or len(neib1) != 3:
        raise ValueError("One of the nodes has degree not equal to 3")
    if g.num_edges(v_i, v_j) != 1:
        raise ValueError("Nodes are connected by multiple edges")
    if g.num_edges(v_i, v_i) != 0:
        raise ValueError("Nodes have self-loops on " + str(v_i))
    if g.num_edges(v_j, v_j) != 0:
        raise ValueError("Nodes have self-loops on " + str(v_j))
    
    # e_i1 = g.edge(v_i, s_i)
    e_i2 = g.edge(v_i, t_i)
    # e_j1 = g.edge(v_j, s_j)
    e_j2 = g.edge(v_j, t_j)
    et_i2 = g.edge_type(e_i2)
    et_j2 = g.edge_type(e_j2)

    u_i = g.add_vertex(vt_j, qubit = g.qubit(v_i), row = g.row(v_i)+1, phase=0)
    u_j = g.add_vertex(vt_i, qubit = g.qubit(v_j), row = g.row(v_j)+1, phase=0)
    g.set_type(v_i, vt_j)
    g.set_type(v_j, vt_i)
    g.remove_edge(e_i2)
    g.remove_edge(e_j2)
    g.add_edge((u_i, t_i), et_i2)
    g.add_edge((u_j, t_j), et_j2)
    g.add_edge((v_i, u_j), EdgeType.SIMPLE)
    g.add_edge((v_j, u_i), EdgeType.SIMPLE)
    g.add_edge((u_i, u_j), EdgeType.SIMPLE)
    return u_i, u_j

def swap_between_nodes(g,s_i, t_i, s_j, t_j):
    ''' Swaps the connections between nodes (s_i,t_i) and (s_j,t_j).'''
    if s_i not in g.neighbors(t_i):
        raise ValueError("No edge between s_i and t_i")
    if s_j not in g.neighbors(t_j):
        raise ValueError("No edge between s_j and t_j")
    i_1,i_2,j_1,j_2 = add_cnots(g,s_i, t_i, s_j, t_j)
    i_3,j_3 = bialgebra(g,i_2,j_2, t_i, t_j)
    g.set_qubit(i_3, g.qubit(s_j))
    g.set_qubit(j_3, g.qubit(s_i))
    return i_1,i_2,i_3,j_1,j_2,j_3
    
def unfuse(g,v, new_node_phase, new_node_neighbors: list):
    ''' Unfuses a node v into two nodes, one with phase new_node_phase and neighbors new_node_neighbors, and the other keeping the remaining neighbors and original phase of v.'''
    t = g.type(v)
    if t not in (VertexType.Z, VertexType.X):
        raise ValueError("Node is not Z or X type")
    original_phase = g.phase(v)
    all_neighbors = list(g.neighbors(v))
    if not set(new_node_neighbors).issubset(set(all_neighbors)):
        raise ValueError("New node neighbors must be a subset of original neighbors")

    new_v = g.add_vertex(t, qubit=g.qubit(v), row=g.row(v)+1, phase=new_node_phase)
    g.set_phase(v, original_phase - new_node_phase)
    for n in new_node_neighbors:
        e = g.edge(v, n)
        et = g.edge_type(e)
        g.remove_edge(e)
        g.add_edge((new_v, n), et)
    g.add_edge((v, new_v), EdgeType.SIMPLE)
    return new_v

def copy(g,v):
    ''' Copy node v with phase 0 or 1 and only one neighbor'''
    if g.type(v) not in (VertexType.Z, VertexType.X):
        raise ValueError("Node is not Z or X type")
    if g.phase(v) not in (0,1):
        raise ValueError("Node phase is not 0 or pi")
    if g.vertex_degree(v) != 1:
        raise ValueError("Node does not have exactly one neighbor")
    w = list(g.neighbors(v))[0]
    if g.type(w) not in (VertexType.Z, VertexType.X):
        raise ValueError("Neighbor node is not Z or X type")
    new_nodes = []
    if (g.type(v)!=g.type(w) and g.edge_type(g.edge(v,w))==EdgeType.SIMPLE):
        vt = g.type(v)
    elif (g.type(v)==g.type(w) and g.edge_type(g.edge(v,w))==EdgeType.HADAMARD):
        vt = VertexType.Z if g.type(v)==VertexType.X else VertexType.X
    else:
        raise ValueError(f"Nodes do not satisfy copy rule conditions with node type {g.type(v)}, neighbor type {g.type(w)} and edge type {g.edge_type(g.edge(v,w))}")    
        
    vp = g.phase(v)
    for n in [n for n in g.neighbors(w) if n != v]:
        nt = g.type(n)
        et = g.edge_type(g.edge(w,n))
        if (nt == vt and et == EdgeType.SIMPLE) or (nt != vt and et == EdgeType.HADAMARD) and nt in (VertexType.Z, VertexType.X):
            g.add_to_phase(n, vp)
        else:
            new_node = g.add_vertex(vt, qubit=g.qubit(n)-1, row=g.row(n), phase=vp)
            g.add_edge((n, new_node), et)  
            new_nodes.append(new_node)
    g.remove_vertex(v)    
    g.remove_vertex(w)
    return new_nodes
        
def split_hadamard(g,v,mode: int = 0):
    ''' 
    Splits a Hadamard node v to three ZX nodes
    mode 0: red-green-red;
    mode 1: green-red-green.
    '''
    if g.type(v) != VertexType.H_BOX:
        raise ValueError("Node is not H box")
    neighbours = list(g.neighbors(v))
    if len(neighbours) != 2:
        raise ValueError(f"Hadamard node v={v} requires exactly two neighbors.")

    if mode == 0:
        u1 = g.add_vertex(ty=VertexType.X, phase=1/2, qubit=g.qubit(v), row=g.row(v))
        u2 = g.add_vertex(ty=VertexType.Z, phase=1/2, qubit=g.qubit(v), row=g.row(v)+1)
        u3 = g.add_vertex(ty=VertexType.X, phase=1/2, qubit=g.qubit(v), row=g.row(v)+2)
    elif mode == 1:
        u1 = g.add_vertex(ty=VertexType.Z, phase=1/2, qubit=g.qubit(v), row=g.row(v))
        u2 = g.add_vertex(ty=VertexType.X, phase=1/2, qubit=g.qubit(v), row=g.row(v)+1)
        u3 = g.add_vertex(ty=VertexType.Z, phase=1/2, qubit=g.qubit(v), row=g.row(v)+2)
    g.scalar.add_phase(7/4)
    et_1 = g.edge_type(g.edge(v, neighbours[0]))
    et_2 = g.edge_type(g.edge(v, neighbours[1]))
    g.add_edge((neighbours[0], u1), et_1)
    g.add_edge((neighbours[1], u3), et_2)
    g.add_edge((u1, u2))
    g.add_edge((u2, u3))
    g.remove_vertex(v)
    return u1, u2, u3

def lcomp(g,v,o):
    ''' Applies local complementation on node v, which must be a Z node with phase pi/2 or 3pi/2, all incident edges Hadamard, and all neighbors Z type.'''
    types = g.types()
    vt = g.type(v)
    va = g.phase(v)
    nbrs = list(g.neighbors(v))
    nbrs.remove(o)
    if vt != VertexType.Z: 
        raise ValueError("Node is not Z type")
    if va != 0: 
        raise ValueError("Node phase is not 0")
    if not (
        all(g.edge_type((v, m)) == EdgeType.HADAMARD for m in nbrs)
        ): 
        raise ValueError("Not all incident edges are Hadamard")
    if not all(types[n] == VertexType.Z for n in nbrs): 
        raise ValueError("Not all neighbors are Z type")
    n = len(nbrs)
    for i in range(n):
        g.add_to_phase(nbrs[i], -Fraction(1,2))
        for j in range(i+1, n):
            g.add_edge((nbrs[i], nbrs[j]), EdgeType.HADAMARD)
    new_node = g.add_vertex(VertexType.X, phase=Fraction(1,2), qubit=(g.qubit(v)+g.qubit(o))/2, row=(g.row(v)+g.row(o))/2)
    et = g.edge_type(g.edge(v, o))
    g.add_edge((v, new_node), EdgeType.SIMPLE)
    g.add_edge((o, new_node), et)
    g.remove_edge((v, o))
    return new_node

def fuse_to_hadamard(g,v):
    ''' Fuses 1/2,1/2,1/2 with color r,g,r or g,r,g to one hadamard edge.'''
    ty = g.type(v)
    phase_v = g.phase(v)
    deg = g.vertex_degree(v)
    if ty not in (VertexType.Z, VertexType.X):
        raise ValueError("Nodes is not Z or X types, with current type " + str(ty))
    if phase_v not in (Fraction(1,2), Fraction(3,2)):
        raise ValueError("Node phase is not 1/2 or 3/2, with current phase " + str(phase_v) + " and type " + str(ty) + "neighbors " + str(list(g.neighbors(v))) + " and neighbor types " + str([g.type(n) for n in g.neighbors(v)]) + " and neighbor phases " + str([g.phase(n) for n in g.neighbors(v)]))
    if deg != 2:
        raise ValueError("Node degree is not 2, with current degree " + str(deg))
    
    neighbors = list(g.neighbors(v))
    n1 = neighbors[0]
    n2 = neighbors[1]
    et1 = g.edge_type(g.edge(v, n1))
    et2 = g.edge_type(g.edge(v, n2))
    o_ty = VertexType.Z if ty==VertexType.X else VertexType.X
    o_phase = Fraction(3,2) if phase_v == Fraction(1,2) else Fraction(1,2)
    v1 = g.add_vertex(o_ty, phase = o_phase, qubit=g.qubit(n1), row=(g.row(n1)+g.row(v))/2)
    v2 = g.add_vertex(o_ty, phase = o_phase, qubit=g.qubit(n2), row=(g.row(n2)+g.row(v))/2)
    g.add_edge((n1, v1), et1)
    g.add_edge((n2, v2), et2)
    g.add_edge((v1, v2), EdgeType.HADAMARD)
    g.remove_vertex(v)
    return v1, v2
    
def change_s_color(g,v):
    ''' Changes the color of a single qubit Z or X node v with phase 1/2 or 3/2.'''
    if g.type(v) not in (VertexType.Z, VertexType.X):
        raise ValueError("Node is not Z or X type")
    if len(g.neighbors(v)) != 1:
        raise ValueError("Node does not have exactly one neighbor")
    if g.phase(v) not in (Fraction(1,2), Fraction(3,2)):
        raise ValueError("Node phase is not 1/2 or 3/2")
    v_ty = g.type(v)
    v_phase = g.phase(v)
    new_ty = VertexType.Z if v_ty==VertexType.X else VertexType.X
    new_phase = Fraction(3,2) if v_phase == Fraction(1,2) else Fraction(1,2)
    g.set_type(v, new_ty)
    g.set_phase(v, new_phase)

def stop_action(g):
    ''' Extract to circuit using PyZX'''
    for v in list(g.vertices()):
        g.set_phase(v, Fraction(g.phase(v)))
        if g.type(v) == VertexType.H_BOX:
            remove_hadamard(g,v)
    circuit = my_extract_circuit(g)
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

# the folowing function reads a circuit-like graph into a circuit
def read_circuit_like2circuit(g, max_loops: int = 200, debug: bool = True):
    from .circuit_like_condition import get_disjoint_paths, get_acycle, to_networkx_graph
    inputs = g.inputs()
    outputs = g.outputs()
    # ensure the graph is circuit-like
    paths = get_disjoint_paths(to_networkx_graph(g), inputs, outputs)
    d,acycle = get_acycle(to_networkx_graph(g), paths)
    covered_nodes = set().union(*paths)
    uncovered_nodes = set(g.vertices()) - covered_nodes # nodes not in any continuous path
    uncovered = [v for v in uncovered_nodes if g.type(v) != VertexType.H_BOX]
    if not d or len(uncovered) > 0:
        print("Graph is not circuit-like, cannot read directly to circuit.")
        # raise ValueError("Graph is not circuit-like, cannot read directly to circuit.")
        return None
    for v in g.vertices():
        phase = g.phase(v)
        g.set_phase(v, Fraction(phase))    
    for path in paths:
        qubit = g.qubit(path[0])
        # print("Qubit", qubit, "path:", path)
        for v in path[:-1]:
            g.set_qubit(v, qubit)
    c = zx.circuit.Circuit(len(paths))
    frontier = get_frontier(g,inputs, outputs)

    loops = 0
    while frontier:
        try:
            g, frontier, c = read_single(g, frontier, inputs, outputs, c)
            g, frontier, c = read_two(g, frontier, inputs, outputs, c)
        except Exception as e:
            print(f"[read_circuit_like2circuit] Error occurred: {e}")
            return None
        frontier = get_frontier(g,inputs, outputs)
        loops += 1
        if loops >= max_loops:
            if debug:
                print(f"[read_circuit_like2circuit] reached max_loops={max_loops}, frontier={len(frontier)}, with types {[g.type(v) for v in frontier]} and degrees {[g.vertex_degree(v) for v in frontier]}. total nodes {len(list(g.vertices()))} and edges {len(list(g.edges()))}")
            return None
    inputs = g.inputs()
    outputs = g.outputs()
    for i in inputs:
        qubit = g.qubit(i)
        o = [o for o in g.neighbors(i) if o in outputs]
        if len(o) == 0:
            print(f"[read_circuit_like2circuit] Input {i} has no output neighbor, the graph has inputs {inputs} and outputs {outputs} outputs, and edges {list(g.edges())}")
            return None
        qubit_o = g.qubit(o[0])
        et = g.edge_type((i,o[0]))
        if et == EdgeType.HADAMARD:
            c.add_gate("H", qubit)
            g.set_edge_type((i,o[0]), EdgeType.SIMPLE)
        if qubit != qubit_o:
            c.add_gate("SWAP", qubit, qubit_o)
            other_i = [other_i for other_i in g.inputs() if g.qubit(other_i) == qubit_o][0]
            g.set_qubit(i, qubit_o)
            g.set_qubit(other_i, qubit)
    return c


def get_frontier(g,inputs, outputs):
    frontier = []
    for i, o in enumerate(inputs):
        v = list(g.neighbors(o))[0]
        if v in outputs:
            continue
        frontier.append(v)
    return frontier
# graph has no H-boxes now
def read_hadamard_edge(g,c,v,inputs):
    nbr = g.neighbors(v)
    i = [o for o in nbr if o in inputs][0]
    qubit = g.qubit(i)
    if g.edge_type((v,i)) == EdgeType.HADAMARD:
        c.add_gate("H", qubit)
        g.set_edge_type((v,i), EdgeType.SIMPLE)
    return c

# graph has no H-boxes now
def read_single(g, frontier, inputs, outputs, c):
    single = True
    while single and frontier:
        single = False
        for v in frontier:
            if v not in g.vertices():
                frontier.remove(v)
                continue
            v_t = g.type(v)

            if v_t == VertexType.H_BOX:
                nbrs = [o for o in g.neighbors(v) if o not in inputs]
                remove_hadamard(g,v)
                frontier.remove(v)
                if len(nbrs)>0:
                    frontier.append(nbrs[0])
                continue

            c = read_hadamard_edge(g,c,v,inputs)
            if v_t == VertexType.BOUNDARY:
                frontier.remove(v)
                continue

            nbr = g.neighbors(v)
            if len(nbr) == 2:
                gate_type = "ZPhase" if g.type(v) == VertexType.Z else "XPhase"
                n = [o for o in nbr if o not in inputs][0]
                i = [o for o in nbr if o in inputs][0]
                qubit = g.qubit(i)
                et = g.edge_type((v,n))
                
                if g.phase(v) != 0:
                    c.add_gate(gate_type, phase = g.phase(v), target = qubit)
                    g.remove_vertex(v)
                    g.add_edge((i,n), et)
                elif g.phase(v) == 0:
                    remove_node(g,v)

                single = True
                frontier.remove(v)
                if n not in outputs:
                    frontier.append(n)
    return g, frontier, c

def read_two(g, frontier, inputs, outputs, c):
    two = True
    while two and frontier:
        two = False
        for v in frontier:
            v_t = g.type(v)
            for w in list(g.neighbors(v)):
                if g.type(w) == VertexType.H_BOX:
                    remove_hadamard(g,w)
                    continue
                if w in frontier:
                    w_t = g.type(w)
                    if w_t not in (VertexType.Z, VertexType.X) or v_t not in (VertexType.Z, VertexType.X):
                        raise ValueError(f"Unexpected vertex type connected in frontier, with types {v_t} and {w_t}")
                    
                    v_i = [o for o in g.neighbors(v) if o in inputs][0]
                    w_i = [o for o in g.neighbors(w) if o in inputs][0]
                    et = g.edge_type((v,w))
                    if et == EdgeType.HADAMARD and v_t == w_t:
                        if v_t == VertexType.Z:
                            c.add_gate("CZ", control = g.qubit(v_i), target = g.qubit(w_i))
                        else:
                            color_change(g,w)
                            et_wi = g.edge_type((w_i,w))
                            if et_wi == EdgeType.HADAMARD:
                                c.add_gate("H", g.qubit(w_i))
                                g.set_edge_type((w_i,w), EdgeType.SIMPLE)
                            c.add_gate("CNOT", control = g.qubit(w_i), target = g.qubit(v_i))
                        g.remove_edge((v,w))
                        two = True
                        break
                    elif et == EdgeType.SIMPLE and v_t != w_t:
                        if v_t == VertexType.Z:
                            c.add_gate("CNOT", control = g.qubit(v_i), target = g.qubit(w_i))
                        else:
                            c.add_gate("CNOT", control = g.qubit(w_i), target = g.qubit(v_i))
                        g.remove_edge((v,w))
                        two = True
                        break
                    else:
                        print("Corresponding to projective operator, which is not considered for now")
                        raise ValueError(f"Unexpected vertex type connected in frontier, with types {v_t} and {w_t} and edge type {et}")
    return g, frontier, c

