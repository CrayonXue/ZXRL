import Training.patch._patches
import pyzx
from pyzx.utils import EdgeType, VertexType
from fractions import Fraction
from Training.zxenv.circuit_like_condition import (
    get_disjoint_paths, get_oriented_cycles, to_networkx_graph,
    count_incompatible_connections,
)
from Training.zxenv.actions import remove_hadamard,remove_node,color_change


# the folowing function reads a circuit-like graph into a circuit
def read_circuit_like2circuit(g, max_loops: int = 1000, debug: bool = True, *, paths=None):
    
    inputs = g.inputs()
    outputs = g.outputs()
    # ensure the graph is circuit-like
    graph_nx = to_networkx_graph(g)
    if paths is None:
        paths = get_disjoint_paths(graph_nx, inputs, outputs)
    else:
        paths = [list(path) for path in paths]
    try:
        num_incompatible = count_incompatible_connections(g, paths)
    except ValueError as exc:
        if debug:
            print(f"Invalid circuit-like structure: {exc}")
        return None
    d,acycle = get_oriented_cycles(graph_nx, paths)
    covered_nodes = set().union(*paths)
    uncovered_nodes = set(g.vertices()) - covered_nodes # nodes not in any continuous path
    uncovered = [v for v in uncovered_nodes if g.type(v) != VertexType.H_BOX]
    if not d or len(uncovered) > 0 or num_incompatible > 0:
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
    c = pyzx.circuit.Circuit(len(paths))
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
    c = c.to_basic_gates()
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
            c = read_hadamard_edge(g,c,v,inputs)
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
