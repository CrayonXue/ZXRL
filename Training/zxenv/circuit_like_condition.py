import networkx as nx
from pyzx.utils import EdgeType, VertexType


def count_incompatible_connections(g, paths, *, types=None, neighbors=None, edge_types=None):
    """Count incompatible effective connections between distinct supplied paths.

    A simple Z/X connection requires different colours; a Hadamard connection
    requires equal colours. Degree-two H_BOX vertices outside the paths are
    interpreted as Hadamards, following this project's remove_hadamard rule.
    Each such chain is visited once, including all its Hadamard edge factors.

    This read-only counter accepts the project's simple PyZX graphs. Optional
    mappings must describe the same graph snapshot; edge_types uses (u, v) keys
    in both directions. It does not establish coverage or absence of cycles.
    Malformed paths/H vertices and unsupported connection edges raise ValueError.
    """
    if types is None:
        types = {v: g.type(v) for v in g.vertices()}
    if neighbors is None:
        neighbors = {v: tuple(g.neighbors(v)) for v in types}

    path_id = {}
    for pid, raw_path in enumerate(paths):
        path = tuple(raw_path)
        for v in path:
            if v not in types:
                raise ValueError(f"Path contains missing vertex {v}")
            if v in path_id:
                raise ValueError(f"Paths repeat vertex {v}")
            path_id[v] = pid
        for u, v in zip(path, path[1:]):
            if v not in neighbors[u]:
                raise ValueError(f"Path contains missing edge {(u, v)}")

    h_type = VertexType.H_BOX
    spiders = (VertexType.Z, VertexType.X)
    for v, vt in types.items():
        if vt == h_type and len(neighbors[v]) != 2:
            raise ValueError(f"H_BOX {v} must have two neighbors")

    def edge_bit(u, v):
        et = (g.edge_type(g.edge(u, v)) if edge_types is None
              else edge_types[(u, v)])
        if et == EdgeType.SIMPLE:
            return 0
        if et == EdgeType.HADAMARD:
            return 1
        raise ValueError(f"Unsupported edge type {et} at {(u, v)}")

    count = 0
    visited_h = set()
    for u, pid in path_id.items():
        u_type = types[u]
        if u_type not in spiders:
            continue
        for v in neighbors[u]:
            v_type = types[v]
            if v_type in spiders:
                # A direct edge is encountered from both ends.
                if v in path_id and path_id[v] != pid and u < v:
                    count += (u_type == v_type) != bool(edge_bit(u, v))
                continue
            if v_type != h_type or v in path_id or v in visited_h:
                continue

            previous = u
            parity = edge_bit(u, v)
            while types[v] == h_type and v not in path_id:
                if v in visited_h:
                    raise ValueError("Cyclic H chain encountered")
                visited_h.add(v)
                a, b = neighbors[v]
                following = b if a == previous else a
                parity ^= 1 ^ edge_bit(v, following)
                previous, v = v, following

            # The first traversal owns the chain: no endpoint-order filter here.
            # Distinct H chains sharing endpoints remain distinct connections.
            if types[v] in spiders and v in path_id and path_id[v] != pid:
                count += (u_type == types[v]) != bool(parity)

    return count

def to_networkx_graph(g):
    G = nx.Graph()
    for v in g.vertices():
        G.add_node(v)
    for s, t in g.edges():
        G.add_edge(s, t)
    return G

def get_disjoint_paths(G, inputs, outputs):
    """
    Find a set of vertex-disjoint simple paths connecting any input node
    to any output node, maximizing the number of such paths.

    Parameters
    ----------
    G : nx.Graph
        Undirected graph.
    inputs : iterable
        Collection of input nodes in G.
    outputs : iterable
        Collection of output nodes in G.

    Returns
    -------
    paths : list of lists
        Each element is a list of nodes [v0, v1, ..., vk] forming a simple
        path in G from an input to an output. No internal node appears in
        more than one path.
    """

    inputs = set(inputs)
    outputs = set(outputs)

    # Directed graph for flow network
    DG = nx.DiGraph()

    S = "__super_source__"
    T = "__super_sink__"

    # 1) Split each node v into (v, 'in') and (v, 'out') with capacity 1
    for v in G.nodes:
        DG.add_edge((v, "in"), (v, "out"), capacity=1)

    # 2) For each undirected edge (u, v), add directed edges with large capacity
    BIG = len(G.nodes)  # large enough upper bound
    for u, v in G.edges:
        DG.add_edge((u, "out"), (v, "in"), capacity=BIG)
        DG.add_edge((v, "out"), (u, "in"), capacity=BIG)

    # 3) Connect super source to each input, and each output to super sink
    for s in inputs:
        DG.add_edge(S, (s, "in"), capacity=1)
    for t in outputs:
        DG.add_edge((t, "out"), T, capacity=1)

    # 4) Compute maximum flow
    flow_value, flow_dict = nx.maximum_flow(DG, S, T)

    # 5) Build a subgraph of edges that carry positive flow
    F = nx.DiGraph()
    for u, nbrs in flow_dict.items():
        for v, f in nbrs.items():
            if f > 0:
                F.add_edge(u, v)

    # 6) Reconstruct paths from inputs to outputs in the flow graph
    paths = []

    # We start from each input that actually has flow out of S
    for s in inputs:
        if not F.has_edge(S, (s, "in")):
            continue  # this input is not used in any path

        # Start from (s, 'in') and follow the flow
        curr = (s, "in")
        path = [s]

        # Move from (s, 'in') to (s, 'out') (the internal node edge)
        if F.has_edge((s, "in"), (s, "out")):
            curr = (s, "out")
        else:
            # No internal flow => no path actually uses this node
            continue

        visited_split_nodes = set([curr, (s, "in")])

        while curr != T:
            succs = list(F.successors(curr))
            if not succs:
                # Dead end: should not really happen in a valid flow,
                # but we guard against it.
                break

            nxt = succs[0]

            if nxt == T:
                # Reached the global sink: we have a complete path
                break

            # Internal step: either (v, 'in') or (v, 'out')
            if isinstance(nxt, tuple) and len(nxt) == 2:
                v, io = nxt

                if io == "in":
                    # Entering a new original node v
                    if v not in path:
                        path.append(v)
                    # Immediately move to (v, 'out') if there is flow
                    if F.has_edge((v, "in"), (v, "out")):
                        curr = (v, "out")
                        visited_split_nodes.add(curr)
                    else:
                        # No outgoing internal edge; break for safety
                        break
                else:
                    # (v, 'out') - just move on following the flow
                    curr = nxt
                    visited_split_nodes.add(curr)
            else:
                # Unexpected type of node
                break

        # Check if path ends at a valid output
        if path[-1] in outputs:
            paths.append(path)
    
    return paths


def get_oriented_cycles(G, paths, cycle_count_cap: int = 0):
    """
    Find all simple cycles where any directed edge must follow its path direction,
    and undirected edges can be traversed in either direction.

    A positive cycle_count_cap stops enumeration after that many distinct valid
    cycles. Zero enumerates all cycles. A capped list may be incomplete.

    Returns
    -------
    acyclic : bool
        True when no valid cycle exists.
    cycles : list of lists
        Each cycle is a list of nodes [v0, v1, ..., vk] with v0 != vk.
    """

    if not isinstance(cycle_count_cap, int) or cycle_count_cap < 0:
        cycle_count_cap = 0

    # Collect directed constraints from paths; allow both if conflicting directions appear.
    edge_dirs = {}
    for path in paths:
        for u, v in zip(path, path[1:]):
            e = frozenset({u, v})
            edge_dirs.setdefault(e, set()).add((u, v))

    # Build a directed graph where unconstrained edges are bidirectional.
    DG = nx.DiGraph()
    DG.add_nodes_from(G.nodes)

    for u, v in G.edges:
        e = frozenset({u, v})
        if e in edge_dirs:
            dirs = edge_dirs[e]
            for a, b in dirs:
                DG.add_edge(a, b)
        else:
            DG.add_edge(u, v)
            DG.add_edge(v, u)

    # Normalize cycles to avoid duplicates from rotation or reverse direction.
    def _normalize_cycle(cycle):
        key = lambda x: str(x)
        n = len(cycle)
        idx_min = min(range(n), key=lambda i: key(cycle[i]))
        rot = cycle[idx_min:] + cycle[:idx_min]
        rev = list(reversed(cycle))
        idx_min_rev = min(range(n), key=lambda i: key(rev[i]))
        rot_rev = rev[idx_min_rev:] + rev[:idx_min_rev]
        return tuple(rot) if [key(x) for x in rot] <= [key(x) for x in rot_rev] else tuple(rot_rev)

    seen = set()
    cycles = []
    for cycle in nx.simple_cycles(DG):
        if len(cycle) < 2:
            continue

        # Check directed-edge consistency and count.
        directed_count = 0
        direction_sign = None  # +1 means same as path, -1 means reversed
        invalid = False
        for u, v in zip(cycle, cycle[1:] + cycle[:1]):
            e = frozenset({u, v})
            if e not in edge_dirs:
                continue

            dirs = edge_dirs[e]
            if len(dirs) != 1:
                invalid = True
                break

            (a, b) = next(iter(dirs))
            step_sign = 1 if (u == a and v == b) else -1
            if direction_sign is None:
                direction_sign = step_sign
            elif direction_sign != step_sign:
                invalid = True
                break

            directed_count += 1

        if invalid or directed_count < 2:
            continue

        norm = _normalize_cycle(cycle)
        if norm in seen:
            continue
        seen.add(norm)
        cycles.append(list(norm))
        if cycle_count_cap > 0 and len(cycles) >= cycle_count_cap:
            return False, cycles
    
    if len(cycles) > 0:
        return False, cycles
    
    return True, []
