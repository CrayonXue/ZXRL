import pyzx as zx
from pyzx.graph.base import BaseGraph, VT, ET
from pyzx.rewrite_rules.color_change_rule import color_change_diagram

from pyzx.utils import EdgeType, VertexType, vertex_is_zx_like, vertex_is_z_like, set_z_box_label, get_z_box_label


_original_pi_commute = zx.pi_commute
"""The pi commute rule pushes a pi phase out of a Z or X spider. However, the original version had two bugs when using.
(1) RuntimeError: dictionary keys changed during iteration, this is happend in: for w in ns. The fixed version changed to: for w in list(ns) to avoid the error. 
(2) When the condition "((g.type(w) == VertexType.Z and et == EdgeType.HADAMARD) or (g.type(w) == VertexType.X and et == EdgeType.SIMPLE))" not satisfied, the original version will add a new vertex with phase 0, which is wrong. The fixed version adds a new vertex with phase 1 to fix the error.
"""

def fixed_pi_commute(g, v):
    if zx.check_pi_commute(g, v): return fixed_unsafe_pi_commute(g, v)
    return False
def fixed_unsafe_pi_commute(g, v):
    swap_color = False

    if g.type(v) == VertexType.X:
        swap_color = True
        color_change_diagram(g)


    g.set_phase(v, -g.phase(v))
    ns = g.neighbors(v)
    for w in list(ns):
        e = g.edge(v, w)
        et = g.edge_type(e)
        if ((g.type(w) == VertexType.Z and et == EdgeType.HADAMARD) or
            (g.type(w) == VertexType.X and et == EdgeType.SIMPLE)):
            g.add_to_phase(w, 1)
        else:
            g.remove_edge(e)
            c = g.add_vertex(VertexType.X, phase=1,
                    qubit=0.5*(g.qubit(v) + g.qubit(w)),
                    row=0.5*(g.row(v) + g.row(w)))
            g.add_edge((v, c))
            g.add_edge((c, w), edgetype=et)

    if swap_color:
        color_change_diagram(g)

    return True
zx.pi_commute = fixed_pi_commute


_original_add_edge = zx.graph.graph_s.GraphS.add_edge
"""The add_edge function in pyzx has a bug when adding an edge between a H_box and another vertex. The original version claims parallel simple edges between Z and H-boxes just reduce to a single edge but this is not true. The true rule is that parallel simple edges between Z and H-boxes equal to no H_box and the phase of Z plus pi. This can be seen by splitting the H_box into Z(pi/2)X(pi/2)Z(pi/2) and fuse the Z(pi/2) with the Z vertex. Then the hopf rule can be applied to remove X vertex and the result is a Z vertex with phase plus pi. 
"""
def fixed_add_edge(self, edge_pair, edgetype=EdgeType.SIMPLE):
    s,t = edge_pair
    t1 = self.ty[s]
    t2 = self.ty[t]
    if s == t:
        if not vertex_is_zx_like(t1) or not vertex_is_zx_like(t2):
            raise ValueError(f'Unexpected vertex type, it should be either z or x because you are trying to add a self-loop')
        if edgetype==EdgeType.SIMPLE:
            return edge_pair
        elif edgetype==EdgeType.HADAMARD:
            self.add_to_phase(s, 1)
            return edge_pair
        else:
            raise ValueError(f'The edge you are adding is not an accepted type')
            
    if not t in self.graph[s]:
        self.nedges += 1
        self.graph[s][t] = edgetype
        self.graph[t][s] = edgetype
    else:
        if (vertex_is_zx_like(t1) and vertex_is_zx_like(t2)):
            et1 = self.graph[s][t]

            # set the roles of simple or hadamard edges, depending on whether the colours match
            if vertex_is_z_like(t1) == vertex_is_z_like(t2): # same colour
                fuse, hopf = (EdgeType.SIMPLE, EdgeType.HADAMARD)
            else:
                fuse, hopf = (EdgeType.HADAMARD, EdgeType.SIMPLE)

            # handle parallel edges for all possible combinations of fuse/hopf type edges
            if edgetype == fuse and et1 == fuse:
                pass # no-op
            elif ((edgetype == fuse and et1 == hopf) or (edgetype == hopf and et1 == fuse)):
                # ensure the remaining edge is 'fuse' type
                self.set_edge_type((s,t), fuse)
                # add a pi phase to one of the neighbours
                if t1 == VertexType.Z_BOX:
                    set_z_box_label(self, s, get_z_box_label(self, s) * -1)
                else:
                    self.add_to_phase(s, 1)
                self.scalar.add_power(-1)
            elif edgetype == hopf and et1 == hopf:
                # remove the edge (reducing mod 2)
                self.remove_edge((s,t))
                self.scalar.add_power(-2)
            else:
                raise ValueError(f'Got unexpected edge types: {t1}, {t2}')
            
        elif t1 == VertexType.H_BOX or t2 == VertexType.H_BOX:
            et1 = self.graph[s][t]
            had, non_had = (s,t) if t1 == VertexType.H_BOX else (t,s)
            if et1 == edgetype:
                self.add_to_phase(non_had, 1)
                self.scalar.add_power(-1)
                
            self.remove_edge((had, non_had))
            self.remove_vertex(had)
        
        else:
            raise ValueError(f'Attempted to add unreducible parallel edge {edge_pair}, types: {t1}, {t2}')


    return edge_pair

zx.graph.graph_s.GraphS.add_edge = fixed_add_edge