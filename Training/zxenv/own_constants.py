import pyzx as zx
from fractions import Fraction
from typing import Union

# One hot encoding of colors
INPUT = [1,0,0,0,0]
OUTPUT = [0,1,0,0,0]   
GREEN = [0,0,1,0,0]   
RED = [0,0,0,1,0]   
HADAMARD = [0,0,0,0,1]    

NODE_FEATURE_DIM = 5 + 10 + 4 + 1 + 1  # color(5) + phase(10) + structural(4) + selected_count(1) + step_fraction(1)
# One hot encoding for edge type
SIMPLE_EDGE = [1,0]
HADAMARD_EDGE = [0,1]
N_EDGE_ATTR = 5 # edge_type(2) + same_color(1) + in_path(1) + path_direction(1)

# Number of node/edge actions
SELECT_NODE_SPACE = 2
REMOVE_NODE_SPACE = 1
REMOVE_HADAMARD_SPACE = 1
COLOR_CHANGE_SPACE = 1
PI_COMMUTE_SPACE = 1
COPY_SPACE = 1
SPLIT_H_SPACE = 2
UNFUSE_SPACE = 2
FUSE_2_H_SPACE = 1
CHANGE_S_COLOR_SPACE = 1

FUSE_SPACE = 1
CONVERT_H2SIMP_SPACE = 1
CONVERT_SIMP2H_SPACE = 2
ADD_NODE_SPACE = 2
BIALGEBRA_SPACE = 1
LCOMP_SPACE = 1

STOP_SPACE = 1
# ================================================
SELECT_NODE_START = 0
REMOVE_NODE_START = SELECT_NODE_START + SELECT_NODE_SPACE
REMOVE_HADAMARD_START = REMOVE_NODE_START + REMOVE_NODE_SPACE
COLOR_CHANGE_START=REMOVE_HADAMARD_START + REMOVE_HADAMARD_SPACE
PI_COMMUTE_START = COLOR_CHANGE_START + COLOR_CHANGE_SPACE
COPY_START = PI_COMMUTE_START + PI_COMMUTE_SPACE
SPLIT_H_START = COPY_START + COPY_SPACE
UNFUSE_START = SPLIT_H_START + SPLIT_H_SPACE
FUSE_2_H_START = UNFUSE_START + UNFUSE_SPACE
CHANGE_S_COLOR_START = FUSE_2_H_START + FUSE_2_H_SPACE
N_NODE_ACTIONS = CHANGE_S_COLOR_START + CHANGE_S_COLOR_SPACE  # total number of node actions

FUSE_START = 0
CONVERT_H2SIMP_START = FUSE_START + FUSE_SPACE  
CONVERT_SIMP2H_START = CONVERT_H2SIMP_START + CONVERT_H2SIMP_SPACE
ADD_NODE_START = CONVERT_SIMP2H_START + CONVERT_SIMP2H_SPACE
BIALGEBRA_START = ADD_NODE_START + ADD_NODE_SPACE 
LCOMP_START = BIALGEBRA_START + BIALGEBRA_SPACE
N_EDGE_ACTIONS = LCOMP_START + LCOMP_SPACE  # total number of edge actions

STOP_START = 0
N_GLOBAL_ACTIONS = STOP_START + STOP_SPACE  # total number of global actions (just "stop" for now)

N_ACTION_MODES = 3
# one-hot encoding for the angles: 0, pi/2, 3pi/4, pi, 5pi/4, 3pi/2, 7pi/4
# Assign each angle a unique index in the one-hot vector
ANGLE_ENCODING = {
    0:           [1,0,0,0,0,0,0,0,0,0],
    0.25:        [0,1,0,0,0,0,0,0,0,0],  # pi/4
    0.5:         [0,0,1,0,0,0,0,0,0,0],  # pi/2
    0.75:        [0,0,0,1,0,0,0,0,0,0],  # 3pi/4
    1:           [0,0,0,0,1,0,0,0,0,0],  # pi
    1.25:        [0,0,0,0,0,1,0,0,0,0],  # 5pi/4
    1.5:         [0,0,0,0,0,0,1,0,0,0],  # 3pi/2
    1.75:        [0,0,0,0,0,0,0,1,0,0],  # 7pi/4
    'Poly':      [0,0,0,0,0,0,0,0,1,0],  # polynomial with symbolic variables
    None:        [0,0,0,0,0,0,0,0,0,1]   # No angle
}

# Update ANGLE_ENCODING to map all pyzx.symbolic.Poly phases to "Poly"
def encode_phase(phase):
    if isinstance(phase, zx.symbolic.Poly):
        return ANGLE_ENCODING['Poly']
    elif phase==None:
        return ANGLE_ENCODING[None]
    elif isinstance(phase, Union[Fraction,int,float]):
        return ANGLE_ENCODING[phase%2]
    else:
        return ANGLE_ENCODING[None]
    
TYPE_DIM, PHASE_DIM, CONT_DIM = 5, 10, 4
IN_DIM = TYPE_DIM + PHASE_DIM + CONT_DIM