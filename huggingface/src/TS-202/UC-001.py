import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_case import case

LOCAL = {"tokens": 258, "head_dim": 8, "window": 256}
PACKED = {"tokens": 8, "head_dim": 8, "state": 3, "first": 2, "second": 3, "marker": 1}
CHANGED = {**PACKED, "marker": 4}


@Executable("d1 causal window and first two evictions", op_type="d1_sliding_attention", op_params=LOCAL)
def window_boundary():
    return case(LOCAL)


@Executable("d1 shared state and two questions", op_type="d1_set_attention", op_params=PACKED)
def question_isolation():
    return case(PACKED)


@Executable("d1 changed second question values", op_type="d1_set_attention", op_params=CHANGED)
def question_changed():
    return case(CHANGED)
