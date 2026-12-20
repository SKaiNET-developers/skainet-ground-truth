import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, int64, onnx_case, randn  # noqa: E402

# UC-013: Floor, Ceil, and Slice with steps (see TS-023/README.md)

G = globals()

# Values on both sides of zero, with whole numbers and halves among them.
GRID = np.round(randn(25201, 3, 4, 5) * 8) / 4
# What rounding has to leave alone or treat with care: zeros of both signs, values next to a
# whole number, the first float without a fraction (2^23) and values beyond the range of an int.
EDGES = float32(0.0, -0.0, 0.5, -0.5, 0.99999994, -0.99999994, 1.0, -1.0, 2.5, -2.5,
                8388607.5, -8388607.5, 8388608.0, 3e9, -3e9, 1e30).reshape(4, 4)

for operator, name in [("Floor", "floor"), ("Ceil", "ceil")]:
    onnx_case(G, f"{name}_grid", f"{operator} of positive and negative values", operator, feeds=[GRID])
    onnx_case(G, f"{name}_edges", f"{operator} of zeros, values next to whole numbers and large values", operator,
              feeds=[EDGES])
    onnx_case(G, f"{name}_row", f"{operator} of one row", operator, feeds=[randn(25202, 7) * 3])
    onnx_case(G, f"{name}_opset_13", f"{operator} at opset 13", operator, opset=13, feeds=[GRID])

X = randn(25210, 2, 5, 6, 7)


def slice_case(name, description, starts, ends, axes, steps, opset=20, x=X):
    constants = {"starts": int64(*starts), "ends": int64(*ends), "axes": int64(*axes), "steps": int64(*steps)}
    onnx_case(G, name, description, "Slice", opset=opset, feeds=[x],
              node_inputs=["input_0", "starts", "ends", "axes", "steps"], constants=constants)


END = 9223372036854775807  # "to the end", as PyTorch exports x[..., 1::2]

slice_case("slice_step_on_last_axis", "Slice of the last axis from 1 to the end, every second element",
           [1], [END], [-1], [2])
slice_case("slice_step_on_first_axis", "Slice of axis 0 with step 2: the rest of the axes move as blocks",
           [0], [END], [0], [2])
slice_case("slice_step_on_inner_axis", "Slice of axis 2 with step 3, from 1 up to but not including 5",
           [1], [5], [2], [3])
slice_case("slice_steps_on_two_axes", "Slice with steps 2 and 3 on the axes 1 and 3", [0, 1], [5, 7], [1, 3], [2, 3])
slice_case("slice_step_and_plain_axis", "Slice with step 2 on axis 3 and step 1 on axis 1", [1, 0], [4, END],
           [1, 3], [1, 2])
slice_case("slice_step_negative_bounds", "Slice with step 2 between bounds counted from the end",
           [-6], [-1], [3], [2])
slice_case("slice_step_past_the_size", "Slice with a step larger than the axis: one element is left",
           [2], [END], [2], [10])
slice_case("slice_step_of_a_row", "Slice of a row with step 4", [1], [END], [0], [4], x=randn(25211, 11))
slice_case("slice_step_opset_13", "Slice with step 2 at opset 13", [0], [END], [2], [2], opset=13)
# Backwards: from the last element down to the first. -9223372036854775808 is "before the start".
slice_case("slice_backwards", "Slice of the last axis with step -1, the whole axis in reverse",
           [-1], [-9223372036854775808], [-1], [-1])
