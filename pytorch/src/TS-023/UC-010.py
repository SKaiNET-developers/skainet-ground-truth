import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import int64, onnx_case, randn  # noqa: E402

# UC-010: Expand, Tile, ReduceMax, ReduceMin, ArgMax, Sin, Cos and Sign (see TS-023/README.md)

G = globals()
X = randn(24001, 2, 3, 4, 5)
SHAPE = ["input_0", "shape"]

onnx_case(G, "expand_one_axis", "Expand of an axis of size 1", "Expand",
          feeds=[randn(24002, 2, 1, 4)], node_inputs=SHAPE, constants={"shape": int64(2, 3, 4)})
onnx_case(G, "expand_new_leading_axes", "Expand to a shape with more axes", "Expand",
          feeds=[randn(24003, 3, 1)], node_inputs=SHAPE, constants={"shape": int64(2, 2, 3, 4)})
onnx_case(G, "expand_shape_with_ones", "Expand where the shape has a 1: the data keeps its size there", "Expand",
          feeds=[randn(24004, 3, 4)], node_inputs=SHAPE, constants={"shape": int64(2, 1, 4)})
onnx_case(G, "expand_shorter_shape", "Expand by a shape with fewer axes than the data", "Expand",
          feeds=[randn(24005, 2, 1, 4)], node_inputs=SHAPE, constants={"shape": int64(3, 1)})
onnx_case(G, "expand_scalar", "Expand of one number to a matrix", "Expand",
          feeds=[randn(24006, 1)], node_inputs=SHAPE, constants={"shape": int64(3, 4)})
onnx_case(G, "expand_opset_13", "Expand at opset 13", "Expand", opset=13,
          feeds=[randn(24007, 1, 3, 1)], node_inputs=SHAPE, constants={"shape": int64(2, 3, 2)})

REPEATS = ["input_0", "repeats"]
onnx_case(G, "tile_last_axis", "Tile, twice along the last axis", "Tile",
          feeds=[randn(24008, 2, 3)], node_inputs=REPEATS, constants={"repeats": int64(1, 2)})
onnx_case(G, "tile_every_axis", "Tile along every axis", "Tile",
          feeds=[randn(24009, 2, 3, 2)], node_inputs=REPEATS, constants={"repeats": int64(2, 3, 2)})
onnx_case(G, "tile_once", "Tile with repeats of 1: the data itself", "Tile",
          feeds=[randn(24010, 2, 3)], node_inputs=REPEATS, constants={"repeats": int64(1, 1)})
onnx_case(G, "tile_opset_13", "Tile at opset 13", "Tile", opset=13,
          feeds=[randn(24011, 3, 2)], node_inputs=REPEATS, constants={"repeats": int64(3, 1)})

# ReduceMax and ReduceMin have their axes as an attribute up to opset 17 and as an input from 18.
AXES = ["input_0", "axes"]
for operator in ("ReduceMax", "ReduceMin"):
    lower = "reduce_max" if operator == "ReduceMax" else "reduce_min"
    onnx_case(G, f"{lower}_attribute_axes_opset_13", f"{operator} at opset 13, axes as attribute", operator,
              opset=13, feeds=[X], axes=[2, 3])
    onnx_case(G, f"{lower}_attribute_axes_opset_17", f"{operator} at opset 17, dimensions dropped", operator,
              opset=17, feeds=[X], axes=[1], keepdims=0)
    onnx_case(G, f"{lower}_input_axes_opset_18", f"{operator} at opset 18, axes as input", operator, opset=18,
              feeds=[X], node_inputs=AXES, constants={"axes": int64(-1)})
    onnx_case(G, f"{lower}_input_axes", f"{operator} at opset 20 over the axes 0 and 2, dimensions dropped", operator,
              feeds=[X], node_inputs=AXES, constants={"axes": int64(0, 2)}, keepdims=0)
    onnx_case(G, f"{lower}_no_axes", f"{operator} without axes: every axis", operator, feeds=[X])

# A fixed order of distinct values, so that no two are equal and the index is not a matter of ties.
DISTINCT = np.random.default_rng(24012).permutation(120).reshape(2, 3, 4, 5).astype(np.float32) - 60
onnx_case(G, "arg_max_default_axis", "ArgMax over axis 0, the default", "ArgMax", feeds=[DISTINCT],
          index_result=True)
onnx_case(G, "arg_max_axis_1", "ArgMax over axis 1", "ArgMax", feeds=[DISTINCT], index_result=True, axis=1)
onnx_case(G, "arg_max_last_axis_dropped", "ArgMax over the last axis, dimension dropped, as a classifier ends",
          "ArgMax", feeds=[DISTINCT], index_result=True, axis=-1, keepdims=0)
onnx_case(G, "arg_max_first_of_equal_values", "ArgMax with equal values: the first index", "ArgMax",
          feeds=[np.array([[1, 3, 3, 2], [5, 5, 5, 5], [0, -1, 0, -1]], dtype=np.float32)], index_result=True,
          axis=1)
onnx_case(G, "arg_max_opset_13", "ArgMax at opset 13", "ArgMax", opset=13, feeds=[DISTINCT], index_result=True,
          axis=2)

onnx_case(G, "sin", "Sin", "Sin", feeds=[X * 3])
onnx_case(G, "cos", "Cos", "Cos", feeds=[X * 3])
onnx_case(G, "sign", "Sign of negative, zero and positive values", "Sign",
          feeds=[np.array([-2.5, -1e-6, -0.0, 0.0, 1e-6, 3.0], dtype=np.float32)])
