import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, int32, int64, onnx_case, randn  # noqa: E402

# UC-018: Round, ArgMin, ReduceProd, CumSum and Mod (see TS-023/README.md)

G = globals()

# --- Round: a half goes to the even neighbour ---

# Quarters on both sides of zero: every fourth value is a half.
GRID = np.round(randn(30001, 3, 4, 5) * 16) / 4
# Halves of both signs and parities, zeros of both signs, values next to a half, the largest
# float with a fraction (2^23 - 0.5), the first without (2^23), and values beyond an int.
EDGES = float32(0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 0.0, -0.0, 0.49999997, -0.49999997,
                0.50000006, 2.4999998, 8388607.5, -8388607.5, 8388608.0, 3e9, -3e9, 1e30).reshape(4, 5)

onnx_case(G, "round_grid", "Round of positive and negative values, a quarter of them halves", "Round", feeds=[GRID])
onnx_case(G, "round_edges", "Round of halves of both signs, zeros, values next to a half and large values", "Round",
          feeds=[EDGES])
onnx_case(G, "round_row", "Round of one row", "Round", feeds=[randn(30002, 9) * 3])
onnx_case(G, "round_opset_13", "Round at opset 13", "Round", opset=13, feeds=[GRID])

# --- ArgMin: the position of the smallest element, an int64 ---

# A fixed order of distinct values, so that the position is not a matter of ties.
DISTINCT = np.random.default_rng(30010).permutation(120).reshape(2, 3, 4, 5).astype(np.float32) - 60
TIES = float32(1, 3, 1, 2, 5, 5, 5, 5, 0, -1, 0, -1).reshape(3, 4)


def arg_min(name, description, feed=DISTINCT, opset=20, **attributes):
    onnx_case(G, f"arg_min_{name}", f"ArgMin {description}", "ArgMin", opset=opset, feeds=[feed],
              result_dtype=np.int64, **attributes)


arg_min("default_axis", "over axis 0, the default")
arg_min("axis_1", "over axis 1", axis=1)
arg_min("last_axis_dropped", "over the last axis, dimension dropped", axis=-1, keepdims=0)
arg_min("first_of_equal_values", "with equal values: the first position", feed=TIES, axis=1)
arg_min("row", "of one row", feed=randn(30011, 7), axis=0, keepdims=0)
arg_min("opset_13", "at opset 13", opset=13, axis=2)
arg_min("int32_values", "of int32 values", feed=int32(7, -3, 4, -3, 2147483647, -2147483648, 0, 5).reshape(2, 4),
        axis=1)
# The other end of a tie. A consumer that holds only the first position refuses the case.
arg_min("last_of_equal_values", "with equal values and select_last_index: the last position", feed=TIES, axis=1,
        select_last_index=1)

# --- ReduceProd: axes as an attribute up to opset 17, as an input from 18 ---

# Values around 1, so that a product of 120 of them stays in the range of a float32.
X = 1.0 + randn(30020, 2, 3, 4, 5) * 0.4
AXES = ["input_0", "axes"]
ZEROS = X.copy()
ZEROS[0, 1, 2, :] = 0.0
ZEROS[1, 0, 0, 3] = 0.0

onnx_case(G, "reduce_prod_attribute_axes_opset_13", "ReduceProd at opset 13, axes as attribute", "ReduceProd",
          opset=13, feeds=[X], axes=[2, 3])
onnx_case(G, "reduce_prod_attribute_axes_opset_17", "ReduceProd at opset 17, dimensions dropped", "ReduceProd",
          opset=17, feeds=[X], axes=[1], keepdims=0)
onnx_case(G, "reduce_prod_input_axes_opset_18", "ReduceProd at opset 18, axes as input", "ReduceProd", opset=18,
          feeds=[X], node_inputs=AXES, constants={"axes": int64(-1)})
onnx_case(G, "reduce_prod_input_axes", "ReduceProd at opset 20 over the axes 0 and 2, dimensions dropped",
          "ReduceProd", feeds=[X], node_inputs=AXES, constants={"axes": int64(0, 2)}, keepdims=0)
onnx_case(G, "reduce_prod_no_axes", "ReduceProd without axes: every axis", "ReduceProd", feeds=[X])
onnx_case(G, "reduce_prod_with_zeros", "ReduceProd of values with zeros among them", "ReduceProd", feeds=[ZEROS],
          node_inputs=AXES, constants={"axes": int64(3)})
onnx_case(G, "reduce_prod_negative_values", "ReduceProd of negative values: the sign follows their number",
          "ReduceProd", feeds=[randn(30021, 4, 5)], node_inputs=AXES, constants={"axes": int64(1)}, keepdims=0)
# 3037000500 * 3037000499 is just below 2^63: a product no float64 holds.
onnx_case(G, "reduce_prod_int64", "ReduceProd of an int64 tensor: products beyond a float64", "ReduceProd",
          feeds=[int64(3037000500, 2, -3, 3037000499, 0, 5, 1, -7, 11).reshape(3, 3)], node_inputs=AXES,
          constants={"axes": int64(0)})
onnx_case(G, "reduce_prod_int32", "ReduceProd of an int32 tensor over all axes, dimensions dropped", "ReduceProd",
          feeds=[int32(2, -3, 5, 7, 11, 13, 17, 19).reshape(2, 4)], keepdims=0)

# --- CumSum: the running sum along an axis the model stores ---

C = randn(30030, 2, 3, 4)
AXIS = ["input_0", "axis"]


def cum_sum(name, description, axis, feed=C, opset=20, **attributes):
    onnx_case(G, f"cum_sum_{name}", f"CumSum {description}", "CumSum", opset=opset, feeds=[feed], node_inputs=AXIS,
              constants={"axis": axis}, **attributes)


cum_sum("axis_0", "along axis 0", np.array(0, dtype=np.int64))
cum_sum("axis_1", "along axis 1", np.array(1, dtype=np.int64))
cum_sum("last_axis", "along the last axis, counted from the end", np.array(-1, dtype=np.int64))
cum_sum("int32_axis", "with its axis as an int32", np.array(2, dtype=np.int32))
cum_sum("axis_of_one_element", "with its axis as a tensor of one element", int64(1))
cum_sum("row", "of one row", np.array(0, dtype=np.int64), feed=randn(30031, 11))
cum_sum("opset_13", "at opset 13", np.array(1, dtype=np.int64), opset=13)
# 2^53 + 1 is the first integer a float64 does not hold.
cum_sum("int64", "of an int64 tensor: sums beyond a float64", np.array(1, dtype=np.int64),
        feed=int64(9007199254740993, 1, -2, 4611686018427387904, 4611686018427387903, -9223372036854775807,
                   7, 8, 9).reshape(3, 3))
cum_sum("int32", "of an int32 tensor", np.array(0, dtype=np.int64), feed=int32(1, -2, 3, 2147483000, 600, -47).reshape(3, 2))
# The two other forms of the operator. A consumer that holds only the plain one refuses them.
cum_sum("reverse", "from the end of the axis", np.array(1, dtype=np.int64), reverse=1)
cum_sum("exclusive", "without the element itself", np.array(1, dtype=np.int64), exclusive=1)

# --- Mod: the remainder with the sign of the divisor, or with fmod=1 of the dividend ---

# Every pair of signs, a dividend that is a multiple, and one smaller than the divisor.
A = int64(7, -7, 7, -7, 6, -6, 2, -2, 0, 9007199254740993, -9007199254740993, 9223372036854775807)
B = int64(3, 3, -3, -3, 3, -3, 5, 5, 4, 2, 2, -10)
FA = float32(7.0, -7.0, 7.0, -7.0, 5.5, -5.5, 6.0, -6.0, 0.25, -0.25, 1e10, -1e10).reshape(3, 4)
FB = float32(3.0, 3.0, -3.0, -3.0, 2.0, 2.0, 3.0, -3.0, 1.0, 1.0, 7.0, 7.0).reshape(3, 4)

onnx_case(G, "mod_int64", "Mod of int64 values: the sign of the divisor", "Mod", feeds=[A, B])
# With fmod, ONNX Runtime computes an integer remainder in float64: (2^53 + 1) mod 2 comes out
# as 0. The case therefore stays within 2^53, where the reference is the true remainder.
A_FMOD = int64(7, -7, 7, -7, 6, -6, 2, -2, 0, 9007199254740991, -9007199254740991, 4503599627370497)
onnx_case(G, "mod_int64_fmod", "Mod of int64 values with fmod: the sign of the dividend", "Mod",
          feeds=[A_FMOD, B], fmod=1)
onnx_case(G, "mod_int32", "Mod of int32 values", "Mod",
          feeds=[int32(7, -7, 7, -7, 2147483647, -2147483648), int32(3, 3, -3, -3, 10, 10)])
onnx_case(G, "mod_int32_fmod", "Mod of int32 values with fmod", "Mod",
          feeds=[int32(7, -7, 7, -7, 2147483647, -2147483647), int32(3, 3, -3, -3, 10, 10)], fmod=1)
onnx_case(G, "mod_float_fmod", "Mod of float values, which the standard allows with fmod only", "Mod",
          feeds=[FA, FB], fmod=1)
onnx_case(G, "mod_float_fmod_random", "Mod of random float values with fmod", "Mod",
          feeds=[randn(30040, 4, 5) * 10, randn(30041, 4, 5) + float32(3.0)], fmod=1)
onnx_case(G, "mod_row_against_grid", "Mod of a grid by a row", "Mod",
          feeds=[A.reshape(3, 4), int64(3, -3, 5, -7)])
onnx_case(G, "mod_grid_against_scalar", "Mod of a grid by one value the model stores", "Mod",
          feeds=[A.reshape(3, 4)], node_inputs=["input_0", "divisor"], constants={"divisor": np.array(-4, dtype=np.int64)})
onnx_case(G, "mod_float_fmod_broadcast", "Mod of a float grid by a column with fmod", "Mod",
          feeds=[FA, float32(2.0, -2.5, 3.0).reshape(3, 1)], fmod=1)
onnx_case(G, "mod_opset_13", "Mod at opset 13", "Mod", opset=13, feeds=[A, B])
