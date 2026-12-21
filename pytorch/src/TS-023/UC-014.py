import os
import sys

import numpy as np
from onnx import TensorProto

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, int32, int64, mask, onnx_case  # noqa: E402

# UC-014: integer tensors through the operators that read and give them (see TS-023/README.md)

G = globals()

P24 = 2 ** 24  # the first whole number a float32 cannot tell from its neighbour is P24 + 1
P31 = 2 ** 31  # beyond an int32
P53 = 2 ** 53  # the first whole number a float64 cannot tell from its neighbour is P53 + 1

# Values a float32, an int32 and a float64 would round or cut.
A = int64(P24 + 1, -(P24 + 1), P31, -P31 - 1, P53 + 1, -(P53 + 1), 7, -7, 0, 1, -1, 123_456_789_012).reshape(3, 4)
B = int64(1, -1, P31, 5, 2, -2, -7, P53 + 1, 0, P24 + 1, -1, 3).reshape(3, 4)
ROW = int64(P53, -P53, 1, -1)
# Pairs that are equal as float32 and differ as integers, next to pairs that are equal.
NEAR = int64(P24, P24 + 1, P53, P53 + 1, -P24 - 1, -P24, 5, 5, P53 + 1, P53 + 1, 0, -1).reshape(3, 4)
NEAR_OTHER = int64(P24 + 1, P24 + 1, P53 + 1, P53, -P24, -P24, 5, 6, P53 + 1, P53 + 2, 0, 0).reshape(3, 4)
SMALL = int64(3, -4, 5, 0, -1, 12, 7, -9, 2, 100, -100, 6).reshape(3, 4)
I32 = int32(2 ** 31 - 1, -(2 ** 31), P24 + 1, -(P24 + 1), 0, 9).reshape(2, 3)

# Arithmetic. No case overflows: what an overflow gives is not part of the standard.
onnx_case(G, "add_int64", "Add of int64 tensors with values beyond a float64", "Add", feeds=[A, B])
onnx_case(G, "add_int64_stored_row", "Add of an int64 tensor and a stored row that broadcasts", "Add", feeds=[A],
          node_inputs=["input_0", "row"], constants={"row": ROW})
onnx_case(G, "add_int32", "Add of int32 tensors", "Add", feeds=[I32 // 2, I32 // 2])
onnx_case(G, "sub_int64", "Sub of int64 tensors", "Sub", feeds=[A, B])
onnx_case(G, "mul_int64", "Mul of int64 tensors: products beyond a float64", "Mul", feeds=[A, SMALL])
onnx_case(G, "div_int64", "Div of int64 tensors: the quotient is cut toward zero", "Div",
          feeds=[A, int64(2, 2, -3, 3, 2, 2, 2, 2, 5, -1, 4, -1000).reshape(3, 4)])
onnx_case(G, "neg_int64", "Neg of an int64 tensor", "Neg", feeds=[A])
onnx_case(G, "abs_int64", "Abs of an int64 tensor", "Abs", feeds=[A])
onnx_case(G, "sign_int64", "Sign of an int64 tensor", "Sign", feeds=[A])
onnx_case(G, "max_int64", "Max of two int64 tensors that are equal as floats", "Max", feeds=[NEAR, NEAR_OTHER])
onnx_case(G, "min_int64", "Min of two int64 tensors that are equal as floats", "Min", feeds=[NEAR, NEAR_OTHER])
onnx_case(G, "clip_int64", "Clip of an int64 tensor between stored int64 bounds beyond a float32", "Clip",
          feeds=[A], node_inputs=["input_0", "low", "high"],
          constants={"low": np.array(-(P24 + 1), dtype=np.int64), "high": np.array(P53 + 1, dtype=np.int64)})

# Comparisons: equal as floats, different as integers.
for operator in ["Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual"]:
    onnx_case(G, f"{operator.lower()}_int64", f"{operator} of int64 tensors that differ beyond a float32",
              operator, feeds=[NEAR, NEAR_OTHER], bool_result=True)
onnx_case(G, "equal_int32", "Equal of int32 tensors", "Equal", feeds=[I32, np.flip(I32, axis=1).copy()],
          bool_result=True)
onnx_case(G, "where_int64", "Where between two int64 tensors", "Where", feeds=[mask(26001, 3, 4), A, B],
          bool_feeds=[0], result_dtype=np.int64)

# Reductions.
onnx_case(G, "reduce_sum_int64", "ReduceSum of an int64 tensor over axis 1: sums beyond a float64", "ReduceSum",
          feeds=[A], node_inputs=["input_0", "axes"], constants={"axes": int64(1)})
onnx_case(G, "reduce_sum_int64_all", "ReduceSum of an int64 tensor over all axes, dimensions dropped", "ReduceSum",
          feeds=[NEAR], keepdims=0)
onnx_case(G, "reduce_max_int64", "ReduceMax of an int64 tensor over axis 1", "ReduceMax", feeds=[NEAR],
          node_inputs=["input_0", "axes"], constants={"axes": int64(1)})
onnx_case(G, "reduce_min_int64", "ReduceMin of an int64 tensor over axis 0, dimension dropped", "ReduceMin",
          feeds=[NEAR], node_inputs=["input_0", "axes"], constants={"axes": int64(0)}, keepdims=0)

# Conversions.
FRACTIONS = float32(2.9, -2.9, 0.5, -0.5, -0.0, 3e9, -3e9, 1e18, 16_777_216.0, 123.0, -1.0, 0.99).reshape(3, 4)
onnx_case(G, "cast_int64_to_float", "Cast of int64 to float: the nearest float", "Cast", feeds=[A],
          result_dtype=np.float32, to=TensorProto.FLOAT)
onnx_case(G, "cast_float_to_int64", "Cast of float to int64: the fraction is dropped, toward zero", "Cast",
          feeds=[FRACTIONS], result_dtype=np.int64, to=TensorProto.INT64)
onnx_case(G, "cast_int32_to_int64", "Cast of int32 to int64: every value is kept", "Cast", feeds=[I32],
          result_dtype=np.int64, to=TensorProto.INT64)
onnx_case(G, "cast_int64_to_int32", "Cast of int64 values that fit to int32", "Cast",
          feeds=[int64(2 ** 31 - 1, -(2 ** 31), P24 + 1, 0, -1, 7)], result_dtype=np.int32, to=TensorProto.INT32)
onnx_case(G, "cast_int64_to_bool", "Cast of int64 to bool: true for every value but 0", "Cast",
          feeds=[int64(0, 1, -1, P53 + 1, 0, 2)], bool_result=True, to=TensorProto.BOOL)
onnx_case(G, "cast_bool_to_int64", "Cast of bool to int64: true is 1", "Cast", feeds=[mask(26002, 2, 5)],
          bool_feeds=[0], result_dtype=np.int64, to=TensorProto.INT64)

# Moving values: nothing is computed, every integer has to arrive as it was.
onnx_case(G, "concat_int64", "Concat of int64 tensors on axis 0", "Concat", feeds=[A, B], axis=0)
onnx_case(G, "reshape_int64", "Reshape of an int64 tensor", "Reshape", feeds=[A], node_inputs=["input_0", "shape"],
          constants={"shape": int64(2, -1)})
onnx_case(G, "transpose_int64", "Transpose of an int64 tensor", "Transpose", feeds=[A], perm=[1, 0])
onnx_case(G, "slice_int64", "Slice of an int64 tensor with a step", "Slice", feeds=[A],
          node_inputs=["input_0", "starts", "ends", "axes", "steps"],
          constants={"starts": int64(1), "ends": int64(4), "axes": int64(1), "steps": int64(2)})
onnx_case(G, "unsqueeze_int64", "Unsqueeze of an int64 tensor", "Unsqueeze", feeds=[A],
          node_inputs=["input_0", "axes"], constants={"axes": int64(0, 3)})
onnx_case(G, "squeeze_int64", "Squeeze of an int64 tensor", "Squeeze", feeds=[A.reshape(1, 3, 1, 4)],
          node_inputs=["input_0", "axes"], constants={"axes": int64(0, 2)})
onnx_case(G, "expand_int64", "Expand of an int64 row", "Expand", feeds=[ROW], node_inputs=["input_0", "shape"],
          constants={"shape": int64(3, 4)})
onnx_case(G, "tile_int64", "Tile of an int64 tensor", "Tile", feeds=[A], node_inputs=["input_0", "repeats"],
          constants={"repeats": int64(2, 1)})
onnx_case(G, "identity_int64", "Identity of an int64 tensor", "Identity", feeds=[A])

# Indices given at run time.
ROWS = float32(*range(20)).reshape(5, 4) / 4
onnx_case(G, "gather_rows_by_int64", "Gather of rows by int64 indices given at run time", "Gather",
          feeds=[ROWS, int64(4, 0, 0, 2)], result_dtype=np.float32)
onnx_case(G, "gather_rows_by_int32", "Gather of rows by int32 indices given at run time", "Gather",
          feeds=[ROWS, int32(1, 3, 1)], result_dtype=np.float32)
onnx_case(G, "gather_rows_by_index_grid", "Gather of rows by a grid of int64 indices: the grid takes the place "
          "of the axis", "Gather", feeds=[ROWS, int64(0, 4, 2, 2, 1, 3).reshape(2, 3)], result_dtype=np.float32)
onnx_case(G, "gather_int64_rows", "Gather of rows of an int64 tensor", "Gather", feeds=[A, int64(2, 0)])

# ONNX Runtime has no Relu and no ArgMax of int64 values, so the suite has no case of them.
