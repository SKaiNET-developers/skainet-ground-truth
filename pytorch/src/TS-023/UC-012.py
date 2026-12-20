import os
import sys

import numpy as np
from onnx import TensorProto

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, mask, onnx_case, randn  # noqa: E402

# UC-012: comparisons, logic, Where and Cast to and from bool (see TS-023/README.md)

G = globals()

# Two grids that agree in about a third of their positions, so that Equal and the comparisons
# with "or equal" differ from the strict ones.
A = randn(25101, 4, 5)
B = np.where(mask(25102, 4, 5) & mask(25103, 4, 5) | mask(25104, 4, 5) & mask(25105, 4, 5), randn(25106, 4, 5), A)
B = B.astype(np.float32)
ROW = A[2].copy()
ZERO = {"value": float32(0.0)}
AGAINST_ZERO = ["input_0", "value"]

for operator, name in [("Greater", "greater"), ("GreaterOrEqual", "greater_or_equal"), ("Less", "less"),
                       ("LessOrEqual", "less_or_equal"), ("Equal", "equal")]:
    onnx_case(G, f"{name}_same_shape", f"{operator} of two grids of one shape", operator,
              feeds=[A, B], bool_result=True)
    onnx_case(G, f"{name}_row_against_grid", f"{operator} of a grid and a row that broadcasts", operator,
              feeds=[A, ROW], bool_result=True)
    onnx_case(G, f"{name}_stored_value", f"{operator} of a grid and one value the model stores", operator,
              feeds=[np.round(A)], node_inputs=AGAINST_ZERO, constants=ZERO, bool_result=True)
    onnx_case(G, f"{name}_opset_13", f"{operator} at opset 13", operator, opset=13,
              feeds=[A, B], bool_result=True)

P = mask(25110, 4, 5)
Q = mask(25111, 4, 5)
Q_ROW = mask(25112, 5)
STORED_MASK = {"stored": mask(25113, 4, 5)}

onnx_case(G, "not_grid", "Not of a boolean grid", "Not", feeds=[P], bool_feeds=[0], bool_result=True)
for operator, name in [("And", "and"), ("Or", "or"), ("Xor", "xor")]:
    onnx_case(G, f"{name}_same_shape", f"{operator} of two boolean grids", operator,
              feeds=[P, Q], bool_feeds=[0, 1], bool_result=True)
    onnx_case(G, f"{name}_row_against_grid", f"{operator} of a boolean grid and a row that broadcasts", operator,
              feeds=[P, Q_ROW], bool_feeds=[0, 1], bool_result=True)
    onnx_case(G, f"{name}_stored_mask", f"{operator} of a boolean grid and a mask the model stores", operator,
              feeds=[P], bool_feeds=[0], node_inputs=["input_0", "stored"], constants=STORED_MASK,
              bool_result=True)

onnx_case(G, "where_same_shape", "Where: a boolean condition picks from two grids", "Where",
          feeds=[P, A, B], bool_feeds=[0])
onnx_case(G, "where_condition_row", "Where with a condition row that broadcasts over two grids", "Where",
          feeds=[Q_ROW, A, B], bool_feeds=[0])
onnx_case(G, "where_stored_fill", "Where that fills the positions left out with one stored value", "Where",
          feeds=[P, A], bool_feeds=[0], node_inputs=["input_0", "input_1", "fill"],
          constants={"fill": float32(-1e9)})
onnx_case(G, "where_stored_mask", "Where with a mask the model stores", "Where",
          feeds=[A, B], node_inputs=["stored", "input_0", "input_1"], constants=STORED_MASK)
onnx_case(G, "where_all_broadcast", "Where: a column condition, a row and one value", "Where",
          feeds=[mask(25114, 4, 1), ROW, float32(2.5)], bool_feeds=[0])
onnx_case(G, "where_opset_13", "Where at opset 13", "Where", opset=13, feeds=[P, A, B], bool_feeds=[0])

# Cast to bool: every value other than zero is true, a fraction and a negative number included.
VALUES = float32(0.0, -0.0, 0.5, -2.0, 1.0, 1e-30, 3.0, 0.0).reshape(2, 4)
onnx_case(G, "cast_float_to_bool", "Cast of float32 to bool", "Cast", feeds=[VALUES], bool_result=True,
          to=TensorProto.BOOL)
onnx_case(G, "cast_bool_to_float", "Cast of bool to float32: true is 1, false is 0", "Cast",
          feeds=[P], bool_feeds=[0], to=TensorProto.FLOAT)
onnx_case(G, "cast_float_to_bool_opset_13", "Cast of float32 to bool at opset 13", "Cast", opset=13,
          feeds=[VALUES], bool_result=True, to=TensorProto.BOOL)
