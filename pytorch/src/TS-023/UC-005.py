import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, onnx_case, positive, randn  # noqa: E402

# UC-005: element-wise operators (see TS-023/README.md)

G = globals()
A = randn(23501, 2, 3, 4)
B = randn(23502, 2, 3, 4)
C = randn(23503, 2, 3, 4)
ROW = randn(23504, 4)           # broadcasts over the last axis
COLUMN = randn(23505, 3, 1)     # broadcasts over the last two axes

for operator in ("Max", "Min", "Sum"):
    lower = operator.lower()
    onnx_case(G, f"{lower}_two_inputs", f"{operator} of two inputs", operator, feeds=[A, B])
    onnx_case(G, f"{lower}_three_inputs", f"{operator} of three inputs", operator, feeds=[A, B, C])
    onnx_case(G, f"{lower}_one_input", f"{operator} of one input: the input itself", operator, feeds=[A])
    onnx_case(G, f"{lower}_broadcast", f"{operator} of three inputs of different shapes", operator,
              feeds=[A, ROW, COLUMN])

for operator in ("Add", "Sub", "Mul", "Div"):
    lower = operator.lower()
    other = positive(23506, 2, 3, 4) if operator == "Div" else B
    onnx_case(G, f"{lower}_same_shape", f"{operator} of two inputs of one shape", operator, feeds=[A, other])
    onnx_case(G, f"{lower}_broadcast", f"{operator} with the second input broadcast", operator,
              feeds=[A, positive(23507, 3, 1) if operator == "Div" else COLUMN])

onnx_case(G, "neg", "Neg", "Neg", feeds=[A])
onnx_case(G, "abs", "Abs", "Abs", feeds=[A])
onnx_case(G, "exp", "Exp", "Exp", feeds=[A])
onnx_case(G, "log", "Log of positive values", "Log", feeds=[positive(23508, 2, 3, 4)])
onnx_case(G, "sqrt", "Sqrt of positive values", "Sqrt", feeds=[positive(23509, 2, 3, 4)])
onnx_case(G, "pow_stored_exponent", "Pow with a stored exponent of 3", "Pow",
          feeds=[A], node_inputs=["input_0", "exponent"], constants={"exponent": float32(3).reshape(())})
