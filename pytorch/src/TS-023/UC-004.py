import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, onnx_case, randn  # noqa: E402

# UC-004: activations (see TS-023/README.md)

G = globals()
# Values on both sides of every point where a hard activation changes its formula.
EDGES = np.array([-4, -3.0001, -3, -2.5, -1, -1e-3, 0, 1e-3, 1, 2.5, 3, 3.0001, 4], dtype=np.float32)
IMAGE = randn(23401, 2, 3, 4, 4) * 2

onnx_case(G, "hard_sigmoid_default", "HardSigmoid with alpha 0.2 and beta 0.5", "HardSigmoid", feeds=[EDGES])
onnx_case(G, "hard_sigmoid_alpha_beta", "HardSigmoid with alpha 0.5 and beta 0.25", "HardSigmoid",
          feeds=[EDGES], alpha=0.5, beta=0.25)
onnx_case(G, "hard_swish", "HardSwish at the points where its formula changes", "HardSwish", feeds=[EDGES])
onnx_case(G, "hard_swish_opset_14", "HardSwish at opset 14, the version that added it", "HardSwish", opset=14,
          feeds=[IMAGE])
onnx_case(G, "elu_default", "Elu with alpha 1", "Elu", feeds=[IMAGE])
onnx_case(G, "elu_alpha", "Elu with alpha 0.3", "Elu", feeds=[IMAGE], alpha=0.3)
onnx_case(G, "leaky_relu_default", "LeakyRelu with alpha 0.01", "LeakyRelu", feeds=[IMAGE])
onnx_case(G, "leaky_relu_alpha", "LeakyRelu with alpha 0.2", "LeakyRelu", feeds=[IMAGE], alpha=0.2)
onnx_case(G, "relu", "Relu", "Relu", feeds=[IMAGE])
onnx_case(G, "sigmoid", "Sigmoid", "Sigmoid", feeds=[IMAGE])
onnx_case(G, "tanh", "Tanh", "Tanh", feeds=[IMAGE])

onnx_case(G, "prelu_slope_per_channel", "PRelu, one stored slope per channel, shape [C, 1, 1]", "PRelu",
          feeds=[IMAGE], node_inputs=["input_0", "slope"], constants={"slope": float32(0.1, 0.25, 0.5).reshape(3, 1, 1)})
onnx_case(G, "prelu_one_slope", "PRelu, one stored slope for every value", "PRelu",
          feeds=[IMAGE], node_inputs=["input_0", "slope"], constants={"slope": float32(0.2)})
onnx_case(G, "prelu_slope_as_input", "PRelu, the slope is an input of the model", "PRelu",
          feeds=[IMAGE, float32(0.3, 0.6, 0.9).reshape(3, 1, 1)])

LOGITS = randn(23402, 2, 3, 4) * 3
onnx_case(G, "softmax_default_axis", "Softmax over the last axis, the default from opset 13", "Softmax",
          feeds=[LOGITS])
onnx_case(G, "softmax_axis_1", "Softmax over axis 1 of three", "Softmax", feeds=[LOGITS], axis=1)
onnx_case(G, "softmax_axis_0", "Softmax over axis 0", "Softmax", feeds=[LOGITS], axis=0)
onnx_case(G, "softmax_opset_13", "Softmax at opset 13 over axis -2", "Softmax", opset=13, feeds=[LOGITS], axis=-2)
