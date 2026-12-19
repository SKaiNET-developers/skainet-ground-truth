import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import onnx_case, positive, randn  # noqa: E402

# UC-009: the operators of a transformer block (see TS-023/README.md)

G = globals()
TOKENS = randn(23901, 2, 5, 8) * 2   # [batch, sequence, features]
IMAGE = randn(23902, 2, 3, 4, 4)

onnx_case(G, "erf", "Erf", "Erf", feeds=[TOKENS])
onnx_case(G, "erf_opset_13", "Erf at opset 13", "Erf", opset=13, feeds=[TOKENS])
onnx_case(G, "reciprocal", "Reciprocal of positive values", "Reciprocal", feeds=[positive(23903, 2, 5, 8)])
onnx_case(G, "reciprocal_negative", "Reciprocal of negative values", "Reciprocal", feeds=[-positive(23904, 3, 4)])

onnx_case(G, "gelu_exact", "Gelu, the exact form with erf, the default", "Gelu", feeds=[TOKENS])
onnx_case(G, "gelu_none", "Gelu with approximate none", "Gelu", feeds=[TOKENS], approximate="none")
onnx_case(G, "gelu_tanh", "Gelu with approximate tanh", "Gelu", feeds=[TOKENS], approximate="tanh")

onnx_case(G, "log_softmax_default_axis", "LogSoftmax over the last axis, the default", "LogSoftmax", feeds=[TOKENS])
onnx_case(G, "log_softmax_axis_1", "LogSoftmax over axis 1 of three", "LogSoftmax", feeds=[TOKENS], axis=1)
onnx_case(G, "log_softmax_axis_0", "LogSoftmax over axis 0", "LogSoftmax", feeds=[TOKENS], axis=0)
onnx_case(G, "log_softmax_opset_13", "LogSoftmax at opset 13 over axis -2", "LogSoftmax", opset=13,
          feeds=[TOKENS], axis=-2)

# LayerNormalization exists from opset 17.
NORM = ["input_0", "scale", "bias"]
onnx_case(G, "layer_normalization_last_axis", "LayerNormalization over the last axis, as a transformer uses it",
          "LayerNormalization", feeds=[TOKENS], node_inputs=NORM,
          constants={"scale": positive(23905, 8), "bias": randn(23906, 8)})
onnx_case(G, "layer_normalization_without_bias", "LayerNormalization with a scale and no bias",
          "LayerNormalization", feeds=[TOKENS], node_inputs=["input_0", "scale"],
          constants={"scale": positive(23907, 8)})
onnx_case(G, "layer_normalization_epsilon", "LayerNormalization with epsilon 0.1", "LayerNormalization",
          feeds=[TOKENS], node_inputs=NORM, constants={"scale": positive(23908, 8), "bias": randn(23909, 8)},
          epsilon=0.1)
onnx_case(G, "layer_normalization_axis_1", "LayerNormalization over the axes 1 to 3 of an image",
          "LayerNormalization", feeds=[IMAGE], node_inputs=NORM,
          constants={"scale": positive(23910, 3, 4, 4), "bias": randn(23911, 3, 4, 4)}, axis=1)
onnx_case(G, "layer_normalization_axis_minus_2", "LayerNormalization over the last two axes", "LayerNormalization",
          feeds=[IMAGE], node_inputs=NORM,
          constants={"scale": positive(23912, 4, 4), "bias": randn(23913, 4, 4)}, axis=-2)
onnx_case(G, "layer_normalization_opset_17", "LayerNormalization at opset 17, the version that added it",
          "LayerNormalization", opset=17, feeds=[TOKENS], node_inputs=NORM,
          constants={"scale": positive(23914, 8), "bias": randn(23915, 8)})
