import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import onnx_case, randn  # noqa: E402

# UC-011: InstanceNormalization and GRU (see TS-023/README.md)

G = globals()

# InstanceNormalization: one mean and variance per sample and channel; scale and B have one value per channel.
NORM = ["input_0", "scale", "bias"]
PER_CHANNEL = {"scale": randn(24101, 3), "bias": randn(24102, 3)}
IMAGE = randn(24103, 2, 3, 4, 5)
onnx_case(G, "instance_normalization_image", "InstanceNormalization of an image", "InstanceNormalization",
          feeds=[IMAGE], node_inputs=NORM, constants=PER_CHANNEL)
onnx_case(G, "instance_normalization_epsilon", "InstanceNormalization with epsilon 0.1", "InstanceNormalization",
          feeds=[IMAGE], node_inputs=NORM, constants=PER_CHANNEL, epsilon=0.1)
onnx_case(G, "instance_normalization_sequence", "InstanceNormalization with one spatial axis",
          "InstanceNormalization", feeds=[randn(24104, 2, 3, 7)], node_inputs=NORM, constants=PER_CHANNEL)
onnx_case(G, "instance_normalization_volume", "InstanceNormalization with three spatial axes",
          "InstanceNormalization", feeds=[randn(24105, 1, 3, 2, 4, 5)], node_inputs=NORM, constants=PER_CHANNEL)
onnx_case(G, "instance_normalization_opset_13", "InstanceNormalization at opset 13", "InstanceNormalization",
          opset=13, feeds=[IMAGE], node_inputs=NORM, constants=PER_CHANNEL)

# GRU: W is [1, 3 * hidden, input], R is [1, 3 * hidden, hidden], B is [1, 6 * hidden]; gates in the order z, r, h.
HIDDEN = 5
SEQUENCE = randn(24106, 6, 2, 3)  # [sequence, batch, input]
GRU = {"W": randn(24107, 1, 3 * HIDDEN, 3) * 0.5, "R": randn(24108, 1, 3 * HIDDEN, HIDDEN) * 0.5,
       "B": randn(24109, 1, 6 * HIDDEN) * 0.5}
WRB = ["input_0", "W", "R", "B"]
onnx_case(G, "gru_every_step", "GRU, the output of every step, from a zero state", "GRU",
          feeds=[SEQUENCE], node_inputs=WRB, constants=GRU, node_outputs=["result"], hidden_size=HIDDEN)
onnx_case(G, "gru_last_hidden_state", "GRU, the hidden state after the last step", "GRU",
          feeds=[SEQUENCE], node_inputs=WRB, constants=GRU, node_outputs=["", "result"], hidden_size=HIDDEN)
onnx_case(G, "gru_linear_before_reset", "GRU with linear_before_reset 1, as PyTorch exports it", "GRU",
          feeds=[SEQUENCE], node_inputs=WRB, constants=GRU, node_outputs=["result"], hidden_size=HIDDEN,
          linear_before_reset=1)
onnx_case(G, "gru_linear_before_reset_last_hidden_state",
          "GRU with linear_before_reset 1, the hidden state after the last step", "GRU",
          feeds=[SEQUENCE], node_inputs=WRB, constants=GRU, node_outputs=["", "result"], hidden_size=HIDDEN,
          linear_before_reset=1)
onnx_case(G, "gru_given_state", "GRU that starts from a given hidden state", "GRU",
          feeds=[SEQUENCE, randn(24110, 1, 2, HIDDEN)], node_inputs=["input_0", "W", "R", "B", "", "input_1"],
          constants=GRU, node_outputs=["result"], hidden_size=HIDDEN)
onnx_case(G, "gru_without_bias", "GRU without a bias", "GRU",
          feeds=[SEQUENCE], node_inputs=["input_0", "W", "R"], constants={"W": GRU["W"], "R": GRU["R"]},
          node_outputs=["result"], hidden_size=HIDDEN)
onnx_case(G, "gru_opset_13", "GRU at opset 13", "GRU", opset=13,
          feeds=[SEQUENCE], node_inputs=WRB, constants=GRU, node_outputs=["result"], hidden_size=HIDDEN,
          linear_before_reset=1)
