import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, int64, onnx_case, randn  # noqa: E402

# UC-008: MatMul, ConvTranspose, Pad and LSTM (see TS-023/README.md)

G = globals()

onnx_case(G, "matmul_matrices", "MatMul of two matrices", "MatMul", feeds=[randn(23801, 3, 4), randn(23802, 4, 5)])
onnx_case(G, "matmul_batched", "MatMul of two batches of matrices", "MatMul",
          feeds=[randn(23803, 2, 3, 4), randn(23804, 2, 4, 5)])
onnx_case(G, "matmul_batch_by_matrix", "MatMul of a batch by one matrix", "MatMul",
          feeds=[randn(23805, 2, 6, 3, 4), randn(23806, 4, 5)])
onnx_case(G, "matmul_stored_weight", "MatMul by a stored weight, as PyTorch exports a linear layer without bias",
          "MatMul", feeds=[randn(23807, 2, 7, 4)], node_inputs=["input_0", "weight"],
          constants={"weight": randn(23808, 4, 6)})
onnx_case(G, "matmul_matrix_by_vector", "MatMul of a matrix by a vector", "MatMul",
          feeds=[randn(23809, 3, 4), randn(23810, 4)])

IMAGE = randn(23811, 2, 4, 5, 5)
WB = ["input_0", "weight", "bias"]
onnx_case(G, "conv_transpose_stride_2", "ConvTranspose, kernel 2x2, stride 2, with a bias", "ConvTranspose",
          feeds=[IMAGE], node_inputs=WB, constants={"weight": randn(23812, 4, 3, 2, 2), "bias": randn(23813, 3)},
          kernel_shape=[2, 2], strides=[2, 2])
onnx_case(G, "conv_transpose_padding", "ConvTranspose, kernel 3x3, stride 2, padding 1, without a bias",
          "ConvTranspose", feeds=[IMAGE], node_inputs=["input_0", "weight"],
          constants={"weight": randn(23814, 4, 6, 3, 3)}, kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
onnx_case(G, "conv_transpose_output_padding", "ConvTranspose with output_padding 1, as PyTorch exports a doubling",
          "ConvTranspose", feeds=[IMAGE], node_inputs=WB,
          constants={"weight": randn(23815, 4, 2, 3, 3), "bias": randn(23816, 2)},
          kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], output_padding=[1, 1])
onnx_case(G, "conv_transpose_stride_1", "ConvTranspose, kernel 3x3, stride 1", "ConvTranspose",
          feeds=[IMAGE], node_inputs=WB, constants={"weight": randn(23817, 4, 5, 3, 3), "bias": randn(23818, 5)})
onnx_case(G, "conv_transpose_1d", "ConvTranspose over one dimension, kernel 4, stride 2, padding 1", "ConvTranspose",
          feeds=[randn(23819, 2, 3, 9)], node_inputs=WB,
          constants={"weight": randn(23820, 3, 4, 4), "bias": randn(23821, 4)},
          kernel_shape=[4], strides=[2], pads=[1, 1])

PADS = ["input_0", "pads"]
onnx_case(G, "pad_zeros_same_on_both_sides", "Pad with zeros, 1 on the height and 2 on the width", "Pad",
          feeds=[IMAGE], node_inputs=PADS, constants={"pads": int64(0, 0, 1, 2, 0, 0, 1, 2)})
onnx_case(G, "pad_zeros_each_side_its_own", "Pad with zeros, a different amount on each side", "Pad",
          feeds=[IMAGE], node_inputs=PADS, constants={"pads": int64(0, 0, 1, 0, 0, 0, 2, 3)})
onnx_case(G, "pad_stored_zero_value", "Pad with a stored value of 0", "Pad",
          feeds=[IMAGE], node_inputs=["input_0", "pads", "value"],
          constants={"pads": int64(0, 0, 2, 2, 0, 0, 2, 2), "value": float32(0).reshape(())}, mode="constant")
onnx_case(G, "pad_reflect_last_axis", "Pad in reflect mode on the last axis, as an STFT front end does", "Pad",
          feeds=[randn(23822, 2, 1, 16)], node_inputs=PADS, constants={"pads": int64(0, 0, 4, 0, 0, 4)},
          mode="reflect")
onnx_case(G, "pad_opset_13", "Pad with zeros at opset 13", "Pad", opset=13,
          feeds=[IMAGE], node_inputs=PADS, constants={"pads": int64(0, 0, 1, 1, 0, 0, 1, 1)})

# LSTM: W is [1, 4 * hidden, input], R is [1, 4 * hidden, hidden], B is [1, 8 * hidden]; gates in the order i, o, f, c.
HIDDEN = 5
SEQUENCE = randn(23823, 6, 2, 3)  # [sequence, batch, input]
LSTM = {"W": randn(23824, 1, 4 * HIDDEN, 3) * 0.5, "R": randn(23825, 1, 4 * HIDDEN, HIDDEN) * 0.5,
        "B": randn(23826, 1, 8 * HIDDEN) * 0.5}
onnx_case(G, "lstm_every_step", "LSTM, the output of every step, from a zero state", "LSTM",
          feeds=[SEQUENCE], node_inputs=["input_0", "W", "R", "B"], constants=LSTM,
          node_outputs=["result"], hidden_size=HIDDEN)
onnx_case(G, "lstm_last_hidden_state", "LSTM, the hidden state after the last step", "LSTM",
          feeds=[SEQUENCE], node_inputs=["input_0", "W", "R", "B"], constants=LSTM,
          node_outputs=["", "result"], hidden_size=HIDDEN)
onnx_case(G, "lstm_last_cell_state", "LSTM, the cell state after the last step", "LSTM",
          feeds=[SEQUENCE], node_inputs=["input_0", "W", "R", "B"], constants=LSTM,
          node_outputs=["", "", "result"], hidden_size=HIDDEN)
onnx_case(G, "lstm_given_state", "LSTM that starts from a given hidden and cell state", "LSTM",
          feeds=[SEQUENCE, randn(23827, 1, 2, HIDDEN), randn(23828, 1, 2, HIDDEN)],
          node_inputs=["input_0", "W", "R", "B", "", "input_1", "input_2"], constants=LSTM,
          node_outputs=["result"], hidden_size=HIDDEN)
onnx_case(G, "lstm_without_bias", "LSTM without a bias", "LSTM",
          feeds=[SEQUENCE], node_inputs=["input_0", "W", "R"], constants={"W": LSTM["W"], "R": LSTM["R"]},
          node_outputs=["result"], hidden_size=HIDDEN)
