import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, onnx_case, positive, randn  # noqa: E402

# UC-006: the layers of a classifier, with stored weights (see TS-023/README.md)

G = globals()
FEATURES = randn(23601, 4, 6)
IMAGE = randn(23602, 2, 4, 7, 7)

onnx_case(G, "gemm_as_linear_layer", "Gemm as PyTorch exports a linear layer: transB and a bias", "Gemm",
          feeds=[FEATURES], node_inputs=["input_0", "weight", "bias"],
          constants={"weight": randn(23603, 3, 6), "bias": randn(23604, 3)}, transB=1)
onnx_case(G, "gemm_alpha_beta", "Gemm with alpha 0.5 and beta 2, nothing transposed", "Gemm",
          feeds=[FEATURES], node_inputs=["input_0", "weight", "bias"],
          constants={"weight": randn(23605, 6, 3), "bias": randn(23606, 3)}, alpha=0.5, beta=2.0)
onnx_case(G, "gemm_without_bias", "Gemm without a bias", "Gemm",
          feeds=[FEATURES], node_inputs=["input_0", "weight"], constants={"weight": randn(23607, 3, 6)}, transB=1)

onnx_case(G, "conv_3x3_padding_1", "Conv, kernel 3x3, padding 1, with a bias", "Conv",
          feeds=[IMAGE], node_inputs=["input_0", "weight", "bias"],
          constants={"weight": randn(23608, 5, 4, 3, 3), "bias": randn(23609, 5)},
          kernel_shape=[3, 3], pads=[1, 1, 1, 1])
onnx_case(G, "conv_stride_2", "Conv, kernel 3x3, stride 2, without a bias", "Conv",
          feeds=[IMAGE], node_inputs=["input_0", "weight"], constants={"weight": randn(23610, 6, 4, 3, 3)},
          kernel_shape=[3, 3], strides=[2, 2])
onnx_case(G, "conv_depthwise", "Conv with one group per channel", "Conv",
          feeds=[IMAGE], node_inputs=["input_0", "weight"], constants={"weight": randn(23611, 4, 1, 3, 3)},
          kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=4)
onnx_case(G, "conv_1x1", "Conv, kernel 1x1", "Conv",
          feeds=[IMAGE], node_inputs=["input_0", "weight", "bias"],
          constants={"weight": randn(23612, 8, 4, 1, 1), "bias": randn(23613, 8)})
onnx_case(G, "conv_1d", "Conv over one dimension, kernel 3, stride 2, padding 1", "Conv",
          feeds=[randn(23614, 2, 3, 11)], node_inputs=["input_0", "weight", "bias"],
          constants={"weight": randn(23615, 4, 3, 3), "bias": randn(23616, 4)},
          kernel_shape=[3], strides=[2], pads=[1, 1])

BATCH_NORM = {
    "scale": positive(23617, 4), "shift": randn(23618, 4),
    "stored_mean": randn(23619, 4), "stored_variance": positive(23620, 4),
}
BATCH_NORM_INPUTS = ["input_0", "scale", "shift", "stored_mean", "stored_variance"]
onnx_case(G, "batch_normalization", "BatchNormalization at inference", "BatchNormalization",
          feeds=[IMAGE], node_inputs=BATCH_NORM_INPUTS, constants=BATCH_NORM)
onnx_case(G, "batch_normalization_epsilon", "BatchNormalization with epsilon 0.1", "BatchNormalization",
          feeds=[IMAGE], node_inputs=BATCH_NORM_INPUTS, constants=BATCH_NORM, epsilon=0.1)
onnx_case(G, "batch_normalization_opset_13", "BatchNormalization at opset 13", "BatchNormalization", opset=13,
          feeds=[IMAGE], node_inputs=BATCH_NORM_INPUTS, constants=BATCH_NORM)

onnx_case(G, "clip_stored_bounds", "Clip with stored bounds -0.5 and 0.75", "Clip",
          feeds=[IMAGE], node_inputs=["input_0", "low", "high"],
          constants={"low": float32(-0.5).reshape(()), "high": float32(0.75).reshape(())})
onnx_case(G, "clip_relu6", "Clip to 0..6, as PyTorch exports ReLU6", "Clip",
          feeds=[IMAGE * 4], node_inputs=["input_0", "low", "high"],
          constants={"low": float32(0).reshape(()), "high": float32(6).reshape(())})
onnx_case(G, "clip_upper_bound_only", "Clip with an upper bound alone", "Clip",
          feeds=[IMAGE], node_inputs=["input_0", "", "high"], constants={"high": float32(0.25).reshape(())})
