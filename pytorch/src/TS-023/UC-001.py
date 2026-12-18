import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import onnx_case, randn  # noqa: E402

# UC-001: pooling (see TS-023/README.md)

G = globals()
IMAGE = randn(23101, 2, 3, 6, 6)
WIDE = randn(23102, 1, 2, 5, 8)

onnx_case(G, "max_pool_2x2_stride_2", "MaxPool, kernel 2x2, stride 2", "MaxPool",
          feeds=[IMAGE], kernel_shape=[2, 2], strides=[2, 2])
onnx_case(G, "max_pool_3x3_stride_2_pad_1", "MaxPool, kernel 3x3, stride 2, padding 1", "MaxPool",
          feeds=[IMAGE], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
onnx_case(G, "max_pool_without_strides", "MaxPool without strides: the window moves by 1", "MaxPool",
          feeds=[IMAGE], kernel_shape=[2, 2])
onnx_case(G, "max_pool_rectangle", "MaxPool, kernel 3x2, stride 1x2, padding on the height only", "MaxPool",
          feeds=[WIDE], kernel_shape=[3, 2], strides=[1, 2], pads=[1, 0, 1, 0])
onnx_case(G, "max_pool_opset_13", "MaxPool at opset 13", "MaxPool", opset=13,
          feeds=[IMAGE], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])

onnx_case(G, "average_pool_2x2_stride_2", "AveragePool, kernel 2x2, stride 2", "AveragePool",
          feeds=[IMAGE], kernel_shape=[2, 2], strides=[2, 2])
onnx_case(G, "average_pool_padding_left_out", "AveragePool with padding: the padding is not counted", "AveragePool",
          feeds=[IMAGE], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
onnx_case(G, "average_pool_padding_counted", "AveragePool with count_include_pad", "AveragePool",
          feeds=[IMAGE], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], count_include_pad=1)
onnx_case(G, "average_pool_without_strides", "AveragePool without strides: the window moves by 1", "AveragePool",
          feeds=[WIDE], kernel_shape=[2, 3])
onnx_case(G, "average_pool_opset_13", "AveragePool at opset 13, with padding", "AveragePool", opset=13,
          feeds=[IMAGE], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])

onnx_case(G, "global_average_pool", "GlobalAveragePool, [N, C, H, W] to [N, C, 1, 1]", "GlobalAveragePool",
          feeds=[WIDE])
onnx_case(G, "global_max_pool", "GlobalMaxPool, [N, C, H, W] to [N, C, 1, 1]", "GlobalMaxPool", feeds=[WIDE])
onnx_case(G, "global_average_pool_1x1", "GlobalAveragePool of a 1x1 map", "GlobalAveragePool",
          feeds=[randn(23103, 2, 4, 1, 1)])
