import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, onnx_case, randn  # noqa: E402

# UC-002: shape operators and nearest-neighbour Resize (see TS-023/README.md)

G = globals()
BLOCK = randn(23201, 2, 3, 4, 5)
SMALL = randn(23202, 1, 2, 2, 3)

onnx_case(G, "flatten_default_axis", "Flatten with the default axis 1", "Flatten", feeds=[BLOCK])
onnx_case(G, "flatten_axis_0", "Flatten with axis 0: one row", "Flatten", feeds=[BLOCK], axis=0)
onnx_case(G, "flatten_axis_2", "Flatten with axis 2", "Flatten", feeds=[BLOCK], axis=2)
onnx_case(G, "flatten_negative_axis", "Flatten with axis -1", "Flatten", feeds=[BLOCK], axis=-1)
onnx_case(G, "flatten_last_axis", "Flatten with the axis after the last: one column", "Flatten", feeds=[BLOCK], axis=4)
onnx_case(G, "flatten_opset_13", "Flatten at opset 13", "Flatten", opset=13, feeds=[BLOCK], axis=3)

onnx_case(G, "identity", "Identity", "Identity", feeds=[BLOCK])
onnx_case(G, "dropout_inference", "Dropout at inference: the data passes through", "Dropout", feeds=[BLOCK])
onnx_case(G, "dropout_with_ratio", "Dropout with a ratio input, at inference", "Dropout",
          feeds=[BLOCK], node_inputs=["input_0", "ratio"], constants={"ratio": float32(0.5).reshape(())})

SCALES_2 = {"scales": float32(1, 1, 2, 2)}
onnx_case(G, "resize_nearest_2x", "Resize, nearest, 2x, default coordinate modes", "Resize",
          feeds=[SMALL], node_inputs=["input_0", "", "scales"], constants=SCALES_2, mode="nearest")
onnx_case(G, "resize_nearest_2x3", "Resize, nearest, 2x on the height and 3x on the width", "Resize",
          feeds=[SMALL], node_inputs=["input_0", "", "scales"], constants={"scales": float32(1, 1, 2, 3)},
          mode="nearest")
onnx_case(G, "resize_nearest_3x_as_pytorch", "Resize, nearest, 3x, asymmetric and floor as PyTorch exports it",
          "Resize", feeds=[SMALL], node_inputs=["input_0", "", "scales"], constants={"scales": float32(1, 1, 3, 3)},
          mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor")
onnx_case(G, "resize_nearest_pytorch_half_pixel", "Resize, nearest, 2x, pytorch_half_pixel", "Resize",
          feeds=[SMALL], node_inputs=["input_0", "", "scales"], constants=SCALES_2,
          mode="nearest", coordinate_transformation_mode="pytorch_half_pixel")
onnx_case(G, "resize_nearest_opset_13", "Resize, nearest, 2x, at opset 13", "Resize", opset=13,
          feeds=[SMALL], node_inputs=["input_0", "", "scales"], constants=SCALES_2, mode="nearest")
