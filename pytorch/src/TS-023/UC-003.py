import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import int64, onnx_case, randn  # noqa: E402

# UC-003: ReduceMean and ReduceSum, in both forms of their axes (see TS-023/README.md)

G = globals()
X = randn(23301, 2, 3, 4, 5)
WITH_AXES = ["input_0", "axes"]

# ReduceMean has its axes as an attribute up to opset 17 and as an input from opset 18.
onnx_case(G, "reduce_mean_attribute_axes_opset_13", "ReduceMean at opset 13, axes as attribute", "ReduceMean",
          opset=13, feeds=[X], axes=[2, 3])
onnx_case(G, "reduce_mean_attribute_axes_opset_17", "ReduceMean at opset 17, axes as attribute, dimensions dropped",
          "ReduceMean", opset=17, feeds=[X], axes=[1], keepdims=0)
onnx_case(G, "reduce_mean_attribute_negative_axis", "ReduceMean at opset 17 over the last axis, given as -1",
          "ReduceMean", opset=17, feeds=[X], axes=[-1])
onnx_case(G, "reduce_mean_attribute_no_axes", "ReduceMean at opset 17 without axes: every axis", "ReduceMean",
          opset=17, feeds=[X])
onnx_case(G, "reduce_mean_input_axes_opset_18", "ReduceMean at opset 18, axes as input", "ReduceMean", opset=18,
          feeds=[X], node_inputs=WITH_AXES, constants={"axes": int64(2, 3)})
onnx_case(G, "reduce_mean_input_axes", "ReduceMean at opset 20, axes as input, dimensions dropped", "ReduceMean",
          feeds=[X], node_inputs=WITH_AXES, constants={"axes": int64(0, 2)}, keepdims=0)
onnx_case(G, "reduce_mean_input_negative_axes", "ReduceMean at opset 20 over the axes -1 and -3", "ReduceMean",
          feeds=[X], node_inputs=WITH_AXES, constants={"axes": int64(-1, -3)})
onnx_case(G, "reduce_mean_no_axes", "ReduceMean at opset 20 without axes: every axis", "ReduceMean", feeds=[X])
onnx_case(G, "reduce_mean_no_axes_dropped", "ReduceMean at opset 20 without axes, dimensions dropped: one number",
          "ReduceMean", feeds=[X], keepdims=0)
onnx_case(G, "reduce_mean_noop_with_empty_axes", "ReduceMean with noop_with_empty_axes and empty axes: nothing is reduced",
          "ReduceMean", feeds=[X], node_inputs=WITH_AXES, constants={"axes": int64()}, noop_with_empty_axes=1)

# ReduceSum has had its axes as an input since opset 13.
onnx_case(G, "reduce_sum_opset_13", "ReduceSum at opset 13, axes as input", "ReduceSum", opset=13,
          feeds=[X], node_inputs=WITH_AXES, constants={"axes": int64(1, 3)})
onnx_case(G, "reduce_sum_dropped", "ReduceSum at opset 20, dimensions dropped", "ReduceSum",
          feeds=[X], node_inputs=WITH_AXES, constants={"axes": int64(0)}, keepdims=0)
onnx_case(G, "reduce_sum_no_axes", "ReduceSum without axes: every axis", "ReduceSum", feeds=[X])
