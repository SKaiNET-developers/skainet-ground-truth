import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import int64, onnx_case, randn  # noqa: E402

# UC-007: operators that move values without changing them (see TS-023/README.md)

G = globals()
X = randn(23701, 2, 3, 4, 5)
Y = randn(23702, 2, 3, 4, 5)
THIN = randn(23703, 2, 1, 4, 1)

onnx_case(G, "concat_axis_1", "Concat of two inputs on axis 1", "Concat", feeds=[X, Y], axis=1)
onnx_case(G, "concat_axis_0", "Concat of two inputs on axis 0", "Concat", feeds=[X, Y], axis=0)
onnx_case(G, "concat_negative_axis", "Concat of three inputs of different sizes on axis -1", "Concat",
          feeds=[X, randn(23704, 2, 3, 4, 2), Y], axis=-1)
onnx_case(G, "concat_one_input", "Concat of one input: the input itself", "Concat", feeds=[X], axis=2)
onnx_case(G, "concat_opset_13", "Concat at opset 13", "Concat", opset=13, feeds=[X, Y], axis=2)

onnx_case(G, "transpose_default", "Transpose without perm: the axes in reverse", "Transpose", feeds=[X])
onnx_case(G, "transpose_nchw_to_nhwc", "Transpose with perm 0, 2, 3, 1", "Transpose",
          feeds=[randn(23705, 2, 3, 4, 5)], perm=[0, 2, 3, 1])
onnx_case(G, "transpose_matrix", "Transpose of a matrix", "Transpose", feeds=[randn(23706, 3, 5)], perm=[1, 0])
onnx_case(G, "transpose_last_two", "Transpose of the last two of three axes", "Transpose",
          feeds=[randn(23707, 2, 3, 4)], perm=[0, 2, 1])

RESHAPE = ["input_0", "shape"]
onnx_case(G, "reshape_fixed", "Reshape to a stored shape", "Reshape",
          feeds=[X], node_inputs=RESHAPE, constants={"shape": int64(6, 20)})
onnx_case(G, "reshape_inferred_dimension", "Reshape with -1: the dimension is worked out", "Reshape",
          feeds=[X], node_inputs=RESHAPE, constants={"shape": int64(2, -1, 5)})
onnx_case(G, "reshape_copied_dimension", "Reshape with 0: the dimension of the input is kept", "Reshape",
          feeds=[X], node_inputs=RESHAPE, constants={"shape": int64(0, 0, -1)})
onnx_case(G, "reshape_to_vector", "Reshape to one dimension", "Reshape",
          feeds=[X], node_inputs=RESHAPE, constants={"shape": int64(-1)})
onnx_case(G, "reshape_opset_13", "Reshape at opset 13", "Reshape", opset=13,
          feeds=[X], node_inputs=RESHAPE, constants={"shape": int64(4, 30)})

AXES = ["input_0", "axes"]
onnx_case(G, "squeeze_one_axis", "Squeeze of axis 1", "Squeeze",
          feeds=[THIN], node_inputs=AXES, constants={"axes": int64(1)})
onnx_case(G, "squeeze_two_axes", "Squeeze of the axes 1 and -1", "Squeeze",
          feeds=[THIN], node_inputs=AXES, constants={"axes": int64(1, -1)})
onnx_case(G, "squeeze_without_axes", "Squeeze without axes: every axis of size 1", "Squeeze", feeds=[THIN])
onnx_case(G, "squeeze_opset_13", "Squeeze at opset 13", "Squeeze", opset=13,
          feeds=[THIN], node_inputs=AXES, constants={"axes": int64(3)})
onnx_case(G, "unsqueeze_front", "Unsqueeze at axis 0", "Unsqueeze",
          feeds=[randn(23708, 3, 4)], node_inputs=AXES, constants={"axes": int64(0)})
onnx_case(G, "unsqueeze_two_axes", "Unsqueeze at the axes 1 and 3 of the result", "Unsqueeze",
          feeds=[randn(23709, 3, 4)], node_inputs=AXES, constants={"axes": int64(1, 3)})
onnx_case(G, "unsqueeze_negative_axis", "Unsqueeze at axis -1", "Unsqueeze",
          feeds=[randn(23710, 3, 4)], node_inputs=AXES, constants={"axes": int64(-1)})
onnx_case(G, "unsqueeze_opset_13", "Unsqueeze at opset 13", "Unsqueeze", opset=13,
          feeds=[randn(23711, 3, 4)], node_inputs=AXES, constants={"axes": int64(2)})


def slice_case(name, description, starts, ends, axes=None, steps=None, opset=20):
    constants = {"starts": int64(*starts), "ends": int64(*ends)}
    inputs = ["input_0", "starts", "ends"]
    if axes is not None or steps is not None:
        inputs.append("axes" if axes is not None else "")
        if axes is not None:
            constants["axes"] = int64(*axes)
    if steps is not None:
        inputs.append("steps")
        constants["steps"] = int64(*steps)
    onnx_case(G, name, description, "Slice", opset=opset, feeds=[X], node_inputs=inputs, constants=constants)


slice_case("slice_one_axis", "Slice of axis 2, from 1 to 3", [1], [3], axes=[2])
slice_case("slice_two_axes", "Slice of the axes 1 and 3", [0, 2], [2, 5], axes=[1, 3])
slice_case("slice_without_axes", "Slice without axes: the first axes in order", [1, 1], [2, 3])
slice_case("slice_negative_bounds", "Slice with bounds counted from the end", [-3], [-1], axes=[-1])
slice_case("slice_end_past_the_size", "Slice with an end past the size, as PyTorch exports x[:, 1:]",
           [1], [9223372036854775807], axes=[1])
slice_case("slice_step_2", "Slice with step 2", [0], [5], axes=[3], steps=[2])
slice_case("slice_opset_13", "Slice at opset 13", [1], [4], axes=[3], opset=13)

for part, output in enumerate(["first", "second", "third"]):
    outputs = [f"part_{i}" for i in range(3)]
    outputs[part] = "result"
    onnx_case(G, f"split_sizes_{output}_part", f"Split of axis 3 into sizes 1, 3 and 1: the {output} part", "Split",
              feeds=[X], node_inputs=["input_0", "split"], constants={"split": int64(1, 3, 1)},
              node_outputs=outputs, axis=3)
onnx_case(G, "split_equal_parts", "Split of axis 2 into two equal parts, without sizes: the second part", "Split",
          feeds=[X], node_outputs=["part_0", "result"], axis=2, num_outputs=2)
onnx_case(G, "split_opset_13", "Split at opset 13 into two equal parts on axis 0: the first part", "Split", opset=13,
          feeds=[X], node_outputs=["result", "part_1"], axis=0)

INDEX = ["input_0", "index"]
onnx_case(G, "gather_one_index_axis_0", "Gather of one stored index on axis 0: the axis is dropped", "Gather",
          feeds=[X], node_inputs=INDEX, constants={"index": int64(1).reshape(())})
onnx_case(G, "gather_one_index_axis_2", "Gather of one stored index on axis 2", "Gather",
          feeds=[X], node_inputs=INDEX, constants={"index": int64(3).reshape(())}, axis=2)
onnx_case(G, "gather_negative_index", "Gather of the last element of the last axis", "Gather",
          feeds=[X], node_inputs=INDEX, constants={"index": int64(-1).reshape(())}, axis=-1)
