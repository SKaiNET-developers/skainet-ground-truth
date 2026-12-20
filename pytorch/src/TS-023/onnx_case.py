import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from gt.core import Executable

# Shared by the UC files of TS-023 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.

# The file format version written into every model. It says how the file is laid out, not
# which operators it may use; that is the opset of the case.
IR_VERSION = 8
NODE = "node"
RESULT = "result"


def randn(seed, *shape):
    """Float32 values of a normal distribution, the same on every run."""
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def positive(seed, *shape):
    """Float32 values in [0.1, 4.1), for operators that need a positive input."""
    return (np.random.default_rng(seed).random(shape) * 4 + 0.1).astype(np.float32)


def int64(*values):
    return np.array(values, dtype=np.int64)


def float32(*values):
    return np.array(values, dtype=np.float32)


def mask(seed, *shape):
    """Boolean values, about half of them true, the same on every run."""
    return np.random.default_rng(seed).random(shape) < 0.5


def build_model(operator, opset, feeds, node_inputs, attributes, constants, result_shape=None, node_outputs=None,
                result_type=TensorProto.FLOAT):
    """A model of one node. Graph input `input_<i>` is `feeds[i]`; `constants` are initializers."""
    inputs = [
        helper.make_tensor_value_info(f"input_{i}", helper.np_dtype_to_tensor_dtype(feed.dtype), list(feed.shape))
        for i, feed in enumerate(feeds)
    ]
    initializers = [numpy_helper.from_array(value, name) for name, value in constants.items()]
    node = helper.make_node(operator, node_inputs, node_outputs or [RESULT], name=NODE, **attributes)
    output = helper.make_tensor_value_info(RESULT, result_type, result_shape)
    graph = helper.make_graph([node], "ts023", inputs, [output], initializer=initializers)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset)],
        producer_name="skainet-ground-truth",
        ir_version=IR_VERSION,
    )
    if result_shape is not None:
        onnx.checker.check_model(model)  # the node is a valid node of this opset
    return model.SerializeToString()


def run_model(model, feeds):
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    (result,) = session.run([RESULT], {f"input_{i}": feed for i, feed in enumerate(feeds)})
    return result


def onnx_case(namespace, name, description, operator, opset=20, feeds=(), node_inputs=None, constants=None,
              node_outputs=None, index_result=False, bool_feeds=(), bool_result=False, **attributes):
    """Define the case `name` in `namespace` (the globals of a UC file).

    The model is built when the file is loaded, so that its bytes can be stored with the case;
    ONNX Runtime runs it when the gt runner calls the case.

    A node with several outputs gets their names as `node_outputs`; the one named `result` is the
    output of the model and the result of the case.

    `index_result` is for a node whose output holds indices (ArgMax): the model declares an
    int64 output, and the case stores the indices as float32 numbers.

    `bool_feeds` holds the positions of the feeds that are boolean graph inputs, and
    `bool_result` says that the output is boolean. The model declares them as BOOL; the case
    stores them as float32 numbers, 1 for true and 0 for false.
    """
    feeds = [np.asarray(feed, dtype=np.bool_ if i in bool_feeds else np.float32) for i, feed in enumerate(feeds)]
    node_inputs = node_inputs or [f"input_{i}" for i in range(len(feeds))]
    # A model file declares the shape of its output. It is taken from a first run of the same
    # node without that declaration, and the checked model with it is the one that is stored.
    result_type = TensorProto.INT64 if index_result else TensorProto.BOOL if bool_result else TensorProto.FLOAT
    draft = build_model(operator, opset, feeds, node_inputs, attributes, constants or {}, node_outputs=node_outputs,
                        result_type=result_type)
    shape = list(run_model(draft, feeds).shape)
    model = build_model(operator, opset, feeds, node_inputs, attributes, constants or {}, result_shape=shape,
                        node_outputs=node_outputs, result_type=result_type)
    params = {"opset": opset, "model": model.hex()}

    def run():
        result = run_model(model, feeds)
        if (index_result and result.dtype == np.int64) or (bool_result and result.dtype == np.bool_):
            result = result.astype(np.float32)
        if result.dtype != np.float32:
            raise ValueError(f"{name}: the result is {result.dtype}, the suite holds float32 results")
        return [torch.from_numpy(feed.astype(np.float32)) for feed in feeds], torch.from_numpy(result)

    run.__name__ = name
    if name in namespace:
        raise ValueError(f"the case {name} is defined twice")
    namespace[name] = Executable(description, op_type=f"onnx.{operator}", op_params=params)(run)
