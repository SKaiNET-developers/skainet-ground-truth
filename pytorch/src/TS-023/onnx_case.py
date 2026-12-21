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


def int32(*values):
    return np.array(values, dtype=np.int32)


def float32(*values):
    return np.array(values, dtype=np.float32)


INTEGERS = (np.dtype(np.int64), np.dtype(np.int32))


def is_integer(value):
    """True for an array of int64 or int32 values: the integers a case stores exactly."""
    return isinstance(value, np.ndarray) and value.dtype in INTEGERS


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
              node_outputs=None, index_result=False, bool_feeds=(), bool_result=False, result_dtype=None,
              **attributes):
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

    A feed that is an int64 or int32 array is a graph input of that type, and the case stores it
    with that type, every integer exact. `result_dtype` is `np.int64` or `np.int32` for an
    output of that type, stored exactly as well. Without it, a node whose feeds are all integers
    of one type has an output of that type, unless `bool_result` or `index_result` says otherwise;
    `result_dtype=np.float32` is for a float output of such a node (a Cast).
    """
    feeds = [feed if is_integer(feed) else np.asarray(feed, dtype=np.bool_ if i in bool_feeds else np.float32)
             for i, feed in enumerate(feeds)]
    node_inputs = node_inputs or [f"input_{i}" for i in range(len(feeds))]
    feed_types = {feed.dtype for feed in feeds}
    if result_dtype is None and not (bool_result or index_result) and len(feed_types) == 1:
        (only,) = feed_types
        result_dtype = only if only in INTEGERS else None
    result_dtype = None if result_dtype is None or np.dtype(result_dtype) == np.float32 else np.dtype(result_dtype)
    if result_dtype is not None and (result_dtype not in INTEGERS or bool_result or index_result):
        raise ValueError(f"{name}: result_dtype is int64 or int32, without bool_result and index_result")
    # gt stores an int64 or int32 tensor of the case with its type, and any other as float32.
    exact = result_dtype is not None or any(is_integer(feed) for feed in feeds)
    # A model file declares the shape of its output. It is taken from a first run of the same
    # node without that declaration, and the checked model with it is the one that is stored.
    result_type = (helper.np_dtype_to_tensor_dtype(result_dtype) if result_dtype is not None
                   else TensorProto.INT64 if index_result else TensorProto.BOOL if bool_result else TensorProto.FLOAT)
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
        if result.dtype != (result_dtype or np.float32):
            raise ValueError(f"{name}: the result is {result.dtype}, the case declares {result_dtype or 'float32'}")
        stored = [feed if is_integer(feed) else feed.astype(np.float32) for feed in feeds]
        return [torch.from_numpy(feed.copy()) for feed in stored], torch.from_numpy(result)

    run.__name__ = name
    if name in namespace:
        raise ValueError(f"the case {name} is defined twice")
    # `integers` is passed only by a case that needs it: a tracer without it runs the others.
    kinds = {"integers": True} if exact else {}
    namespace[name] = Executable(description, op_type=f"onnx.{operator}", op_params=params, **kinds)(run)
