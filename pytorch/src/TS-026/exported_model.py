import io
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from gt.core import Executable

# Shared by the UC files of TS-026 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.

INPUT = "input_0"
RESULT = "result"
OP_TYPE = "onnx.exported_model"


def seeded(module, seed):
    """Give `module` weights that are the same on every run, and put it in inference mode.

    Convolutions keep the initializer of PyTorch, drawn from a generator with this seed. A
    batch normalization gets running statistics and an affine part that are not the identity,
    so that folding it into the convolution before it changes the weights.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in module.modules():
            if isinstance(layer, nn.Conv2d):
                bound = (6.0 / (layer.weight[0].numel())) ** 0.5
                layer.weight.copy_((torch.rand(layer.weight.shape, generator=generator) * 2 - 1) * bound)
                if layer.bias is not None:
                    layer.bias.copy_((torch.rand(layer.bias.shape, generator=generator) * 2 - 1) * 0.1)
            elif isinstance(layer, nn.BatchNorm2d):
                channels = layer.num_features
                layer.weight.copy_(torch.rand(channels, generator=generator) * 0.5 + 0.75)
                layer.bias.copy_((torch.rand(channels, generator=generator) * 2 - 1) * 0.1)
                layer.running_mean.copy_((torch.rand(channels, generator=generator) * 2 - 1) * 0.1)
                layer.running_var.copy_(torch.rand(channels, generator=generator) * 0.5 + 0.75)
    return module.eval()


def picture(seed, *shape):
    """Float32 values in [0, 1), the same on every run."""
    return np.random.default_rng(seed).random(shape).astype(np.float32)


def export(module, feed, opset):
    """The bytes `torch.onnx.export` writes for `module`, with the settings a user leaves alone."""
    target = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module, torch.from_numpy(feed), target, opset_version=opset,
                          input_names=[INPUT], output_names=[RESULT])
    model = target.getvalue()
    onnx.checker.check_model(onnx.load_model_from_string(model))
    return model


def operators(model):
    """The operators of the model with the number of their nodes, as `Conv:12 Relu:9 ...`."""
    counts = {}
    for node in onnx.load_model_from_string(model).graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return " ".join(f"{name}:{count}" for name, count in sorted(counts.items()))


def exported_case(namespace, name, description, module, feed, opset):
    """Define the case `name` in `namespace` (the globals of a UC file).

    The module is exported when the file is loaded, so that the model can be stored with the
    case; ONNX Runtime runs the stored model when the gt runner calls the case.
    """
    model = export(module, feed, opset)
    declared = onnx.load_model_from_string(model).opset_import[0].version
    if declared != opset:
        raise ValueError(f"{name}: the exporter wrote opset {declared}, the case asks for {opset}")
    params = {"opset": opset, "model": model.hex(), "operators": operators(model)}

    def run():
        session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        (result,) = session.run([RESULT], {INPUT: feed})
        if result.dtype != np.float32:
            raise ValueError(f"{name}: the result is {result.dtype}, a case holds float32")
        largest = float(np.abs(result).max())
        if not 0.1 < largest < 100.0:
            raise ValueError(f"{name}: the largest result is {largest}; a comparison needs values of ordinary size")
        return [torch.from_numpy(feed.copy())], torch.from_numpy(result)

    run.__name__ = name
    if name in namespace:
        raise ValueError(f"the case {name} is defined twice")
    namespace[name] = Executable(description, op_type=OP_TYPE, op_params=params)(run)
