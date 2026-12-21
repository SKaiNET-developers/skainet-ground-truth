"""Write SafeTensors files with the `safetensors` library, for a reader to be checked with.

    python -m stref.write <folder>

Writes the files and `expected.json`. The manifest lists, for every file, its metadata and
every tensor with dtype, shape and bytes (hex), in the form `stref.readback` reads. The bytes
come from the arrays before they are written, not from reading the file again.
"""
import json
import sys
from pathlib import Path

import numpy as np
import safetensors.numpy
import safetensors.torch
import torch

from . import core

# FP32 values a conversion to F16 or BF16 has to round, and the edges of both types.
FLOATS = np.array(
    [0.0, -0.0, 1.0, -2.0, 0.1, -1 / 3, np.pi, 1.9999999, 1.0004883, 65504.0, 65520.0,
     2.9802322e-08, 6.097555e-05, 1e-45, 3.4028235e38, np.inf, -np.inf], dtype="<f4")


def integers(dtype):
    info = np.iinfo(np.dtype(core.NUMPY[dtype]))
    return np.array([info.min, 0, 1, 2, info.max - 1, info.max], dtype=core.NUMPY[dtype])


def raw(dtype, shape, data):
    return {"dtype": dtype, "shape": list(shape), "data": data}


def as_torch(tensor):
    """A PyTorch tensor of exactly these bytes."""
    shape = tuple(tensor["shape"])
    if tensor["dtype"] == "BF16":
        halves = torch.from_numpy(np.frombuffer(tensor["data"], dtype="<i2").copy())
        return halves.view(torch.bfloat16).reshape(shape)
    array = np.frombuffer(tensor["data"], dtype=core.NUMPY[tensor["dtype"]]).reshape(shape)
    return torch.from_numpy(array.copy())


def every_dtype():
    """One tensor of every dtype, each given as name, dtype, shape and bytes."""
    tensors = {}
    for dtype in ("U8", "I8", "U16", "I16", "U32", "I32", "U64", "I64"):
        tensors[f"integers.{dtype.lower()}"] = raw(dtype, [2, 3], integers(dtype).tobytes())
    tensors["bool"] = raw("BOOL", [5], np.array([1, 0, 0, 1, 1], dtype="?").tobytes())
    for dtype in ("F16", "BF16", "F32", "F64"):
        tensors[f"floats.{dtype.lower()}"] = raw(dtype, [len(FLOATS)], core.convert(FLOATS, dtype))
    tensors["floats.nan"] = raw("F32", [1], np.array([np.nan], dtype="<f4").tobytes())
    # Shapes a reader meets rarely: a scalar, a tensor without elements, four dimensions.
    tensors["shape.scalar"] = raw("F32", [], np.array(42.5, dtype="<f4").tobytes())
    tensors["shape.empty"] = raw("I32", [0, 4], b"")
    tensors["shape.rank4"] = raw("F32", [1, 2, 3, 4], np.arange(24, dtype="<f4").tobytes())
    # Names and metadata a header parser has to unescape.
    tensors["name with space"] = raw("U8", [1], b"\x07")
    tensors['quote " and backslash \\'] = raw("U8", [1], b"\x08")
    tensors["tab\tand control \x01"] = raw("U8", [1], b"\x09")
    tensors["ключ/鍵/🔑"] = raw("U8", [1], b"\x0a")
    metadata = {
        "format": "pt",
        "escaped": 'quote " backslash \\ newline \n tab \t control \x01',
        "unicode": "žluťoučký kůň 日本語 🔑",
        "json": json.dumps({"nested": [1, 2, {"a": "}"}]}),
        "empty": "",
    }
    return tensors, metadata


def state_dict():
    """What `torch.save` users have: a small model's weights, written by safetensors.torch."""
    g = torch.Generator().manual_seed(1722)
    return {
        "encoder.layers.0.weight": torch.randn(4, 3, generator=g),
        "encoder.layers.0.bias": torch.randn(4, generator=g),
        "embeddings.half": torch.randn(6, 8, generator=g).to(torch.float16),
        "embeddings.brain": torch.randn(6, 8, generator=g).to(torch.bfloat16),
        "bn.num_batches_tracked": torch.tensor(12345678901, dtype=torch.int64),
        "mask": torch.tensor([[True, False], [False, True]]),
    }, {"format": "pt"}


def listed(tensors):
    return [{"name": name, "dtype": t["dtype"], "shape": list(t["shape"]),
             "values": {"bytes": t["data"].hex()}} for name, t in sorted(tensors.items())]


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    folder = Path(argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    names = {dtype: name for name, dtype in core.TORCH.items()}
    files = []

    tensors, metadata = every_dtype()
    safetensors.torch.save_file({name: as_torch(t) for name, t in tensors.items()},
                                str(folder / "reference-dtypes.safetensors"), metadata)
    files.append({"file": "reference-dtypes.safetensors", "metadata": metadata,
                  "tensors": listed(tensors)})

    state, metadata = state_dict()
    safetensors.torch.save_file(state, str(folder / "reference-torch.safetensors"), metadata)
    files.append({"file": "reference-torch.safetensors", "metadata": metadata,
                  "tensors": listed({name: raw(names[t.dtype], t.shape, core.torch_bytes(t))
                                     for name, t in state.items()})})

    # No __metadata__ at all, written from NumPy arrays.
    arrays = {"weight": np.arange(12, dtype="<f4").reshape(3, 4), "ids": np.arange(5, dtype="<i8")}
    safetensors.numpy.save_file(arrays, str(folder / "reference-numpy.safetensors"))
    files.append({"file": "reference-numpy.safetensors", "metadata": {},
                  "tensors": listed({name: raw({"<f4": "F32", "<i8": "I64"}[a.dtype.str], a.shape,
                                               a.tobytes()) for name, a in arrays.items()})})

    manifest = {"reference": core.versions(), "files": files}
    (folder / "expected.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    for entry in files:
        print(f"wrote {entry['file']}: {len(entry['tensors'])} tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
