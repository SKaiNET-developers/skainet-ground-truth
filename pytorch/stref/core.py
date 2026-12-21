"""What the two commands share: the dtypes, and how the reference makes values of each."""
import numpy as np
import safetensors
import torch

# SafeTensors dtype name -> little-endian NumPy dtype. BF16 has none: NumPy does not know it.
NUMPY = {
    "BOOL": "?", "U8": "u1", "I8": "i1", "U16": "<u2", "I16": "<i2", "U32": "<u4", "I32": "<i4",
    "U64": "<u8", "I64": "<i8", "F16": "<f2", "F32": "<f4", "F64": "<f8",
}
TORCH = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "U16": torch.uint16,
    "I16": torch.int16, "U32": torch.uint32, "I32": torch.int32, "U64": torch.uint64,
    "I64": torch.int64, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32,
    "F64": torch.float64,
}
DTYPES = tuple(TORCH)


def versions():
    return {"safetensors": safetensors.__version__, "torch": torch.__version__,
            "numpy": np.__version__}


def torch_bytes(tensor):
    """The little-endian bytes of a PyTorch tensor, row-major."""
    flat = tensor.contiguous().reshape(-1)
    if flat.dtype == torch.bfloat16:
        flat = flat.view(torch.int16)
    return flat.numpy().tobytes()


def ramp(dtype, count):
    """0, 1, 2, ... as `dtype`; for BOOL false, true, false, ..."""
    if dtype == "BOOL":
        return (np.arange(count) % 2 == 1).tobytes()
    if dtype == "BF16":
        return torch_bytes(torch.arange(count, dtype=torch.float32).to(torch.bfloat16))
    return np.arange(count).astype(NUMPY[dtype]).tobytes()


def convert(values, dtype):
    """The bytes of FP32 `values` converted to the float type `dtype`.

    F16 is converted by NumPy and by PyTorch; the two must agree, or there is no reference.
    """
    values = np.ascontiguousarray(values, dtype="<f4").reshape(-1)
    if dtype not in ("F16", "BF16", "F32", "F64"):
        raise ValueError(f"FP32 values are converted to a float type only, not to {dtype}")
    by_torch = torch_bytes(torch.from_numpy(values.copy()).to(TORCH[dtype]))
    if dtype == "BF16":
        return by_torch
    with np.errstate(all="ignore"):
        by_numpy = values.astype(NUMPY[dtype]).tobytes()
    if by_numpy != by_torch:
        raise RuntimeError(f"NumPy and PyTorch convert FP32 to {dtype} differently")
    return by_numpy
