"""Read SafeTensors files someone else wrote, and hold them to a manifest.

    python -m stref.readback <folder>

The folder holds the files and `expected.json`, which says what a reader must find in each
(see README.md). Every file is read twice: by the `safetensors` library as raw bytes, and by
PyTorch through `safetensors.torch.load_file`, as a user of the file would.
"""
import json
import sys
from pathlib import Path

import numpy as np
import safetensors
import safetensors.torch

from . import core


def expected_bytes(folder, tensor):
    """The bytes the manifest asks of one tensor."""
    values = tensor["values"]
    count = 1
    for n in tensor["shape"]:
        count *= n
    if values == "ramp":
        return core.ramp(tensor["dtype"], count)
    if "bytes" in values:
        return bytes.fromhex(values["bytes"])
    source = values["converted_from"]
    for name, found in safetensors.deserialize((folder / source["file"]).read_bytes()):
        if name == source["tensor"]:
            if found["dtype"] != "F32":
                raise ValueError(f"{source['file']}: {name} is {found['dtype']}, not F32")
            return core.convert(np.frombuffer(bytes(found["data"]), dtype="<f4"), tensor["dtype"])
    raise ValueError(f"{source['file']} has no tensor {source['tensor']}")


def compare(found, entry, expected):
    """`found`: name -> (dtype, shape, bytes). Returns what differs from the manifest."""
    errors = []
    names = [t["name"] for t in entry["tensors"]]
    if sorted(found) != sorted(names):
        errors.append(f"tensors {sorted(found)}, expected {sorted(names)}")
    for tensor in entry["tensors"]:
        name = tensor["name"]
        if name not in found:
            continue
        dtype, shape, data = found[name]
        if dtype != tensor["dtype"]:
            errors.append(f"{name}: dtype {dtype}, expected {tensor['dtype']}")
        if list(shape) != list(tensor["shape"]):
            errors.append(f"{name}: shape {list(shape)}, expected {tensor['shape']}")
        if data != expected[name]:
            errors.append(f"{name}: values differ")
    return errors


def read_raw(path, entry):
    """The library's own reader: validates the header and hands out the bytes as they are."""
    found = {name: (t["dtype"], t["shape"], bytes(t["data"]))
             for name, t in safetensors.deserialize(path.read_bytes())}
    with safetensors.safe_open(str(path), framework="np") as f:
        metadata = f.metadata() or {}
    errors = []
    if metadata != (entry.get("metadata") or {}):
        errors.append(f"metadata {metadata}, expected {entry.get('metadata') or {}}")
    return found, errors


def read_torch(path, entry):
    names = {dtype: name for name, dtype in core.TORCH.items()}
    found = {name: (names[t.dtype], tuple(t.shape), core.torch_bytes(t))
             for name, t in safetensors.torch.load_file(str(path)).items()}
    return found, []


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    folder = Path(argv[1])
    manifest = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    print("reference: " + ", ".join(f"{k} {v}" for k, v in core.versions().items()))
    failed = 0
    for entry in manifest["files"]:
        path = folder / entry["file"]
        expected = {t["name"]: expected_bytes(folder, t) for t in entry["tensors"]}
        for reader, read in (("safetensors", read_raw), ("PyTorch", read_torch)):
            try:
                found, errors = read(path, entry)
                errors += compare(found, entry, expected)
            except Exception as e:  # a file the reference cannot open is the finding
                errors = [f"cannot be read: {type(e).__name__}: {e}"]
            if errors:
                failed += 1
                print(f"FAIL {entry['file']} read by {reader}")
                for error in errors:
                    print(f"       {error}")
            else:
                print(f"ok   {entry['file']} read by {reader}")
    if failed:
        print(f"{failed} of {2 * len(manifest['files'])} readings differ from the manifest")
        return 1
    print(f"{len(manifest['files'])} files read by both readers as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
