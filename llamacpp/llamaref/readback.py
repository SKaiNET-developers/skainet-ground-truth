"""Reads GGUF files that another writer produced and holds them to a manifest.

The suites of this module go one way: llama.cpp writes, the consumer reads. This command goes
the other way. A consumer that writes GGUF files (SKaiNET's `GGUFWriter`) hands over a folder
with its files and an `expected.json`, and two readers of the llama.cpp checkout open every
file:

- `gguf-py`, the reader of the Python tools;
- `gguf.cpp`, the reader llama.cpp itself loads models with, through `readback.c`.

Both must find every tensor of the manifest with its type, its shape and its values. The
values are a ramp, or what llama.cpp itself quantizes a tensor of another file in the folder
to. See `README.md` ("Readback") for the manifest.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import List

import numpy as np

# The sources of ggml-base (ggml/src/CMakeLists.txt): what gguf.cpp needs to link.
GGML_BASE = ["ggml.c", "ggml.cpp", "ggml-alloc.c", "ggml-backend.cpp", "ggml-backend-meta.cpp",
             "ggml-opt.cpp", "ggml-threading.cpp", "ggml-quants.c", "gguf.cpp"]

# The NumPy dtype of the dense types a manifest can ask a "ramp" of.
RAMP_DTYPES = {"F32": "<f4", "F16": "<f2", "I8": "i1", "I16": "<i2", "I32": "<i4"}


def build_c_reader(llama_cpp: str, tmp: str, cc: str, cxx: str) -> str:
    """Builds readback.c against the GGUF reader of the checkout and returns the executable."""
    ggml = os.path.join(llama_cpp, "ggml")
    src = os.path.join(ggml, "src")
    # ggml.c includes the header CMake generates from ggml-version.h.in; the numbers are those of
    # the checkout's ggml/CMakeLists.txt.
    with open(os.path.join(ggml, "CMakeLists.txt")) as f:
        cmake = f.read()
    version = {part: re.search(rf"set\(GGML_VERSION_{part} (\d+)\)", cmake).group(1)
               for part in ("MAJOR", "MINOR", "PATCH")}
    with open(os.path.join(src, "ggml-version.h.in")) as f:
        header = f.read()
    header = header.replace("@GGML_VERSION@", ".".join(version.values())).replace("@GGML_BUILD_COMMIT@", "readback")
    for part, number in version.items():
        header = header.replace(f"@GGML_VERSION_{part}@", number)
    with open(os.path.join(tmp, "ggml-version.h"), "w") as f:
        f.write(header)
    includes = [f"-I{os.path.join(ggml, 'include')}", f"-I{src}", f"-I{tmp}"]
    objects = []
    sources = [os.path.join(src, s) for s in GGML_BASE]
    sources.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "readback.c"))
    for source in sources:
        obj = os.path.join(tmp, os.path.basename(source) + ".o")
        is_c = source.endswith(".c")
        subprocess.run(
            [cc if is_c else cxx, "-O1", "-std=c11" if is_c else "-std=c++17", "-D_GNU_SOURCE",
             *includes, "-c", source, "-o", obj],
            check=True,
        )
        objects.append(obj)
    exe = os.path.join(tmp, "readback")
    subprocess.run([cxx, *objects, "-lm", "-lpthread", "-o", exe], check=True)
    return exe


def expected_bytes(exe: str, folder: str, tensor: dict) -> bytes:
    """The payload the manifest asks for: a ramp, or what llama.cpp quantizes another tensor to."""
    values = tensor["values"]
    if values == "ramp":
        if tensor["type"] not in RAMP_DTYPES:
            sys.exit(f"{tensor['name']}: a ramp of {tensor['type']} is not supported; use one of {sorted(RAMP_DTYPES)}")
        return np.arange(int(np.prod(tensor["shape"]))).astype(RAMP_DTYPES[tensor["type"]]).tobytes()
    if isinstance(values, dict) and "quantized_from" in values:
        source = values["quantized_from"]
        run = subprocess.run(
            [exe, "--quantize", os.path.join(folder, source["file"]), source["tensor"], tensor["type"]],
            capture_output=True, text=True,
        )
        if run.returncode != 0:
            sys.exit(f"{tensor['name']}: llama.cpp cannot quantize {source['tensor']} of {source['file']} "
                     f"to {tensor['type']}: {run.stderr.strip()}")
        return bytes.fromhex(json.loads(run.stdout)["bytes"])
    sys.exit(f"{tensor['name']}: values {values!r} is not supported; use 'ramp' or 'quantized_from'")


def check_gguf_py(path: str, entry: dict, expected: dict) -> List[str]:
    """What gguf-py finds, against the manifest. Returns the differences."""
    import gguf

    reader = gguf.GGUFReader(path)
    errors = []
    alignment = reader.fields.get("general.alignment")
    if alignment is None or alignment.types != [gguf.GGUFValueType.UINT32]:
        errors.append(f"general.alignment is not a UINT32 ({None if alignment is None else alignment.types})")
    elif int(alignment.parts[-1][0]) != entry["alignment"]:
        errors.append(f"general.alignment is {int(alignment.parts[-1][0])}, expected {entry['alignment']}")
    found = {t.name: t for t in reader.tensors}
    if sorted(found) != sorted(t["name"] for t in entry["tensors"]):
        errors.append(f"tensors are {sorted(found)}")
    for tensor in entry["tensors"]:
        t = found.get(tensor["name"])
        if t is None:
            continue
        if t.tensor_type.name != tensor["type"]:
            errors.append(f"{t.name}: type {t.tensor_type.name}, expected {tensor['type']}")
        # The file lists dimensions fastest-changing first; gguf-py turns them round for NumPy.
        if t.shape.tolist() != tensor["shape"][::-1]:
            errors.append(f"{t.name}: stored dimensions {t.shape.tolist()}, expected {tensor['shape'][::-1]}")
        # A dense tensor comes back as an array of the tensor's own shape. A quantized one comes
        # back as its bytes, in a shape that depends on the block size.
        if tensor["type"] in RAMP_DTYPES and t.data.shape != tuple(tensor["shape"]):
            errors.append(f"{t.name}: NumPy shape {t.data.shape}, expected {tuple(tensor['shape'])}")
        if t.data.tobytes() != expected[tensor["name"]]:
            errors.append(f"{t.name}: values differ")
    return errors


def check_llama_cpp(exe: str, path: str, entry: dict, expected: dict) -> List[str]:
    """What llama.cpp's own reader finds, against the manifest. Returns the differences."""
    run = subprocess.run([exe, path], capture_output=True, text=True)
    if run.returncode != 0:
        return [f"llama.cpp cannot read the file: {run.stderr.strip()}"]
    seen = json.loads(run.stdout)
    errors = []
    if seen["alignment"] != entry["alignment"]:
        errors.append(f"alignment is {seen['alignment']}, expected {entry['alignment']}")
    found = {t["name"]: t for t in seen["tensors"]}
    if sorted(found) != sorted(t["name"] for t in entry["tensors"]):
        errors.append(f"tensors are {sorted(found)}")
    for tensor in entry["tensors"]:
        t = found.get(tensor["name"])
        if t is None:
            continue
        # llama.cpp names its types in lower case.
        if t["type"] != tensor["type"].lower():
            errors.append(f"{t['name']}: type {t['type']}, expected {tensor['type'].lower()}")
        if t["ne"] != tensor["shape"][::-1]:
            errors.append(f"{t['name']}: ne {t['ne']}, expected {tensor['shape'][::-1]}")
        # ggml indexes ne[0] fastest, so its bytes in order are the row-major values.
        if bytes.fromhex(t["bytes"]) != expected[tensor["name"]]:
            errors.append(f"{t['name']}: values differ")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="llamaref.readback",
        description="Read GGUF files of another writer with gguf-py and llama.cpp, against expected.json.",
    )
    ap.add_argument("folder", help="folder with the GGUF files and expected.json")
    ap.add_argument("--llama-cpp", default=os.environ.get("LLAMA_CPP_DIR"),
                    help="path to a llama.cpp checkout (default: $LLAMA_CPP_DIR)")
    ap.add_argument("--cc", default="cc", help="C compiler (default: cc)")
    ap.add_argument("--cxx", default="c++", help="C++ compiler (default: c++)")
    args = ap.parse_args()
    if not args.llama_cpp:
        sys.exit("pass --llama-cpp or set LLAMA_CPP_DIR")
    sys.path.insert(0, os.path.join(args.llama_cpp, "gguf-py"))
    with open(os.path.join(args.folder, "expected.json")) as f:
        manifest = json.load(f)
    if not manifest["files"]:
        sys.exit("expected.json names no file")

    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        exe = build_c_reader(args.llama_cpp, tmp, args.cc, args.cxx)
        for entry in manifest["files"]:
            path = os.path.join(args.folder, entry["file"])
            expected = {t["name"]: expected_bytes(exe, args.folder, t) for t in entry["tensors"]}
            for reader, errors in (("gguf-py", check_gguf_py(path, entry, expected)),
                                   ("llama.cpp", check_llama_cpp(exe, path, entry, expected))):
                print(f"{'ok  ' if not errors else 'FAIL'} {entry['file']} read by {reader}")
                for error in errors:
                    print(f"       {error}")
                failed += bool(errors)
    if failed:
        sys.exit(f"{failed} of {2 * len(manifest['files'])} readings differ from expected.json")
    print(f"{len(manifest['files'])} files read by both readers as expected")


if __name__ == "__main__":
    main()
