"""Reads GGUF files that another writer produced and holds them to a manifest.

The suites of this module go one way: llama.cpp writes, the consumer reads. This command goes
the other way. A consumer that writes GGUF files (SKaiNET's `GGUFWriter`) hands over a folder
with its files and an `expected.json`, and two readers of the llama.cpp checkout open every
file:

- `gguf-py`, the reader of the Python tools;
- `gguf.cpp`, the reader llama.cpp itself loads models with, through `readback.c`.

Both must find every tensor of the manifest with its type, its shape and its values. See
`README.md` ("Readback") for the manifest.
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

# Manifest type name -> (NumPy dtype, ggml_type_name of llama.cpp).
TYPES = {
    "F32": ("<f4", "f32"),
    "F16": ("<f2", "f16"),
    "I8": ("i1", "i8"),
    "I16": ("<i2", "i16"),
    "I32": ("<i4", "i32"),
}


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


def expected_values(tensor: dict) -> np.ndarray:
    dtype = TYPES[tensor["type"]][0]
    if tensor["values"] != "ramp":
        sys.exit(f"{tensor['name']}: values '{tensor['values']}' is not supported; use 'ramp'")
    return np.arange(int(np.prod(tensor["shape"]))).astype(dtype).reshape(tensor["shape"])


def check_gguf_py(path: str, entry: dict) -> List[str]:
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
        want = expected_values(tensor)
        if t.tensor_type.name != tensor["type"]:
            errors.append(f"{t.name}: type {t.tensor_type.name}, expected {tensor['type']}")
        # The file lists dimensions fastest-changing first; gguf-py turns them round for NumPy.
        if t.shape.tolist() != tensor["shape"][::-1]:
            errors.append(f"{t.name}: stored dimensions {t.shape.tolist()}, expected {tensor['shape'][::-1]}")
        if t.data.shape != want.shape:
            errors.append(f"{t.name}: NumPy shape {t.data.shape}, expected {want.shape}")
        elif not np.array_equal(t.data, want):
            errors.append(f"{t.name}: values differ")
    return errors


def check_llama_cpp(exe: str, path: str, entry: dict) -> List[str]:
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
        dtype, type_name = TYPES[tensor["type"]]
        want = expected_values(tensor)
        if t["type"] != type_name:
            errors.append(f"{t['name']}: type {t['type']}, expected {type_name}")
        if t["ne"] != tensor["shape"][::-1]:
            errors.append(f"{t['name']}: ne {t['ne']}, expected {tensor['shape'][::-1]}")
        # ggml indexes ne[0] fastest, so its bytes in order are the row-major values.
        if bytes.fromhex(t["bytes"]) != want.astype(dtype).tobytes():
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
            for reader, errors in (("gguf-py", check_gguf_py(path, entry)),
                                   ("llama.cpp", check_llama_cpp(exe, path, entry))):
                print(f"{'ok  ' if not errors else 'FAIL'} {entry['file']} read by {reader}")
                for error in errors:
                    print(f"       {error}")
                failed += bool(errors)
    if failed:
        sys.exit(f"{failed} of {2 * len(manifest['files'])} readings differ from expected.json")
    print(f"{len(manifest['files'])} files read by both readers as expected")


if __name__ == "__main__":
    main()
