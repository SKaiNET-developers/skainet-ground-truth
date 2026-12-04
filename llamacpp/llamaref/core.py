"""Runs the test suites of this module and stores every case as a GGUF file.

The layout is that of gradienttracer's `gt`: a folder of `TS-<NNN>` suites, each with
`UC-<MMM>.py` use cases, and one result file per case in `<output>/TS-<NNN>/`. The reference
is not PyTorch but llama.cpp: a suite holds a C program, `harness.c`, that is linked against
`ggml-quants.c` of a llama.cpp checkout and prints JSON. The use cases turn that JSON into
cases. Nothing is transcribed by hand.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

import numpy as np


@dataclass
class Case:
    """One result file. `result` and `inputs` are written with the dtype they have."""
    name: str
    description: str
    op_type: str
    result: np.ndarray
    inputs: List[np.ndarray] = field(default_factory=list)
    op_params: Dict[str, Any] = field(default_factory=dict)


def Executable(description: str) -> Callable:
    """Marks a function of a use case file: it takes the harness output and returns cases."""
    def decorator(func: Callable) -> Callable:
        func.executable = True
        func.description = description
        return func
    return decorator


def find_test_suites(folder_path: str) -> List[str]:
    """A folder named `TS-...` is one suite; any other folder is searched for suites."""
    folder_path = os.path.normpath(folder_path)
    if os.path.basename(os.path.abspath(folder_path)).startswith("TS-"):
        return [folder_path]
    suites = []
    for root, dirs, _ in os.walk(folder_path):
        suites += [os.path.join(root, d) for d in dirs if d.startswith("TS-")]
    return sorted(suites)


def llama_cpp_commit(llama_cpp: str) -> str:
    """`<hash> <commit date>` of the checkout the reference is built from."""
    return subprocess.run(
        ["git", "-C", llama_cpp, "log", "-1", "--format=%H %cs"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def run_harness(suite_path: str, llama_cpp: str, cc: str) -> dict:
    """Builds the suite's harness.c against llama.cpp's ggml-quants.c and returns its JSON.

    It is compiled without fast-math and without FMA contraction, so the floats are those of
    plain IEEE single-precision arithmetic in the order ggml-quants.c writes it.
    """
    ggml = os.path.join(llama_cpp, "ggml")
    quants = os.path.join(ggml, "src", "ggml-quants.c")
    if not os.path.isfile(quants):
        sys.exit(f"{quants} not found: --llama-cpp must point at a llama.cpp checkout")
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "harness")
        subprocess.run(
            [cc, "-O2", "-std=c11", "-D_GNU_SOURCE", "-ffp-contract=off", "-fno-fast-math",
             f"-I{os.path.join(ggml, 'include')}", f"-I{os.path.join(ggml, 'src')}",
             f"-I{os.path.join(ggml, 'src', 'ggml-cpu')}",
             os.path.join(suite_path, "harness.c"), quants, "-lm", "-o", exe],
            check=True,
        )
        out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def load_module(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def iterate_and_execute(folder_path: str, llama_cpp: str, cc: str = "cc") -> List[Dict[str, Any]]:
    """Runs every use case of every suite and returns the cases with their suite and use case."""
    commit = llama_cpp_commit(llama_cpp)
    results = []
    for ts_path in find_test_suites(folder_path):
        ts_number = os.path.basename(os.path.abspath(ts_path)).split("-")[1]
        harness = run_harness(ts_path, llama_cpp, cc)
        harness["llama_cpp"] = llama_cpp
        harness["llama_cpp_commit"] = commit
        for file_name in sorted(os.listdir(ts_path)):
            if not (file_name.startswith("UC-") and file_name.endswith(".py")):
                continue
            uc_number = file_name.split("-")[1].split(".")[0]
            module_name = f"TS_{ts_number}_UC_{uc_number}"
            module = load_module(module_name, os.path.join(ts_path, file_name))
            for attr_name in dir(module):
                func = getattr(module, attr_name)
                if not (callable(func) and getattr(func, "executable", False)):
                    continue
                for case in func(harness):
                    results.append({
                        "name": f"{module_name}.{case.name}",
                        "case": case,
                        "test_suite": f"TS-{ts_number}",
                        "use_case": f"UC-{uc_number}",
                        "llama_cpp_commit": commit,
                    })
    return results


def store_case_as_gguf(case: Case, gguf_file_path: str, commit: str) -> None:
    """Writes one case with the keys of CONTRACT.md. Tensors keep their dtype and their bits."""
    import gguf

    writer = gguf.GGUFWriter(gguf_file_path, arch="llama")
    writer.add_description(case.description)
    writer.add_name(case.op_type)
    writer.add_string("op.llama_cpp_commit", commit)
    for i, tensor in enumerate(case.inputs):
        writer.add_tensor(f"input_{i}", np.ascontiguousarray(tensor))
    for param_name, param_value in case.op_params.items():
        key = f"op.{param_name}"
        if isinstance(param_value, bool):
            writer.add_uint32(key, int(param_value))
        elif isinstance(param_value, int):
            writer.add_int32(key, param_value) if param_value < 0 else writer.add_uint32(key, param_value)
        elif isinstance(param_value, float):
            writer.add_float32(key, param_value)
        elif isinstance(param_value, str):
            writer.add_string(key, param_value)
        else:
            raise TypeError(
                f"op_params['{param_name}'] has unsupported type {type(param_value).__name__}; "
                "use bool, int, float or str"
            )
    writer.add_tensor("result", np.ascontiguousarray(case.result))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def exec_and_store(folder_path: str, output_path: str, llama_cpp: str, cc: str = "cc") -> int:
    """Runs the suites and writes `<output>/TS-<NNN>/TS_<NNN>_UC_<MMM>.<case>.gguf` per case."""
    # The writer is gguf-py of the same checkout the reference is built from.
    sys.path.insert(0, os.path.join(llama_cpp, "gguf-py"))
    results = iterate_and_execute(folder_path, llama_cpp, cc)
    seen = set()
    for result in results:
        ts_folder = os.path.join(output_path, result["test_suite"])
        os.makedirs(ts_folder, exist_ok=True)
        gguf_file_path = os.path.join(ts_folder, f"{result['name']}.gguf")
        if gguf_file_path in seen:
            sys.exit(f"two cases are named {result['name']}")
        seen.add(gguf_file_path)
        store_case_as_gguf(result["case"], gguf_file_path, result["llama_cpp_commit"])
        print(f"Case stored in {gguf_file_path}")
    return len(results)
