import os
import sys

import numpy as np

from llamaref.core import Case, Executable

# UC-001: floats and the blocks llama.cpp quantizes them to (see TS-102/README.md)


def compare_with_gguf_py(harness):
    """Quantizes every signal with gguf-py of the same checkout and reports where it agrees.

    The reference is ggml-quants.c. gguf-py is an independent NumPy implementation that has a
    quantizer for some types only. Where it has one, it must write the same bytes.
    """
    sys.path.insert(0, os.path.join(harness["llama_cpp"], "gguf-py"))
    import gguf
    from gguf import quants

    agrees, differs, missing = [], [], []
    for t in harness["types"]:
        qtype = getattr(gguf.GGMLQuantizationType, t["name"])
        same = True
        try:
            for c in t["cases"]:
                if not c["accepted"]:
                    continue
                floats = np.frombuffer(bytes.fromhex(c["f32le"]), dtype="<f4")
                with np.errstate(all="ignore"):
                    got = quants.quantize(floats.reshape(c["blocks"], t["block_elements"]), qtype)
                same = same and got.tobytes() == bytes.fromhex(c["bytes"])
        except (NotImplementedError, quants.QuantError):
            missing.append(t["name"])
            continue
        (agrees if same else differs).append(t["name"])
    return agrees, differs, missing


@Executable("quantize_* of ggml-quants.c on fixed signals")
def quantize(harness):
    agrees, differs, missing = compare_with_gguf_py(harness)
    print(f"gguf-py writes the same blocks for: {', '.join(agrees) or 'no type'}")
    if differs:
        sys.exit(f"gguf-py disagrees with ggml-quants.c on the blocks of: {', '.join(differs)}")
    print(f"gguf-py has no quantizer for: {', '.join(missing) or 'no type'}")

    cases = []
    order = 0
    for t in harness["types"]:
        for c in t["cases"]:
            floats = np.frombuffer(bytes.fromhex(c["f32le"]), dtype="<f4")
            blocks = np.frombuffer(bytes.fromhex(c["bytes"]), dtype=np.int8)
            if not c["accepted"]:
                # llama.cpp asserts on this input, so the case has no blocks to hold anyone to.
                print(f"llama.cpp refuses {t['name']} / {c['name']}: stored without blocks")
                blocks = np.zeros((1, 1), dtype=np.int8)
            else:
                blocks = blocks.reshape(c["blocks"], t["block_bytes"])
            cases.append(Case(
                name=f"{t['name'].lower()}_{c['name']}",
                description=c["description"],
                op_type=f"quantize.{t['name']}",
                inputs=[floats.reshape(c["blocks"], t["block_elements"])],
                result=blocks,
                op_params={
                    "order": order,
                    "case": c["name"],
                    "accepted": bool(c["accepted"]),
                    "imatrix": t["imatrix"],
                    "block_bytes": t["block_bytes"],
                    "block_elements": t["block_elements"],
                },
            ))
            order += 1
    return cases
