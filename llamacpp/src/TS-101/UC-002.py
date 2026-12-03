import os
import sys

import numpy as np

from llamaref.core import Case, Executable

# UC-002: raw blocks and the floats llama.cpp decodes from them (see TS-101/README.md)


def crosscheck(harness):
    """Decodes every block with gguf-py of the same checkout and fails unless it agrees bit for bit.

    gguf-py is an independent NumPy implementation of the same formats. Returns the types it
    has no implementation for (e.g. Q8_K).
    """
    sys.path.insert(0, os.path.join(harness["llama_cpp"], "gguf-py"))
    import gguf
    from gguf import quants

    skipped = []
    for t in harness["types"]:
        qtype = getattr(gguf.GGMLQuantizationType, t["name"])
        if not any(getattr(q, "qtype", None) == qtype for q in vars(quants).values() if isinstance(q, type)):
            skipped.append(t["name"])
            continue
        for c in t["cases"]:
            raw = np.frombuffer(bytes.fromhex(c["bytes"]), dtype=np.uint8)
            want = np.frombuffer(bytes.fromhex(c["f32le"]), dtype="<u4")
            with np.errstate(over="ignore"):
                got = quants.dequantize(raw, qtype).astype("<f4").reshape(-1).view("<u4")
            if not np.array_equal(got, want):
                sys.exit(f"gguf-py disagrees with ggml-quants.c on {t['name']} / {c['name']}: "
                         f"{int((got != want).sum())} of {len(want)} values differ")
    return skipped


@Executable("dequantize_row_* of ggml-quants.c on raw blocks")
def dequantize(harness):
    skipped = crosscheck(harness)
    note = f" (no gguf-py implementation, skipped: {', '.join(skipped)})" if skipped else ""
    print(f"gguf-py agrees bit for bit on every case{note}")

    cases = []
    order = 0
    for t in harness["types"]:
        for c in t["cases"]:
            blocks = np.frombuffer(bytes.fromhex(c["bytes"]), dtype=np.int8)
            floats = np.frombuffer(bytes.fromhex(c["f32le"]), dtype="<f4")
            cases.append(Case(
                name=f"{t['name'].lower()}_{c['name']}",
                description=c["description"],
                op_type=f"dequantize.{t['name']}",
                inputs=[blocks.reshape(c["blocks"], t["block_bytes"])],
                result=floats.reshape(c["blocks"], t["block_elements"]),
                op_params={
                    "order": order,
                    "case": c["name"],
                    "block_bytes": t["block_bytes"],
                    "block_elements": t["block_elements"],
                },
            ))
            order += 1
    return cases
