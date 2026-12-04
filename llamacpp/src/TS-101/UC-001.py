import numpy as np

from llamaref.core import Case, Executable

# UC-001: the constant tables the decoders index (see TS-101/README.md)


@Executable("Constant tables of ggml-common.h")
def tables(harness):
    cases = []
    for order, t in enumerate(harness["tables"]):
        signed = t["element"] == "int8"
        raw = np.frombuffer(bytes.fromhex(t["bytes"]), dtype=np.int8)
        cases.append(Case(
            name=t["name"],
            description=f"{t['name']}: {t['entries']} entries of {t['entry_bytes']} "
                        f"{'signed' if signed else 'unsigned'} byte(s)",
            op_type=f"table.{t['name']}",
            result=raw.reshape(t["entries"], t["entry_bytes"]),
            op_params={"order": order, "signed": signed},
        ))
    return cases


@Executable("IQ1S_DELTA, the shift added to every IQ1 grid value before scaling")
def iq1_delta(harness):
    return [Case(
        name="iq1_delta",
        description="IQ1S_DELTA / IQ1M_DELTA",
        op_type="constant.iq1_delta",
        result=np.array([harness["iq1_delta"]], dtype="<f4"),
    )]
