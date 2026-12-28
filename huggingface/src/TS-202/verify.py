"""Compare the serialized offline and upstream d1 fixtures."""
from pathlib import Path
import sys

from gguf import GGUFReader
import numpy as np


def read(root, name):
    file = Path(root) / "TS-202" / f"TS_202_UC_001.{name}.gguf"
    reader = GGUFReader(str(file))
    tensors = {t.name: t.data for t in reader.tensors}
    assert set(tensors) == {"input_0", "input_1", "input_2", "result"}
    for x in tensors.values():
        assert x.dtype == np.float32 and np.isfinite(x).all()
        assert x.shape == (258 if name == "window_boundary" else 8, 8)
    return tensors


def verify(offline, reference):
    cases = {}
    for name in ("question_isolation", "question_changed", "window_boundary"):
        a, b = read(offline, name), read(reference, name)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        cases[name] = b
    a, b = cases["question_isolation"], cases["question_changed"]
    for key in ("input_0", "input_1"):
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(a["input_2"][:5], b["input_2"][:5])
    delta = b["result"] - a["result"]
    assert not delta[3:5].any()
    assert (delta[:3, 0] > 0).all() and (delta[5:, 0] > 0).all()
    w = cases["window_boundary"]["result"]
    assert w[255, 0] > 0 and w[255, 2] == 0
    assert w[256, 0] == 0 and w[256, 1:3].min() > 0 and w[257, 1] == 0
    print("Three GGUF cases match. Window boundaries and direct question isolation passed.")


if __name__ == "__main__":
    verify(*sys.argv[1:])
