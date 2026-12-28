"""Small CPU attention probes. Optional comparison against pinned LiquidAI code."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sys
import types

import torch

REV = "8d1a2371d74692795ed438fef5c425f2978c80f0"
SHA256 = "2608cc3f48bc3f906b64244322df81de5a18cd1faa8243680713289d5540fd2c"


@lru_cache
def upstream(path):
    code = Path(path).read_bytes()
    if hashlib.sha256(code).hexdigest() != SHA256:
        raise ValueError(f"Expected LiquidAI/d1-2B attention.py at {REV}")
    module = types.ModuleType("liquid_d1_reference")
    sys.modules[module.__name__] = module
    exec(compile(code, path, "exec"), module.__dict__)
    return module


def case(p):
    n = p["tokens"]
    i = torch.arange(n)
    # Binary fractions remain exact in the stored FP32 inputs.
    t = torch.arange(n * 8).reshape(n, 8)
    q, k, v = [((t * a + b) % 31 - 15).double() / 16
               for a, b in [(3, 1), (7, 2), (11, 3)]]
    window = p.get("window")
    if window:
        distance = i[:, None] - i[None, :]
        allowed = (distance >= 0) & (distance < window)
        # Unique markers expose the first two evictions and a future key.
        v[:, :3] = 0
        v[[0, 1, 256], [0, 1, 2]] = 1
    else:
        groups = torch.tensor([-1] * p["state"] + [1] * p["first"] + [2] * p["second"])
        state = groups == -1
        allowed = state[:, None] | state[None, :] | (groups[:, None] == groups[None, :])
        v[:, 0] = (groups == 2).double() * p["marker"]

    scale = 8 ** -0.5
    scores = (q @ k.T) * scale
    expected = scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ v
    path = os.getenv("D1_ATTENTION")
    if path:
        ref = upstream(path)
        args = [x[None, None] for x in (q, k, v)]
        if window:
            actual = ref.causal_attention(*args, window, scale)
        else:
            sees = ref.Sees(torch.tensor([p["state"]]), groups[None], torch.ones(1, n, dtype=torch.bool))
            torch.testing.assert_close(sees.rows(0, n, "cpu")[0, 0], allowed)
            actual = sees.attend(*args, scale)
        torch.testing.assert_close(actual[0, 0], expected, atol=1e-12, rtol=0)
        expected = actual[0, 0]

    if window:
        assert expected[255, 0] > 0 and expected[255, 2] == 0
        assert expected[256, 0] == 0 and expected[256, 1:3].min() > 0
        assert expected[257, 1] == 0
    else:
        assert expected[groups == 1, 0].abs().max() == 0
        assert expected[groups != 1, 0].min() > 0
    return [q, k, v], expected
