import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_case import attention, sdpa  # noqa: E402

# UC-001: scale, causal, decode step (see TS-013/README.md)

OP = "scaled_dot_product_attention"

PLAIN = {}
SCALE = {"scale": 0.5}
CAUSAL = {"causal": 1}


@Executable("Attention, all defaults", op_type=OP, op_params=PLAIN, gradients=True)
def plain():
    return attention(PLAIN, 13101, batch=2, heads=2, kv_heads=2, seq_q=3, seq_kv=3, torch_reference=sdpa())


@Executable("Attention, scale 0.5", op_type=OP, op_params=SCALE, gradients=True)
def scale():
    return attention(SCALE, 13102, batch=1, heads=2, kv_heads=2, seq_q=3, seq_kv=3, torch_reference=sdpa(scale=0.5))


@Executable("Attention, causal", op_type=OP, op_params=CAUSAL, gradients=True)
def causal():
    return attention(CAUSAL, 13103, batch=1, heads=2, kv_heads=2, seq_q=4, seq_kv=4,
                     torch_reference=sdpa(is_causal=True))


@Executable("Attention, causal decode step: 1 query on 5 cached keys", op_type=OP, op_params=CAUSAL, gradients=True)
def causal_decode_step():
    # The query is the last position, so it attends to every key.
    return attention(CAUSAL, 13104, batch=1, heads=2, kv_heads=2, seq_q=1, seq_kv=5, torch_reference=sdpa())
