import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_case import attention, sdpa  # noqa: E402

# UC-003: dense mask and grouped-query attention (see TS-013/README.md)

OP = "scaled_dot_product_attention"

PLAIN = {}
CAUSAL_SCALE = {"causal": 1, "scale": 0.5}


@Executable("Attention, dense mask [1, 1, seqQ, seqKV]", op_type=OP, op_params=PLAIN, gradients=True)
def mask_broadcast():
    return attention(PLAIN, 13301, batch=2, heads=2, kv_heads=2, seq_q=3, seq_kv=4, mask_shape=(1, 1, 3, 4))


@Executable("Attention, dense mask [batch, heads, seqQ, seqKV]", op_type=OP, op_params=PLAIN, gradients=True)
def mask_full():
    return attention(PLAIN, 13302, batch=2, heads=2, kv_heads=2, seq_q=3, seq_kv=4, mask_shape=(2, 2, 3, 4))


@Executable("Grouped-query attention, 4 query heads on 2 key/value heads", op_type=OP, op_params=PLAIN,
            gradients=True)
def grouped_query():
    return attention(PLAIN, 13303, batch=1, heads=4, kv_heads=2, seq_q=3, seq_kv=3, torch_reference=sdpa())


@Executable("Grouped-query attention, causal, scale 0.5", op_type=OP, op_params=CAUSAL_SCALE, gradients=True)
def grouped_query_causal_scale():
    return attention(CAUSAL_SCALE, 13304, batch=1, heads=4, kv_heads=2, seq_q=3, seq_kv=3,
                     torch_reference=sdpa(is_causal=True, scale=0.5))


@Executable("Grouped-query attention, dense mask per key/value head", op_type=OP, op_params=PLAIN, gradients=True)
def grouped_query_mask_per_kv_head():
    return attention(PLAIN, 13305, batch=1, heads=4, kv_heads=2, seq_q=3, seq_kv=3, mask_shape=(1, 2, 3, 3))
