import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention_case import attention  # noqa: E402

# UC-002: key lengths and sliding window (see TS-013/README.md)

OP = "scaled_dot_product_attention"

LENGTHS = {"key_lengths": [4, 2]}
WINDOW = {"window": 2}
WINDOW_RIGHT_CONTEXT = {"window": 2, "right_context": 1}
CAUSAL_WINDOW_LENGTHS = {"causal": 1, "window": 3, "key_lengths": [5, 3]}
FULLY_MASKED_ROW = {"key_lengths": [3, 0]}


@Executable("Attention, key lengths [4, 2] of 4", op_type=OP, op_params=LENGTHS, gradients=True)
def key_lengths():
    return attention(LENGTHS, 13201, batch=2, heads=2, kv_heads=2, seq_q=3, seq_kv=4)


@Executable("Attention, sliding window 2", op_type=OP, op_params=WINDOW, gradients=True)
def window():
    return attention(WINDOW, 13202, batch=1, heads=2, kv_heads=2, seq_q=5, seq_kv=5)


@Executable("Attention, sliding window 2 with right context 1", op_type=OP, op_params=WINDOW_RIGHT_CONTEXT,
            gradients=True)
def window_right_context():
    return attention(WINDOW_RIGHT_CONTEXT, 13203, batch=1, heads=2, kv_heads=2, seq_q=5, seq_kv=5)


@Executable("Attention, causal, window 3, key lengths [5, 3]", op_type=OP, op_params=CAUSAL_WINDOW_LENGTHS,
            gradients=True)
def causal_window_key_lengths():
    return attention(CAUSAL_WINDOW_LENGTHS, 13204, batch=2, heads=2, kv_heads=2, seq_q=5, seq_kv=5)


@Executable("Attention, a row with no key to attend to: key lengths [3, 0]", op_type=OP,
            op_params=FULLY_MASKED_ROW, gradients=True)
def fully_masked_row():
    # The second row has no key to attend to: its weights are uniform, whatever the query and
    # the key are, so their gradients are zero and only the value has one.
    return attention(FULLY_MASKED_ROW, 13205, batch=2, heads=1, kv_heads=1, seq_q=2, seq_kv=3)
