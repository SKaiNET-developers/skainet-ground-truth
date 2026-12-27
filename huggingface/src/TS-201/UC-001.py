import os
import sys

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_case import attention_case, delta_case, rope_case  # noqa: E402

# UC-001: the layers of Qwen 3.5 (see TS-201/README.md)

ROPE = {"head_dim": 16, "rotary_dim": 8, "rope_base": 10000.0, "tokens": 6, "start": 0}
ROPE_LATER = {**ROPE, "start": 100}
ATTENTION = {"hidden_size": 24, "heads": 4, "kv_heads": 2, "head_dim": 16, "rotary_dim": 8,
             "rope_base": 10000.0, "eps": 1e-6, "tokens": 12}
DELTA = {"hidden_size": 24, "key_heads": 2, "value_heads": 2, "state_size": 8, "conv_kernel": 4,
         "eps": 1e-6, "tokens": 64}
DELTA_GROUPED = {**DELTA, "value_heads": 6}
DELTA_SPLIT = {**DELTA_GROUPED, "split": 37}


@Executable("Partial rotary embedding, first 8 of 16 values", op_type="qwen35_rope", op_params=ROPE)
def rope():
    return rope_case(ROPE, 20101)


@Executable("Partial rotary embedding from position 100", op_type="qwen35_rope", op_params=ROPE_LATER)
def rope_later_position():
    return rope_case(ROPE_LATER, 20102)


@Executable("Gated causal attention", op_type="qwen35_gated_attention", op_params=ATTENTION)
def gated_attention():
    return attention_case(ATTENTION, 20103)


@Executable("Gated DeltaNet, 2 key and 2 value heads", op_type="qwen35_gated_delta_net", op_params=DELTA)
def delta_net_equal_heads():
    return delta_case(DELTA, 20104)


@Executable("Gated DeltaNet, 2 key and 6 value heads", op_type="qwen35_gated_delta_net", op_params=DELTA_GROUPED)
def delta_net_grouped_heads():
    return delta_case(DELTA_GROUPED, 20105)


@Executable("Gated DeltaNet in two calls, 37 and 27 tokens", op_type="qwen35_gated_delta_net", op_params=DELTA_SPLIT)
def delta_net_two_calls():
    return delta_case(DELTA_SPLIT, 20106)
