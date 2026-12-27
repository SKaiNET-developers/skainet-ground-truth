# TS-201: Qwen 3.5 layers (Hugging Face transformers reference)

This test suite holds the layers a Qwen 3.5 text decoder has and a Qwen 3 decoder does not:
the partial rotary embedding, gated attention and Gated DeltaNet. The conventions are defined in
[`CONTRACT.md`](../../../CONTRACT.md).

Reference: `transformers.models.qwen3_5.modeling_qwen3_5` of the version pinned in
`requirements.txt`, on small random weights. The data is float32 values, computed on in float64
and stored as float32.

The library does some steps in float32 whatever its input is. The stored result is the library's
own code run without those conversions. A case is not written unless
- a second, written-out form of the layer, one token at a time, gives the same to `1e-12`, and
- the library without any change differs from it by less than `2e-6` of the largest value.

Weights are stored as Hugging Face stores them. A consumer that reads another format has to
convert them, and these points are easy to miss:
- `q_norm` and `k_norm` are centred on zero: the factor is `1 + weight`. The `norm` of Gated
  DeltaNet is not: its factor is `weight`.
- The decay is `-exp(A_log)`.
- With more value heads than key heads, the value heads of one key head are neighbours: value
  head `h` uses key head `h / (value_heads / key_heads)`. GGUF files hold another order.

Operations, their inputs in order and `result`:

| `general.name` | Inputs | `result` |
|---|---|---|
| `qwen35_rope` | `x` `[1, heads, tokens, head_dim]` | the rotated `x` |
| `qwen35_gated_attention` | `x` `[tokens, hidden_size]`, then the weights `q_proj`, `k_proj`, `v_proj`, `o_proj` `[out, in]`, `q_norm`, `k_norm` | `[tokens, hidden_size]` |
| `qwen35_gated_delta_net` | `x` `[tokens, hidden_size]`, then `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` `[out, in]`, `conv1d` `[channels, 1, conv_kernel]`, `A_log`, `dt_bias`, `norm`, `out_proj` `[out, in]` | `[tokens, hidden_size]` |

`op_params`:

| Key | Meaning |
|---|---|
| `rotary_dim` | The first `rotary_dim` values of a head are rotated, value `i` with value `i + rotary_dim / 2`; the rest pass through |
| `rope_base` | The frequency of pair `i` is `rope_base ^ (-2i / rotary_dim)` |
| `start` | The position of the first token (`qwen35_rope`; `0` in the other operations) |
| `tokens`, `hidden_size`, `heads`, `kv_heads`, `head_dim` | Sizes. `q_proj` has `2 * heads * head_dim` outputs: for each head the query, then its gate |
| `key_heads`, `value_heads`, `state_size`, `conv_kernel` | Sizes of Gated DeltaNet |
| `eps` | The epsilon of the RMS norms. The norm of query and key in Gated DeltaNet always uses `1e-6` |
| `split` | Only in `delta_net_two_calls`: a consumer passes the first `split` tokens in one call and the rest in a second one, carrying its state. The result is the same as for one call |

Use Cases (UC files):
- UC-001: partial rotary embedding from position 0 and from position 100, gated attention,
  Gated DeltaNet with equal heads, with grouped heads, and in two calls (6 cases)

How to run:
- From the `huggingface` directory with your environment activated: `gt src/TS-201 results`
