# TS-013: Scaled dot-product attention, forward and backward (PyTorch autograd reference)

This test suite holds operation cases *with gradients* for scaled dot-product attention, for
every option of the forward: scale, causal, a decode step on cached keys, key lengths, a
sliding window with right context, a dense additive mask and grouped-query attention. How
gradients are stored is defined in [`CONTRACT.md`](../../../CONTRACT.md), section "Gradients".

The forward, per batch row and head:

    S = scale * Q K^T + rules + mask        P = softmax(S)        O = P V

`rules` is `0` where a query may attend to a key and `-1e30` elsewhere.

How a case is written:
- `op_type="scaled_dot_product_attention"`
- The inputs are the query `[batch, heads, seqQ, headDim]`, the key and the value
  `[batch, kvHeads, seqKV, headDim]` and, when the case has one, a dense additive mask as the
  fourth input. The mask has the shape `[1, 1, seqQ, seqKV]`, `[batch, heads, seqQ, seqKV]` or,
  in a grouped-query case, `[1, kvHeads, seqQ, seqKV]` (one entry per key/value head, which
  applies to every query head of that group).
- The result is the output `[batch, heads, seqQ, headDim]`.
- `grad_result` is a random seed, so the loss is `sum(O * seed)`; `grad_input_<i>` is the
  gradient of that loss with respect to each input, the mask included.
- `op_params`, each only when it is not the default:

| Key | Meaning | Default |
|---|---|---|
| `scale` | The factor on `Q K^T` | `1 / sqrt(headDim)` |
| `causal` (`1`) | Query row `q` attends to keys `k <= seqKV - seqQ + q` only | not causal |
| `key_lengths` (one whole number per batch row) | Row `b` attends to keys `< key_lengths[b]` | every key |
| `window` | Query row `q` attends to keys `>= seqKV - seqQ + q - window + 1` | no window |
| `right_context` | With a window: query row `q` attends to keys `<= seqKV - seqQ + q + right_context` | `0` |

Query row `q` has the absolute position `seqKV - seqQ + q`. A decode step with cached keys
(`seqQ < seqKV`) is therefore the last rows of the full pass.

In a grouped-query case the key and the value have fewer heads than the query. Each key/value
head serves `heads / kvHeads` query heads in order, and its gradient is the sum over them.

Reference: PyTorch autograd on the forward above. The options key lengths, window and dense
mask per key/value head do not exist in `torch.nn.functional.scaled_dot_product_attention`, so
the forward is written out in `attention_case.py`. Each case checks at generation time:
- where PyTorch has the same option (plain, scale, causal, grouped query), the forward equals
  `torch.nn.functional.scaled_dot_product_attention`;
- the backward pass derived by hand (`backward` in `attention_case.py`) equals autograd to
  `1e-12`. The derivation is in SKaiNET's documentation, page "Backward pass of scaled
  dot-product attention";
- a key beyond the length of its row has a gradient of exactly zero, and so have the query and
  the key of a row with no key to attend to.

Use Cases (UC files):
- UC-001: defaults, scale, causal, causal decode step (4 cases)
- UC-002: key lengths, window, window with right context, causal with window and key lengths,
  a row with no key to attend to (5 cases)
- UC-003: dense mask in two shapes, grouped query, grouped query with causal and scale,
  grouped query with a mask per key/value head (5 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-013 results`

Notes:
- The data is float32 values, computed on in float64 and stored as float32. The stored
  reference is therefore the float32 nearest to the exact result. For a float32 implementation
  an absolute tolerance of `1e-5` on the forward and `1e-4` on a gradient is enough.
- `fully_masked_row`: a row with key length `0` has no key to attend to. Every score of the
  row is the constant `-1e30`, so the weights are uniform and the result is the mean of all
  values of the row. The result does not depend on the query or the key, so their gradients
  are exactly zero; the gradient of the value is not. The case asserts both.
- The data is random with a fixed seed per case, so a rebuild gives the same files.
- The suite needs a gradienttracer that stores gradients (`@Executable(..., gradients=True)`).
