# TS-202 · LiquidAI d1-2B text attention

UC-001 exercises one CPU attention head with deterministic synthetic inputs.
No checkpoint, tokenizer or GPU is required. The default generator uses an
explicit dense formula. Reference mode verifies the source digest before
executing LiquidAI's attention.py, compares every output to the formula in
FP64 (absolute tolerance 1e-12), then writes the upstream result through gt.

## Reproduce from huggingface/

Install the environment in the [module instructions](../../README.md).
The tested gradienttracer revision was ae8081391ed6ebd7541b2a63b2e36051dc2b6fb6.
Use Python with assertions enabled. The second run executes model repository
code. Review the [pinned source](https://huggingface.co/LiquidAI/d1-2B/blob/8d1a2371d74692795ed438fef5c425f2978c80f0/attention.py) first.

```bash
set -eu
mkdir -p results
rev=8d1a2371d74692795ed438fef5c425f2978c80f0
curl -fsSL "https://huggingface.co/LiquidAI/d1-2B/resolve/$rev/attention.py" -o results/attention.py
unset D1_ATTENTION
.venv/bin/gt src results/offline
D1_ATTENTION="$PWD/results/attention.py" .venv/bin/gt src results/reference
.venv/bin/python src/TS-202/verify.py results/offline results/reference
```

## Kotlin consumer

Read input_0, input_1 and input_2 as Q, K and V in logical [tokens, 8]
order. Compare result in the same layout after scaled dot product attention
with scale 1/sqrt(8). All stored tensors are FP32. Inputs are already projected.
There is no RoPE, cache, padding, output projection or gradient in these cases.

* **window_boundary** uses d1_sliding_attention with op.window=256 and 258
  tokens. V channels 0, 1 and 2 mark keys 0, 1 and 256. Query 255 sees 0
  but cannot see 256. Query 256 sees 1 and itself but loses 0. Query 257
  loses 1. Indices start at zero.
* **question_isolation** and **question_changed** use d1_set_attention.
  Construct consecutive groups from op.state, op.first and op.second
  (3, 2, 3). The state reads every key. Each question reads the state
  and its own entire group in both directions. Only the second question's
  first V channel changes from 1 to 4. Rows 3 and 4 must stay identical.
  State rows and the second question must respond. This checks direct
  visibility in one layer. Shared state can carry information across layers.

The verifier compares all stored tensor values between the two runs exactly
on the same host. This is separate from tolerance selection for a Kotlin backend.
