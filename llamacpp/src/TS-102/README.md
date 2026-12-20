# TS-102: GGUF quantization (llama.cpp reference)

This test suite holds the blocks llama.cpp writes when it quantizes floats: for every type a
GGUF file can hold quantized, a few fixed signals and the bytes `quantize_<type>` returns for
them. It is the opposite direction of [TS-101](../TS-101/README.md), which holds what
llama.cpp decodes from given blocks. The conventions are defined in
[`CONTRACT.md`](../../../CONTRACT.md) ("Quantization cases").

Reference: the `quantize_*` functions of `ggml/src/ggml-quants.c` of llama.cpp, at the commit
pinned in the module's `Dockerfile`. They are what `ggml_quantize_chunk` calls, so the blocks
are what `llama-quantize` writes into a GGUF file for such a row.

Use Cases (UC files):
- UC-001: *quantization cases*, the floats of a signal and the blocks llama.cpp writes for them

Types: the legacy types (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0), the K-quants (Q2_K to Q6_K), the IQ
types, the ternary types (TQ1_0, TQ2_0), MXFP4 and the ggml 1.0 types (NVFP4, Q1_0, Q2_0,
F8_E4M3). `Q8_1` and `Q8_K` have no case: they are intermediates of a dot product and are never
written into a GGUF file.

Signals, 512 values each and the same for every type:

| Signal | Values | What it shows |
|---|---|---|
| `random` | bell-shaped, in (-0.2, 0.2) | the ordinary case |
| `zeros` | all zero | a block scale of zero, and the division it must not do |
| `ramp` | a straight line from -1 to 1 | every code of a block in order |
| `negative_peak` | in (-1, 0.5) | the largest magnitude of a block is negative, which decides the sign of the scale of Q4_0 and Q5_0 |
| `ties` | 127, -127 and odd multiples of 0.5 | values halfway between two codes: for Q8_0 the block scale is 1, so every value but the two peaks is one; for the ternary types 63.5 is half the scale. C's `roundf` sends such a value away from zero; rounding to even or towards positive infinity gives another byte |
| `large` | bell-shaped, in (-2e6, 2e6) | a block scale above the largest half float |
| `small` | bell-shaped, in (-2e-6, 2e-6) | a block scale among the subnormal half floats |

A quantizer is correct when it writes every byte llama.cpp writes. No tolerance applies.

**Importance matrix.** The quantizers run without one, as `llama-quantize` does by default.
Three of them refuse to (IQ2_XXS, IQ2_XS, IQ1_S); they get a matrix of ones. Every case says
which it was (`op.imatrix`: `none` or `ones`).

**Refused input.** llama.cpp asserts on some input: Q2_K on `large`, whose values are too
large for its rounding. There is then no reference. Such a case is stored with
`op.accepted = 0` and a `result` of one zero byte, so that a consumer sees the gap instead of
missing a file. The run prints every such case.

**Second implementation.** UC-001 quantizes every signal a second time with `gguf-py` of the
same checkout, an independent NumPy implementation, and fails unless it writes the same
bytes. `gguf-py` has a quantizer for some types only (at the pinned commit: Q4_0, Q4_1, Q5_0,
Q5_1, Q8_0, TQ1_0, TQ2_0, MXFP4, Q1_0, Q2_0); the run prints the types it has none for.

The harness is compiled with `-ffp-contract=off -fno-fast-math`, so the blocks are those of
plain IEEE single-precision arithmetic in the order `ggml-quants.c` writes it.

How to run:
- From the `llamacpp` directory: `python -m llamaref src/TS-102 results --llama-cpp /path/to/llama.cpp`
- Or with Docker, see the module's [`README.md`](../../README.md)
