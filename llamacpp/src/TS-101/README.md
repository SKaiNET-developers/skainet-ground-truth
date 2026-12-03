# TS-101: GGUF dequantization (llama.cpp reference)

This test suite holds what llama.cpp decodes from the quantized block formats of a GGUF file:
IQ1, IQ2, IQ3, IQ4 and MXFP4, the legacy and K-quant types, the ternary types and the ggml 1.0
types (NVFP4, Q1_0, Q2_0, F8_E4M3). It also holds the constant tables the IQ and MXFP4 decoders
index. The conventions are defined in [`CONTRACT.md`](../../../CONTRACT.md).

Reference: `ggml/src/ggml-quants.c` and `ggml/src/ggml-common.h` of llama.cpp, at the commit
pinned in the module's `Dockerfile`.

Use Cases (UC files):
- UC-001: *table cases*, one per constant table (`kmask_iq2xs`, `ksigns_iq2xs`, the IQ grids,
  `kvalues_mxfp4`, `kvalues_iq4nl`), and the constant `IQ1S_DELTA`
- UC-002: *dequantization cases*, raw blocks and the floats `dequantize_row_*` returns for them

Cases per type in UC-002:
- `random`: arbitrary block bytes with a finite block scale
- `extremes`: a block of `0x00` and a block of `0xff`
- `quantized`: what llama.cpp's quantizer writes for a fixed signal
- `exponent_limits` (MXFP4 only) and `all_bytes` (F8_E4M3 only: every byte value once, with both
  NaN encodings)

A decoder is correct when it reproduces every float bit for bit. That also fixes the order of
its floating-point operations.

UC-002 decodes every block a second time with `gguf-py` of the same checkout, an independent
NumPy implementation, and fails unless both agree bit for bit. `gguf-py` has no implementation
for some types (for example Q8_K); the run prints which ones it skipped.

`Q8_1` has no case: llama.cpp has no `dequantize_row_q8_1` (it is an intermediate of a dot
product and is never written into a GGUF file), so there is nothing to hold a decoder to.

How to run:
- From the `llamacpp` directory: `python -m llamaref src/TS-101 results --llama-cpp /path/to/llama.cpp`
- Or with Docker, see the module's [`README.md`](../../README.md)
