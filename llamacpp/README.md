# llama.cpp reference

This module produces reference data whose source of truth is not PyTorch but
[llama.cpp](https://github.com/ggml-org/llama.cpp): what its own C code decodes from the
quantized block formats of a GGUF file.

It is a separate module, because it needs a C compiler and a llama.cpp checkout and no
PyTorch. It works like the `pytorch` module:

| | `pytorch` | `llamacpp` |
|---|---|---|
| Runner | `gt src results` (gradienttracer) | `python -m llamaref src results` (in this module) |
| Suites | `src/TS-<NNN>/UC-<MMM>.py` | `src/TS-<NNN>/UC-<MMM>.py`, plus `harness.c` |
| Reference | PyTorch | llama.cpp at the commit pinned in the `Dockerfile` |
| Results | `results/TS-<NNN>/TS_<NNN>_UC_<MMM>.<case>.gguf` | the same |

The suites of this module are numbered from `TS-101`, so that a suite number names one suite
in the whole repository.

## How it works

A suite holds a C program, `harness.c`. The runner compiles it together with
`ggml/src/ggml-quants.c` of the llama.cpp checkout, runs it and reads the JSON it prints. Each
function of a `UC-<MMM>.py` file that is marked with `@Executable` takes that JSON and returns
cases; the runner writes one GGUF file per case. Nothing is transcribed by hand: tables and
expected values are printed by a program that includes llama.cpp's own headers and calls its
own functions.

The harness is compiled with `-ffp-contract=off -fno-fast-math`, so the expected floats are
those of plain IEEE single-precision arithmetic in the order `ggml-quants.c` writes it.

The result files follow [`CONTRACT.md`](../CONTRACT.md) (sections "Dequantization cases" and
"Table cases").

## Run with Docker

```bash
cd llamacpp
docker build -t skainet-ground-truth-llamacpp .
docker run --rm -v "$(pwd)/src:/app/src" -v "$(pwd)/results:/app/results" skainet-ground-truth-llamacpp
```

The image holds llama.cpp at one commit (`LLAMA_CPP_COMMIT` in the `Dockerfile`). To move the
reference to another commit, change it there or build with
`--build-arg LLAMA_CPP_COMMIT=<hash>`. Every result file records the commit it was built from.

## Run locally

Needs Python 3.12, a C compiler (`cc`) and a little-endian host.

```bash
git clone https://github.com/ggml-org/llama.cpp /path/to/llama.cpp
cd llamacpp
pip install -r requirements.txt
python -m llamaref src results --llama-cpp /path/to/llama.cpp
```

`python -m llamaref src/TS-101 results --llama-cpp ...` runs one suite.

## Readback

The suites go one way: llama.cpp writes, the consumer reads. `readback` goes the other way. A
consumer that writes GGUF files hands over a folder with its files and an `expected.json`, and
two readers of the llama.cpp checkout open every file: `gguf-py`, and `gguf.cpp`, the reader
llama.cpp loads models with (through `llamaref/readback.c`).

```bash
python -m llamaref.readback /path/to/folder --llama-cpp /path/to/llama.cpp
docker run --rm -v /path/to/folder:/samples:ro skainet-ground-truth-llamacpp python -m llamaref.readback /samples
```

`expected.json`:

```json
{"files": [
  {"file": "model.gguf", "alignment": 32, "tensors": [
    {"name": "weight", "type": "F32", "shape": [2, 3], "values": "ramp"}]}
]}
```

- `shape` is the tensor's own shape, slowest-changing dimension first, as NumPy prints it. The
  file must list it reversed; `gguf-py` must give back a NumPy array of this shape.
- `values: "ramp"` means 0, 1, 2, ... in row-major order. It is the only kind so far.
- `type` is one of `F32`, `F16`, `I8`, `I16`, `I32`.
- `general.alignment` must be a UINT32 with the value of `alignment`.

The command ends with a non-zero status when a reader cannot open a file or finds something
else than the manifest says.

## Test suites

- TS-101: GGUF dequantization
  - Covers: the constant tables of the IQ and MXFP4 decoders, and raw blocks with the floats
    `dequantize_row_*` returns, for 27 quantized types
- TS-102: GGUF quantization
  - Covers: the blocks `quantize_*` writes for seven fixed signals, for 26 quantized types

