# SKAINet Ground Truth - PyTorch

This repository contains PyTorch-based ground truth generation for SKAINet.

## Development

This project uses [uv](https://github.com/astral-sh/uv) for Python package management and virtual environments.

## Docker Setup

### Building the Docker Image

To build the Docker image, run the following command from the `pytorch` directory:

```bash
docker build -t skainet-ground-truth .
```

### Running the Container

To run the container and generate ground truth data, use:

```bash
docker run -v "$(pwd)/src:/app/src" -v "$(pwd)/results:/app/results" skainet-ground-truth
```

This command will:
- Mount your local `src` directory into the container for input
- Mount your local `results` directory for output
- Run the ground truth generation process
- Save the results in GGUF format in the `results/TS-001` directory

The generated files include ground truth data for various convolution operations:
- Basic 2D convolution
- Strided convolution
- Padded convolution
- Depthwise convolution
- Batched input

## SafeTensors reference (`stref`)

The image also holds the `safetensors` library (pinned in `requirements.txt`), and two commands
that use it as the other side of a SafeTensors writer or reader. They are not suites: nothing
is computed, files are written and read.

### `stref.write`: files for a reader to be checked with

```bash
docker run --rm -v "$(pwd)/out:/out" skainet-ground-truth .venv/bin/python -m stref.write /out
```

Writes three files with `safetensors`, and `expected.json`:

- `reference-dtypes.safetensors`: a tensor of every dtype (`BOOL`, `U8` to `U64`, `I8` to
  `I64`, `F16`, `BF16`, `F32`, `F64`) with the edges of its range; a scalar, a tensor without
  elements, a tensor of four dimensions; names and metadata with quotes, backslashes, control
  characters and non-ASCII text.
- `reference-torch.safetensors`: a small state dict, written by `safetensors.torch.save_file`.
- `reference-numpy.safetensors`: written by `safetensors.numpy.save_file`, without metadata.

The manifest lists the metadata of every file and, for every tensor, dtype, shape and bytes
(`"values": {"bytes": "<hex>"}`). The bytes are those of the arrays before they were written,
not of the file read again. A reader is correct when it finds exactly that.

### `stref.readback`: read files someone else wrote

```bash
docker run --rm -v "$(pwd)/samples:/samples:ro" skainet-ground-truth \
    .venv/bin/python -m stref.readback /samples
```

The folder holds the files and `expected.json`. Every file is read twice: by the `safetensors`
library as raw bytes, and by PyTorch through `safetensors.torch.load_file`, as a user of the
file would. Both must find what the manifest says:

```json
{"files": [
  {"file": "model.safetensors", "metadata": {"format": "pt"}, "tensors": [
    {"name": "weight", "dtype": "F32", "shape": [2, 3], "values": "ramp"},
    {"name": "half", "dtype": "F16", "shape": [276],
     "values": {"converted_from": {"file": "source.safetensors", "tensor": "values"}}}]}
]}
```

- `metadata` is the `__metadata__` of the file, exactly. Leave it out or empty for none.
- The file must hold exactly the listed tensors, each with this `dtype` and `shape`.
- `values` says what the tensor must hold:
  - `"ramp"`: 0, 1, 2, ... in row-major order as `dtype`; for `BOOL` false, true, false, ...
  - `{"bytes": "<hex>"}`: exactly these bytes.
  - `{"converted_from": {"file": ..., "tensor": ...}}`: the F32 tensor of another file in the
    folder, converted to `dtype` (`F16`, `BF16`, `F32` or `F64`) by the reference. `F16` is
    converted by NumPy and by PyTorch, which must agree; `BF16` by PyTorch. Both round to
    nearest, a tie to the even neighbour. The source file is not checked itself.

The command ends with a non-zero status when a reading differs. It prints the versions of
`safetensors`, PyTorch and NumPy it ran with.

## Test Suites

In addition to convolution tests (TS-001), this project includes several suites located under `src/`.

- TS-006: Simple Tensor Ops with Broadcasting
  - Focuses on addition and subtraction using broadcasting with NCHW batched tensors
  - Common patterns covered: scalar, channel bias (1,C,1,1), spatial map (1,1,H,W)
  - Run with: `gt src/TS-006 results`
