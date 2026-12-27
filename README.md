# SKaiNET Ground Truth


**SKaiNET Ground Truth** project provides a structured, scripted dataset compliant with the specifications defined by the **[gradienttracer](https://github.com/SKaiNET-developers/gradienttracer)** test framework, serving as the authoritative reference for validating [SKaiNET](https://skainet.sk) library calculations.
![architecture-diagram.png](architecture-diagram.png)

## Getting Started

### 1. Clone the Project

To get started with the [SKaiNET](https://skainet.sk) Ground Truth project, first clone the repository locally:

```bash
git clone https://github.com/SKaiNET-developers/skainet-ground-truth.git
cd skainet-ground-truth
```

### 2. Setup Development Environment

Navigate to the `pytorch` directory and follow the setup instructions:

```bash
cd pytorch
```

Then follow either the **Local Python Setup** or **Docker Setup** instructions detailed in the [`pytorch/README.md`](pytorch/README.md) file:

- **Local Python Setup**: Uses `uv` for Python package management and virtual environments
- **Docker Setup**: Uses containerized environment for isolated execution

Refer to the [`pytorch/README.md`](pytorch/README.md) for complete setup instructions and dependencies.

## Introduction

This project is designed to generate structured ground truth data for validating calculations used in the [SKaiNET](https://skainet.sk) machine learning framework. It leverages PyTorch for execution as an ultimative source of truth (we consider results of calculation executed by pytorch as valid) and utilizes the *[gradienttracer](https://github.com/SKaiNET-developers/gradienttracer) testing framework* for structuring, executing and storing the data in GGUF format.


## Note on Artifacts

Since the generated artifacts are binary files, they are not included in this repository. Instead, they are created during the execution of the test suites and stored in the `results` directory.

## GGUF Fixture Contract

See [`CONTRACT.md`](CONTRACT.md) for the explicit tensor-naming and metadata conventions
these GGUF files follow — the thing any consumer (SKaiNET's `skainet-test-groundtruth`
module today, potentially other frameworks via [numcrux](https://github.com/numcrux)
later) needs to agree on independent of reading this repo's source.

## PyTorch Test Suites Overview

The PyTorch portion of this repository includes several test suites under `pytorch/src`, each producing GGUF ground truth files when executed with the `gt` command.

- TS-001: Convolution operations
  - Covers: basic 2D, strided, padded, depthwise, batched inputs
- TS-002: Tensor slicing operations
  - Covers: representative slicing/indexing behaviors
- TS-003: Tensor flatten operations
  - Covers: flatten behavior and shape transformations
- TS-004: GGUF string operations
  - Covers: GGUF string handling utilities
- TS-005: MNIST training and model serialization
  - Covers: minimal MNIST training path and model export to GGUF
  - Note: requires `torchvision` (install separately if missing)
- TS-006: Simple Tensor Ops with Broadcasting
  - Covers: addition and subtraction using broadcasting with NCHW batched tensors
  - Patterns: scalar, channel bias (1,C,1,1), spatial map (1,1,H,W)
- TS-007: Advanced slicing
  - Covers: open-ended ranges, negative ends, steps, reversed dimensions
- TS-008: Classification metrics (metric cases)
  - Covers: accuracy, precision, recall and F1 against scikit-learn, fed batch by batch
- TS-009: Optimizers (optimizer cases)
  - Covers: SGD, Adam, AdamW, RMSprop, Adagrad, Adadelta and Adamax against `torch.optim`,
    the value after every step
- TS-010: Transposed convolution
  - Covers: `conv_transpose2d` over stride, padding, output padding, dilation, groups and bias
- TS-011: Group normalization
  - Covers: `group_norm` with 1 to 6 groups, with and without weight and bias, eps, rank 3
- TS-012: Silero VAD (model cases)
  - Covers: the speech probabilities of the pinned `silero_vad.onnx` against ONNX Runtime,
    1050 frames with the state carried from frame to frame
  - Note: requires `onnxruntime` and network access once, for the model file
- TS-013: Scaled dot-product attention, forward and backward (cases with gradients)
  - Covers: scale, causal, decode step, key lengths, sliding window, dense mask and
    grouped-query attention; the gradient of every input against PyTorch autograd
- TS-014: Matrix product with batch dimensions, forward and backward (cases with gradients)
- TS-015: Global pooling and 1D pooling, forward and backward (cases with gradients)
- TS-016: Regression losses MSLE and MAPE, forward and backward (cases with gradients)
- TS-017: Zero padding and cropping of a feature map, forward and backward (cases with gradients)
- TS-018: Activations, forward and backward (cases with gradients)
  - Covers: ReLU6, hard sigmoid, hard swish, softplus, Mish, SELU and PReLU against
    `torch.nn.functional`; forward at the points where a formula changes, gradients on
    random values, and the gradient of the PReLU slope
- TS-019: Elementwise operations with general broadcasting, forward and backward (cases with gradients)
- TS-020: Permute, forward and backward (cases with gradients)
- TS-021: Softmax, log-softmax and cross-entropy where one logit dominates (cases with gradients)
  - Covers: the softmax collapse of Barron et al. (2026, arXiv:2610.31642): values and gradients
    at margins from 2 to 60, against a float64 reference that is checked with 50-digit arithmetic
- TS-022: Distillation from teacher logits (cases with gradients)
  - Covers: the softmax cancellation of Barron et al. (2026, arXiv:2610.31642): a student at and
    near the teacher, temperatures and reductions, against a float64 reference that is checked
    with 50-digit arithmetic

- TS-023: ONNX operators (ONNX operator cases)
  - Covers: 467 models of one node against ONNX Runtime, for opsets 13 to 20: pooling, shape
    operators, nearest-neighbour resize, reductions, activations, element-wise operators,
    the layers of a classifier, matrix products, transposed convolution, padding, LSTM, GRU,
    instance normalization, the operators of a transformer block, boolean values, integer
    tensors with exact values, the index operators `TopK`, `GatherElements`, `GatherND` and
    `ScatterND`, `NonMaxSuppression` and `RoiAlign`, and `Round`, `ArgMin`, `ReduceProd`,
    `CumSum` and `Mod`;
    the model file is stored with each case
- TS-026: networks exported to ONNX (exported model cases)
  - Covers: the fixed-shape part of an SSDlite-style and of a RetinaNet-style detector (narrow
    backbone, feature pyramid, heads), written by `torch.onnx.export` at opsets 13 and 17,
    against ONNX Runtime: the forms an exporter writes around the operators of TS-023;
    the model file is stored with each case
  - Note: requires `onnxruntime` and `onnx`

- TS-024: Comparisons, logic and where (operation cases; where with gradients)
  - Covers: `greater`, `greater_equal`, `less`, `less_equal`, `equal`, `not_equal`, the logic
    operations and `where` against `torch`; zeros, infinities and NaN, operands that broadcast,
    and a branch of minus infinity that is not chosen. A boolean tensor is stored as 1 and 0

- TS-025: 64-bit integers (operation cases; integer tensors stored as `I64` and `I32`)
  - Covers: conversions to and from int64, `add`, `subtract`, `multiply`, `divide`, the six
    comparisons, `where`, `sum`, `index_select`, `gather` and `argmax` against `torch`, on
    integers a float32 or a float64 cannot hold exactly, with wrap-around at the ends of the range

To run all suites at once:
- `cd pytorch && gt src results`

## llama.cpp Test Suites Overview

The [`llamacpp`](llamacpp/README.md) module holds the suites whose reference is llama.cpp. It
has its own runner, which works like `gt`, and its own Docker image.

- TS-101: GGUF dequantization
  - Covers: the constant tables of the IQ and MXFP4 decoders, and raw blocks with the floats
    llama.cpp decodes from them, for 27 quantized types
- TS-102: GGUF quantization
  - Covers: the blocks llama.cpp's quantizers write for seven fixed signals, for 26 quantized
    types

To run them: see [`llamacpp/README.md`](llamacpp/README.md).

## Hugging Face Test Suites Overview

The [`huggingface`](huggingface/README.md) module holds the suites whose reference is the model
code of `transformers`. It uses the same runner as `pytorch` with a newer PyTorch, and has its own
Docker image.

- TS-201: Qwen 3.5 layers
  - Covers: partial rotary embedding, gated attention and Gated DeltaNet (equal and grouped
    heads, one call and two calls with carried state)

## SafeTensors reference

The `pytorch` image also carries the `safetensors` library and two commands around it:
`stref.write` writes SafeTensors files with a manifest, for a reader to be checked with, and
`stref.readback` reads files someone else wrote and holds them to a manifest. See
[`pytorch/README.md`](pytorch/README.md#safetensors-reference-stref).
