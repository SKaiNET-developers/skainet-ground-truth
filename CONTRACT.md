# GGUF fixture contract

This document is the stable, explicit contract between however these fixtures are
*produced* (today: `gradienttracer` + this repo's PyTorch test suites, and the `llamacpp`
module with its own runner, both run in Docker) and
however they're *consumed* (today: SKaiNET's `skainet-test/skainet-test-groundtruth`
Kotlin module). It exists so the two sides can agree on the file format without either
one reading the other's source — the actual precondition for this content moving to a
neutral, framework-agnostic home like [numcrux](https://github.com/numcrux) later without
breaking whoever consumes it.

Everything below is drawn directly from the current implementation
(`gradienttracer`'s `gt/pytorch/io/writer.py` and `gt/core.py`, and SKaiNET's
`GroundTruthLoader.kt`) — this is a description of what's actually produced and
consumed today, not an aspiration.

## File naming and layout

```
<output>/TS-<NNN>/TS_<NNN>_UC_<MMM>.<function_name>.gguf
```

`TS-<NNN>` is a test-suite directory (e.g. `TS-001`); each file is one `@Executable`
function's result. The directory name is also used as the `testSuite` identifier by
consumers.

## Tensor naming

| Tensor name | Meaning |
|---|---|
| `input_0`, `input_1`, ... | Positional input tensors, in the order returned by the `@Executable` function (`return [x, conv.weight, conv.bias], y` → `input_0`, `input_1`, `input_2`) |
| `result` (or `output`) | The operation's output tensor |
| `grad_input_<i>`, `grad_result` | The gradients of a case that stores them, see "Gradients". Most cases store none |

All tensor data is written as F32, little-endian, row-major (converted from whatever the
source PyTorch tensor's dtype was via `__convert_to_f32__`/`__ensure_little_endian__`).
There are two exceptions. A case written with `@Executable(..., integers=True)` stores an
input or a result of dtype int64 or int32 with that dtype, as the GGUF tensor type `I64` or
`I32`, so that every integer is exact; its other tensors and its gradients are F32. A suite
that does this says so in its README (TS-025, and the integer cases of TS-023). The other exception is the `llamacpp` module,
whose cases hold bytes and exact float bits; see "Dequantization cases" and "Table cases".

## Metadata keys

| Key | Type | Meaning |
|---|---|---|
| `general.description` | string | The `@Executable`'s human-readable description, e.g. `"Basic 2D Convolution"` |
| `general.name` | string | The operation name — `op_type` if the `@Executable` decorator specifies one, otherwise the Python function name |
| `op.<param_name>` | int32 / uint32 / float32 / string / array | Operation parameters passed via `@Executable(..., op_params={...})` — e.g. `op.padding`, `op.stride`, `op.groups`, `op.start_dim`. A plain Python `int`/`float` writes as a scalar; a `str` writes as a GGUF string; a `list`/`tuple` writes as an array; any other type is an error on the producer side. **Only written for params explicitly listed in `op_params`** — a param baked into the PyTorch call (e.g. `Conv2d(..., stride=2)`) but not also passed via `op_params={"stride": 2}` produces a numerically-correct `result` tensor with no way for a consumer to know `stride=2` was used. Every `@Executable` that sets a non-default PyTorch op argument must also pass it via `op_params`, or a consumer has no way to reproduce the call. |

Consumers should treat `op.*` values as the *only* source of truth for operation
parameters — not the `general.description` text. (SKaiNET's consumer used to
string-match on the description as a stopgap; that's gone as of the change that added
this document, precisely because it's unreliable — a description not containing the
word "strided" gives no signal at all, even when the underlying op genuinely used a
non-default stride.)

## Gradients

A case stores gradients when its `@Executable` sets `gradients=True`. They are computed by
PyTorch autograd for one scalar loss:

    loss = sum(result * seed)

| Tensor name | Meaning |
|---|---|
| `grad_result` | The seed: the gradient of the loss with respect to the result, with the shape of `result`. It is the value a backward pass starts from. All ones when the case gives no seed of its own |
| `grad_input_<i>` | The gradient of the loss with respect to `input_<i>`, with the shape of that input |

Rules a consumer can rely on:

- A file with any `grad_*` tensor has `grad_result`.
- An input without `grad_input_<i>` took no part in differentiation (it did not require a
  gradient); that is not a gradient of zero.
- To check its backward pass, a consumer runs the operation on the inputs, starts the backward
  pass from `grad_result`, and compares what arrives at each input with `grad_input_<i>`.
- Like every tensor, a gradient is F32 in the file. A suite states the tolerance in its README.

## Metric cases

A file whose `general.name` starts with `metric.` is a *metric case*. It does not describe
one tensor operation, but a metric that is fed batch by batch and returns one number
(accuracy, precision, recall, F1). Layout, naming and encoding are the same as above; only
the meaning of the tensors differs. The convention comes from SKaiNET's SKEEP-009.

| Item | Meaning |
|---|---|
| `general.name` | `metric.<name>`: `metric.accuracy`, `metric.precision`, `metric.recall`, `metric.f1`, and for regression `metric.mae`, `metric.mse` |
| `input_<2k>` | Predictions of batch `k`: class scores (F32), with the classes along the last dimension unless `op.dim` says otherwise |
| `input_<2k+1>` | Targets of batch `k` (F32 in the file like every tensor); read as `op.target_encoding` says |
| `result` | Exactly one element: the reference value over **all batches together** |
| `op.target_encoding` (string, required) | `index`: each value is a class index (a whole number ≥ 0), one per sample. `one_hot`: same shape as the predictions; the class is the position of the largest value. `value` (regression metrics): same shape as the predictions; each value is the target of that element, and the predictions are values, not class scores |
| `op.average` (string) | `macro`, `micro` or `binary`. Required for precision, recall and F1; absent for accuracy |
| `op.threshold` (float32, optional) | For predictions with one or two score columns: a sample is predicted positive (class 1) when its class-1 score (the only column, or the second of two) is greater than the threshold. Absent: the predicted class is the argmax |
| `op.dim` (int, optional) | The dimension of the predictions that holds the classes. Absent: the last one |

Rules a consumer can rely on:

- The inputs come in pairs, so the input count is even, and `input_0 … input_n` has no gaps.
- The reference value is computed once over the concatenation of the batches. A consumer
  feeds the batches one at a time, in order; a case with more than one batch therefore also
  checks accumulation.
- Conventions of the reference (scikit-learn): a zero denominator gives `0`; macro averaging
  runs over the classes that occur in the targets or the predictions of the case; `binary`
  reports class 1.
- A consumer should fail on a metric name or an `op.*` key it does not know, instead of
  ignoring it.
- The compared value is F32 in the file. For a value in `[0, 1]` an absolute tolerance of
  `1e-6` is enough.
- A regression metric is the mean over every element of every batch (scikit-learn's
  `mean_absolute_error` and `mean_squared_error` with uniform weights).

## Optimizer cases

A file whose `general.name` starts with `optimizer.` is an *optimizer case*. It does not
describe one tensor operation, but an optimizer that is given one gradient per step and changes
one value. Layout, naming and encoding are the same as above; only the meaning of the tensors
differs.

| Item | Meaning |
|---|---|
| `general.name` | `optimizer.<name>`: `optimizer.sgd`, `optimizer.adam`, `optimizer.adamw`, `optimizer.rmsprop`, `optimizer.adagrad`, `optimizer.adadelta`, `optimizer.adamax`, `optimizer.laprop` |
| `input_0` | The value before the first step |
| `input_<k>`, `k ≥ 1` | The gradient of step `k`, with the shape of `input_0` |
| `result` | The value after every step, stacked along a new first dimension: shape `[steps, *shape of input_0]` |
| `op.lr` (float32, required) | The learning rate |
| `op.<argument>` | Every other argument the reference optimizer was constructed with, under its `torch.optim` name: `momentum`, `weight_decay`, `alpha`, `eps`, `rho`, `lr_decay`, `initial_accumulator_value`, `amsgrad`, `decoupled_weight_decay` (LaProp only). `betas` is written as two scalars, `op.beta1` and `op.beta2`. A boolean is written as `0` or `1` |
| `op.clip_grad_norm`, `op.clip_grad_value` (float32, optional) | Not arguments of the optimizer. When written, the gradient of every step is clipped before the step: to this norm (`torch.nn.utils.clip_grad_norm_`, the gradient is multiplied by `min(1, bound / (norm + 1e-6))`), or element by element to `[-bound, bound]` (`torch.nn.utils.clip_grad_value_`) |

Rules a consumer can rely on:

- `input_0 … input_n` has no gaps, and there is at least one gradient.
- An argument that is not written has the default of the reference (`torch.optim`), not the
  default of the consumer's own optimizer. `optimizer.adamw` without `op.weight_decay` therefore
  means a weight decay of `0.01`.
- `optimizer.adam` adds the weight decay to the gradient; `optimizer.adamw` applies it to the
  value (decoupled).
- `optimizer.laprop` has no counterpart in `torch.optim`. Its reference is Algorithm 1 of
  Ziyin, Wang and Ueda (2020, arXiv:2002.04839), written in `TS-009/laprop_reference.py`. Its
  defaults are `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-15`, `weight_decay = 0`. Its weight
  decay is decoupled, `value -= lr * weight_decay * value` before the step, unless
  `op.decoupled_weight_decay` is `0`; then it is added to the gradient.
- The gradients are given, not derived from a loss. A consumer sets the gradient of step `k`
  on the value and performs one optimizer step; no model and no autograd take part.
- An `op.*` value is a float32 in the file while the reference ran with the Python literal
  (`0.1` is stored as `0.1f`). A consumer that computes in doubles should read the value back
  as the shortest decimal that gives the stored float.
- The reference computes in float32. An absolute and a relative tolerance of `1e-5` are enough.
- A consumer should fail on an optimizer name or an `op.*` key it does not know, instead of
  ignoring it.

## Dequantization cases

A file whose `general.name` starts with `dequantize.` is a *dequantization case*. It comes from
the `llamacpp` module, not from PyTorch: the reference is llama.cpp's own `dequantize_row_*`.
Layout and naming are the same as above. The encoding differs: a tensor keeps its type and
its bits.

| Item | Meaning |
|---|---|
| `general.name` | `dequantize.<TYPE>`, with the name of the GGML type: `dequantize.IQ2_XXS`, `dequantize.Q4_K`, ... |
| `input_0` | The raw blocks as they lie in a GGUF file: I8, shape `[blocks, block bytes]`. A byte above `0x7f` reads as a negative number; take its low 8 bits |
| `result` | The floats llama.cpp decodes: F32, shape `[blocks, block elements]`, written bit for bit (a NaN keeps its payload) |
| `op.case` (string) | The kind of blocks: `random`, `extremes`, `quantized`, `exponent_limits`, `all_bytes` |
| `op.block_bytes`, `op.block_elements` (int) | The size of one block and the number of floats it decodes to |
| `op.order` (int) | The position of the case in the suite. Sorting by it gives the order of the reference program: the types as llama.cpp lists them, and the cases of a type together |
| `op.llama_cpp_commit` (string) | `<hash> <date>` of the llama.cpp commit the reference was built from |

Rules a consumer can rely on:

- A decoder is correct when it reproduces every float bit for bit; no tolerance applies.
- All cases of one type have the same `op.block_bytes` and `op.block_elements`.
- All files of one run have the same `op.llama_cpp_commit`.

## Quantization cases

A file whose `general.name` starts with `quantize.` is a *quantization case*, from the
`llamacpp` module: the reference is llama.cpp's own `quantize_<type>`. It is a dequantization
case the other way round, with the same encoding: a tensor keeps its type and its bits.

| Item | Meaning |
|---|---|
| `general.name` | `quantize.<TYPE>`, with the name of the GGML type: `quantize.Q8_0`, `quantize.Q4_K`, ... |
| `input_0` | The floats to quantize: F32, shape `[blocks, block elements]`, written bit for bit |
| `result` | The blocks llama.cpp writes for them: I8, shape `[blocks, block bytes]`. A byte above `0x7f` reads as a negative number; take its low 8 bits |
| `op.case` (string) | The signal: `random`, `zeros`, `ramp`, `negative_peak`, `ties`, `large`, `small` |
| `op.accepted` (0 or 1) | 0 when llama.cpp refuses the input (it asserts). `result` is then one zero byte of shape `[1, 1]` and means nothing |
| `op.imatrix` (string) | `none`: quantized without an importance matrix. `ones`: the quantizer needs one and got a matrix of ones |
| `op.block_bytes`, `op.block_elements` (int) | The size of one block and the number of floats it holds |
| `op.order` (int) | The position of the case in the suite: the types in the order of the reference program, and the cases of a type together |
| `op.llama_cpp_commit` (string) | `<hash> <date>` of the llama.cpp commit the reference was built from |

Rules a consumer can rely on:

- A quantizer is correct when it writes every byte of `result`; no tolerance applies.
- The cases of all types have the same signals: `input_0` of `quantize.Q8_0` / `ties` holds the
  same floats as `input_0` of `quantize.Q4_0` / `ties`, in another shape.
- A consumer skips a case with `op.accepted = 0`.
- All files of one run have the same `op.llama_cpp_commit`.

## Table cases

A file whose `general.name` starts with `table.` is a *table case*, also from the `llamacpp`
module: one constant table of llama.cpp's `ggml-common.h`. It has no input.

| Item | Meaning |
|---|---|
| `general.name` | `table.<name>`, with the C name of the table: `table.iq2xxs_grid`, `table.ksigns_iq2xs`, ... |
| `result` | The bytes a little-endian C program reads through `(const uint8_t *)(table + i)`: I8, shape `[entries, bytes per entry]` |
| `op.signed` (0 or 1) | Whether the C table holds signed bytes. For an unsigned table, take the low 8 bits of each value |
| `op.order` (int) | The position of the table in the suite |
| `op.llama_cpp_commit` (string) | As for a dequantization case |

A file named `constant.<name>` holds one number in the same way: `result` is F32 with one
element (`constant.iq1_delta`).

## ONNX operator cases

A file whose `general.name` starts with `onnx.` followed by an operator of the ONNX standard,
spelled as the standard spells it (`onnx.AveragePool`, `onnx.ReduceMean`), is an *ONNX operator
case*: a model of one node, and what ONNX Runtime computes with it. Layout, naming and encoding
are the same as above. A name such as `onnx.silero_vad` is not an operator: it is a model case
of its own suite.

| Item | Meaning |
|---|---|
| `general.name` | `onnx.<Operator>` |
| `op.model` (string, required) | The model file, an ONNX `ModelProto`, as lower-case hexadecimal digits, two per byte. It is the file the reference ran |
| `op.opset` (int, required) | The version of the default operator set (`ai.onnx`) the model declares in `opset_import` |
| `input_<i>` | The value of the graph input named `input_<i>` |
| `result` | The value of the graph output named `result`, which is the output of the node named `node` |

Rules a consumer can rely on:

- A node with several outputs has the checked one named `result`; it need not be the first.
  The other outputs are not outputs of the model.
- The model has one node. Every value the node reads is either a graph input `input_<i>` or an
  initializer of the model; a consumer takes the initializers from the model, not from the case.
- `input_0 … input_n` has no gaps and matches the graph inputs of the model in number and shape.
- The model is valid for its opset: the producer checks it with `onnx.checker` before it runs.
- The model declares the shape of `result`. A consumer that wants to check its own shape
  inference can ignore the declaration.
- The settings of the node are in the model, as attributes or as initializers. They are not
  repeated as `op.*` values, so a consumer has one source for them.
- A graph input or a result is float32, bool, int64 or int32; the model says which. A case
  stores a float32 tensor as it is and a bool tensor as float32, 1 for true and 0 for false.
- An int64 or int32 graph input is stored with its type (`I64`, `I32`), every integer exact, and
  so is an int64 or int32 result (the positions of `TopK`, the sum of int64 values). A consumer
  compares such a result exactly. See "Tensor naming" for the encoding.
- One kind of case is older than that rule and keeps its form: the positions of an `ArgMax`
  with float32 input are an int64 output in the model and are stored as float32, as whole
  numbers. A consumer tells the two forms apart by the type of the stored tensor.
- An initializer has the type its operator requires (the axes of a reduction are int64).
- A consumer should treat an operator or an opset it does not support as a case it does not
  cover, and say so, instead of passing it.

## Exported model cases

A file whose `general.name` is `onnx.exported_model` is an *exported model case*: a whole network
as an exporter wrote it, and what ONNX Runtime computes with it. Layout, naming and encoding are
the same as above.

| Item | Meaning |
|---|---|
| `general.name` | `onnx.exported_model` |
| `op.model` (string, required) | The model file, an ONNX `ModelProto`, as lower-case hexadecimal digits, two per byte. It is the file the reference ran |
| `op.opset` (int, required) | The version of the default operator set (`ai.onnx`) the model declares in `opset_import` |
| `op.operators` (string, required) | The operators of the model and the number of their nodes, sorted by name: `Add:2 Clip:4 Concat:6` |
| `input_0` | The value of the graph input named `input_0`, float32 |
| `result` | The value of the graph output named `result`, float32 |

Rules a consumer can rely on:

- The model has one graph input, `input_0`, and one graph output, `result`, both float32 and
  both with a declared shape without a symbolic dimension.
- The model declares no shape for a value inside the graph: a consumer has to work them out.
- Every value that is not computed from `input_0` is an initializer or the output of a
  `Constant` node; a consumer takes them from the model, not from the case.
- The model is the file the exporter wrote, unchanged, and is valid for its opset: the
  producer checks it with `onnx.checker` before it runs.
- The largest absolute value of `result` is between 0.1 and 100.
- `op.model` can be longer than 65535 characters, which is the limit of a string constant in a
  class file: a consumer that keeps the cases as source code has to split it.
- A consumer should treat an operator or an opset it does not support as a case it does not
  cover, and say so, instead of passing it.

## Where a reference value comes from

A stored value is the reference, and a consumer does not need to know how it was made. A suite
still has to say it, in its README, because the answer decides how far the value can be trusted.

- **A library.** Most suites store what a reference library returns (PyTorch, scikit-learn,
  ONNX Runtime, llama.cpp). That is right as long as the library is right for these inputs.
- **The mathematics, when a library is known to be wrong.** A library can have a defect of its
  own. The first such cases are `TS-021` and `TS-022`. For `TS-021`: `torch.softmax`, `torch.log_softmax` and
  `torch.nn.functional.cross_entropy` lose the gradient of a dominating logit (Barron et al.
  2026, arXiv:2610.31642), in float64 as well, only at a larger margin. A suite for such inputs
  does not store the library's answer. It computes a form that is exact for these inputs, and
  asserts every value and every gradient against arithmetic with far more digits (`mpmath`,
  50 digits) before the case is stored.

Rules for a suite of the second kind:

- Its README names the defect, the source that describes it, and the form it uses instead.
- The check against high-precision arithmetic is part of the case, so a case that does not
  agree is never written.
- It states a tolerance that can see the defect. An absolute tolerance sized for ordinary
  values hides an error in a value of `1e-8`.
- It says what the library returns for one of its inputs, so a reader can see the difference,
  and so a later version of the library that has fixed the defect is noticed.

## What's not covered by this contract yet

- **Non-numeric metadata beyond description/name/op.\*** — nothing else is currently
  written or read.
- **Versioning** — there's no format version field. A breaking change to this contract
  (renaming a convention, changing encoding) needs a coordinated update on both sides;
  there's currently no automated way to detect a mismatch other than tests failing.
