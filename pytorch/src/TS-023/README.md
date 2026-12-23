# TS-023: ONNX operators (ONNX Runtime reference)

This test suite holds *ONNX operator cases*: a model of one node, its inputs, and the result of
ONNX Runtime. A consumer imports the model and must give the same result. The suite is the
reference for an ONNX importer, operator by operator and opset by opset.

Reference: ONNX Runtime (`onnxruntime`, CPU provider). The models are written with the `onnx`
package and checked by `onnx.checker` before they are stored. Both versions are pinned in
`requirements.txt`.

How a case is written (see "ONNX operator cases" in `CONTRACT.md`):
- `op_type` is `onnx.<Operator>` with the operator as ONNX spells it: `onnx.AveragePool`.
- `op.model` is the model file as a hexadecimal string. It is the file ONNX Runtime ran.
- `op.opset` is the opset of the model. Most cases use 20; an operator that changed its form
  between opsets 13 and 20 has a case on each side of the change.
- `input_<i>` is the graph input `input_<i>` of the model. A value the model stores (a weight,
  the axes of a reduction, the scales of a resize) is an initializer inside the model and is
  not an input of the case.
- A boolean graph input or result is declared as `BOOL` in the model and stored in the case as
  float32, 1 for true and 0 for false. The model says which inputs are boolean.
- An int64 or int32 graph input or result is declared with that type in the model and stored
  in the case with that type (`I64`, `I32`), so every integer is exact and a consumer compares
  it exactly. This holds from UC-014 on. The `ArgMax` cases of UC-010 are older and keep
  their positions as float32.
- The node is named `node` and its output `result`. The model declares the shape of `result`.
  A node with several outputs (`Split`, `LSTM`) has one case per output that is checked: the
  output named `result` is the one the case holds, the others have other names or none.

`onnx_case.py` builds the model, runs it and defines the case; a UC file is a list of calls
to it.

Use Cases (UC files):
- UC-001: pooling: `MaxPool` and `AveragePool` with strides, padding, a rectangular kernel and
  `count_include_pad`; `GlobalAveragePool` and `GlobalMaxPool` (13 cases)
- UC-002: `Flatten` over every position of the axis, `Identity`, `Dropout` at inference, and
  nearest-neighbour `Resize` with whole-number scales (14 cases)
- UC-003: `ReduceMean` with its axes as attribute (opsets 13 and 17) and as input (opsets 18
  and 20), and `ReduceSum` (13 cases)
- UC-004: activations: `HardSigmoid`, `HardSwish`, `Elu`, `LeakyRelu`, `Relu`, `Sigmoid`,
  `Tanh`, `PRelu` and `Softmax` over each axis (18 cases)
- UC-005: element-wise: `Max`, `Min` and `Sum` over one to three inputs, `Add`, `Sub`, `Mul`
  and `Div` with broadcasting, `Neg`, `Abs`, `Exp`, `Log`, `Sqrt` and `Pow` (26 cases)
- UC-006: the layers of a classifier with stored weights: `Gemm`, `Conv` in one and two
  dimensions, `BatchNormalization` at inference and `Clip` (14 cases)

- UC-007: operators that move values without changing them: `Concat`, `Transpose`, `Reshape`
  with `0` and `-1`, `Squeeze`, `Unsqueeze`, `Slice` with negative and out-of-range bounds and
  with a step, `Split` by sizes and into equal parts, `Gather` of one stored index (37 cases)
- UC-008: `MatMul` with batches and a vector, `ConvTranspose` in one and two dimensions, `Pad`
  with zeros and in reflect mode, and `LSTM` (20 cases)
- UC-009: the operators of a transformer block: `Erf`, `Reciprocal`, `Gelu` in its exact and
  `tanh` forms, `LogSoftmax` over each axis, and `LayerNormalization` over the last axis and
  over several axes, with and without a bias (17 cases)
- UC-010: `Expand` and `Tile`, `ReduceMax` and `ReduceMin` in both forms of their axes,
  `ArgMax` (also with equal values), `Sin`, `Cos` and `Sign` (28 cases)
- UC-011: `InstanceNormalization` with one, two and three spatial axes, and `GRU` in both
  forms of `linear_before_reset`, with and without a bias, from a zero and a given state (12 cases)
- UC-012: boolean values: `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual` and `Equal` with
  broadcasting and against a stored value, `Not`, `And`, `Or` and `Xor` with a stored mask,
  `Where` with a condition that broadcasts, and `Cast` to and from bool (39 cases)
- UC-013: `Floor` and `Ceil`, also of zeros of both signs, of values next to a whole number
  and of values beyond the range of an integer, and `Slice` with steps on one and on several
  axes, with bounds counted from the end, and backwards (18 cases)
- UC-014: integer tensors through the operators that read and give them, with values a
  float32 (beyond 2^24), an int32 (beyond 2^31) and a float64 (beyond 2^53) cannot hold:
  arithmetic, comparisons of values that are equal as floats, `Where`, `Max`, `Min`, `Clip`
  with int64 bounds, reductions, `Cast` between int64, int32, float and bool, the operators
  that move values, and `Gather` by int64 and int32 indices given at run time (42 cases)
- UC-015: the index operators of a detection model: `TopK` of the largest and the smallest,
  over each axis, with equal values and of int64 values, its values and its positions as
  separate cases; `GatherElements` along each axis, with positions counted from the end and
  int32 indices; `GatherND` of elements, rows and planes, with batch axes (55 cases)
- UC-016: `ScatterND` of elements, rows and planes, with positions counted from the end and
  with the reductions `add`, `mul`, `max` and `min` where an element is written twice; and
  `NonMaxSuppression` with both box formats, flipped corners, several batches and classes,
  and every threshold, on the example of the standard and on random boxes (34 cases)
- UC-017: `RoiAlign` with both modes and both coordinate forms, fixed and adaptive numbers of
  sample points, a scale, regions past the border of the map, regions that are a point and
  with flipped corners, and the form of opsets 13 to 15 (25 cases)
- UC-018: `Round` with halves of both signs and parities, `ArgMin` with its positions as
  int64, over each axis, with equal values and with `select_last_index`, `ReduceProd` in both
  forms of its axes, with zeros and of integers, `CumSum` along each axis, of integers, and
  in its `reverse` and `exclusive` forms, and `Mod` with every pair of signs, with and
  without `fmod`, of int64, int32 and float values (42 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-023 results`

Notes:
- The float data is float32 and ONNX Runtime computes in float32. For a float32
  implementation an absolute and a relative tolerance of `1e-5` are enough. An integer result
  is exact.
- No integer case overflows or divides by zero: the standard does not say what either gives.
- `Mod` with `fmod=1` of integers: ONNX Runtime computes it in float64, so beyond 2^53 its
  result is not the remainder ((2^53 + 1) mod 2 gives 0). The integer cases with `fmod` stay
  within 2^53; those without it go beyond and are exact.
- `TopK` with equal values gives the one at the lower position first, for the largest and for
  the smallest; the standard says so, and the cases with equal values hold it. There is no
  case with `sorted = 0`: the order of such a result is not defined.
- The result of `NonMaxSuppression` is a list of `[batch, class, box]` rows whose length
  depends on the values. The model declares the length ONNX Runtime gave; a consumer cannot
  work it out from the shapes of the inputs. The scores of a case are all different, so the
  order of the rows is the same for every implementation.
- `RoiAlign` with `mode=max` is stored as ONNX Runtime computes it: the largest of the four
  neighbours of any sample point after each is multiplied by its weight, not the largest
  interpolated value the text of the standard describes. The reference implementation of ONNX
  gives the same values to the last bit, so this is what an importer has to match.
- A `ScatterND` case without a reduction writes no element twice: the standard leaves open
  which update stays.
- ONNX Runtime 1.19.2 has no `Relu` and no `ArgMax` of int64 values, although the standard
  allows both, so the suite has no case of them. `GatherND` takes int64 indices only.
- The values are random with a fixed seed, apart from the hard activations, whose inputs lie
  on both sides of every point where the formula changes.
- What the suite leaves out, because the reference does not run it: `Upsample` (deprecated
  since opset 10; ONNX Runtime refuses it in a model of opset 13) and operators that are not
  part of the standard.
- `ReduceMean` with `noop_with_empty_axes = 1` is stored with an empty `axes` input. ONNX
  Runtime 1.19.2 fails on the same node when the input is left out ("Reduction on all axes,
  output size should be 1").
- A model is a few hundred bytes, the largest about 1 kB, so the string stays small.
