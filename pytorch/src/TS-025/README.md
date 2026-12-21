# TS-025: 64-bit integers (torch reference)

This test suite holds operation cases on tensors of 64-bit integers: conversions to and from
int64, arithmetic, comparisons, `where`, `sum`, and int64 as an index.

How a case is written:
- A tensor of dtype int64 or int32 is stored with that dtype, as the GGUF tensor type `I64` or
  `I32`, so every integer is exact. Every case sets `integers=True` for that. A tensor of
  another dtype is stored as float32 like in every other suite; a boolean tensor is `1.0` where
  true and `0.0` where false.
- `op_type` names the operation: `convert` (`Tensor.to`), `add`, `subtract`, `multiply`,
  `divide` (`torch.div` with `rounding_mode="trunc"`), `greater`, `greater_equal`, `less`,
  `less_equal`, `equal`, `not_equal`, `where`, `sum`, `index_select`, `gather` and `argmax`.
- A `convert` case has `op.from` and `op.to`, each one of `int64`, `int32`, `float32` and
  `bool`. `sum`, `index_select`, `gather` and `argmax` have `op.dim`; a `sum` that keeps its
  axis has `op.keepdim = 1`.
- An operation with two operands has them as `input_0` and `input_1`. `where` has the
  condition as `input_0` and the branches as `input_1` and `input_2`. `index_select` and
  `gather` have the table as `input_0` and the indices as `input_1`.
- No case stores gradients.

Reference library: PyTorch (`torch`).

Use Cases (UC files):
- UC-001: conversions: int32, float32 and bool to int64, and int64 to int32, float32 and bool
  (6 cases)
- UC-002: arithmetic: sum, difference and product of integers a float64 cannot hold, a sum and
  a product past the end of the range, a quotient, and two cases that broadcast (8 cases)
- UC-003: the six comparisons of neighbours that are the same number as a float, and two cases
  that broadcast (8 cases)
- UC-004: `where` with int64 branches (2 cases) and `sum` of everything, along an axis, and
  along the last axis keeping it (3 cases)
- UC-005: `index_select` and `gather` by int64 indices, from a float table and from an int64
  table, and `argmax` with its int64 result (5 cases). `gather` is a lookup of rows (`x[index]`),
  not `torch.gather`: the result has the shape of the indices followed by the shape of a row.

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-025 results`

Notes:
- Nothing in this suite is rounded except the result of int64 to float32. A consumer compares
  integer results for equality.
- The values are chosen so that a consumer which computes in float32 or float64 fails:
  2^24 + 1, 2^31, 2^53 + 1 and both ends of the range appear in most cases.
- Arithmetic past the end of the range wraps around, as two's complement does: the largest
  value plus 1 is the smallest. The quotient is cut toward zero: -7 / 2 is -3.
- int64 to int32 keeps the low 32 bits: 2^31 becomes -2^31, and 2^32 + 1 becomes 1.
- float32 to int64 drops the fraction, toward zero. No case converts NaN, an infinity or a
  float outside the range of int64: what `torch` returns for those depends on the CPU.
- No case divides by zero, for the same reason.
- The suite needs a gradienttracer that keeps integers (`@Executable(..., integers=True)`).
