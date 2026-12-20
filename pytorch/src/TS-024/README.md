# TS-024: Comparisons, logic and where (torch reference)

This test suite holds operation cases for the operations that produce or use a boolean tensor:
the six comparisons, the four logic operations and `where`, the last one forward and backward.

How a case is written:
- `op_type` names the operation: `greater`, `greater_equal`, `less`, `less_equal`, `equal`,
  `not_equal` (`torch.gt`, `ge`, `lt`, `le`, `eq`, `ne`), `logical_not`, `logical_and`,
  `logical_or`, `logical_xor` (the functions of that name in `torch`) and `where`
  (`torch.where`).
- A boolean tensor is stored as float32 like every other tensor: `1.0` where true, `0.0` where
  false. This holds for the result of a comparison or a logic operation, for the operands of
  a logic operation, and for the condition of `where`.
- A comparison has its operands as `input_0` and `input_1`, a logic operation too
  (`logical_not` has `input_0` only). `where` has the condition as `input_0` and the two
  branches as `input_1` (taken where the condition is true) and `input_2`.
- No case has `op_params`.
- A `where` case stores `grad_result`, `grad_input_1` and `grad_input_2`, see "Gradients" in
  `CONTRACT.md`. The condition has no gradient, so there is no `grad_input_0`.

Reference library: PyTorch (`torch`).

Use Cases (UC files):
- UC-001: the six comparisons on twelve fixed pairs: equal, smaller and larger values, both
  signs of zero, both infinities, the smallest positive float32, and NaN on either side and on
  both (6 cases)
- UC-002: the six comparisons of operands that broadcast, `[3, 1, 4]` against `[2, 1]`, and
  two cases with an operand of one value (8 cases)
- UC-003: logic: the truth table of each operation, and operands that broadcast (7 cases)
- UC-004: `where`, forward and backward: one shape, all three operands broadcasting, a
  condition that broadcasts, a condition that is true everywhere, and minus infinity in the
  branch that is not chosen (5 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-024 results`

Notes:
- Nothing in this suite is rounded: a boolean is `1.0` or `0.0` and `where` copies its values.
  A consumer can compare with a tolerance of zero.
- A comparison with NaN is false, except `not_equal`, which is true. Negative zero equals zero.
- The operands of the cases of UC-002 are whole numbers from -2 to 2, so that equal pairs are
  common, and the one value of the last two cases is 0. No case has a result that is all true
  or all false.
- The case with minus infinity is how a mask is applied before a softmax. Its result holds
  minus infinity and no NaN. Its loss, `sum(result * grad_result)`, is not finite; the stored
  gradients are finite all the same, because the gradient of `where` does not read the values.
  A consumer that seeds its backward pass from the value of the loss gets NaN here.
- A consumer without a boolean type can run the suite on numbers: a comparison then returns
  `1.0` and `0.0`.
- The suite needs a gradienttracer that stores gradients (`@Executable(..., gradients=True)`).
