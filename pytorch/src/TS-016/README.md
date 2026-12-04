# TS-016: Regression losses (MSLE and MAPE)

This test suite holds operation cases for two losses: the mean squared logarithmic error and
the mean absolute percentage error, forward and backward.

How a case is written:
- `op_type` is `msle_loss` or `mape_loss`.
- `input_0` holds the predictions and `input_1` the targets, with the same shape.
- `op_params` holds `reduction`: `mean` (one value), `sum` (one value) or `none` (one value
  per element, in the shape of the inputs).
- Every case stores the gradient of the predictions, see "Gradients" in `CONTRACT.md`. The
  targets have no gradient.

Definitions, per element:
- `msle = (log(1 + max(pred, 0)) - log(1 + max(target, 0)))^2`. A value below zero counts as
  zero, as in Keras.
- `mape = 100 * |target - pred| / max(|target|, 1e-7)`. The result is in percent, as in Keras.

Reference: the formulas above in PyTorch (`loss_case.py`), which also give the gradient. The
mean over all elements is asserted against scikit-learn (`mean_squared_log_error`, and
`100 * mean_absolute_percentage_error`) to 12 digits when the fixtures are generated.

Use Cases (UC files):
- UC-001: MSLE with the three reductions, with one value per sample, and with predictions
  below zero (5 cases). scikit-learn rejects a negative value, so the last case has the
  formula alone.
- UC-002: MAPE with the three reductions and with one value per sample (4 cases)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-016 results`

Notes:
- The MAPE targets have a magnitude of at least `0.5`. A target near zero makes the value and
  its gradient depend on the epsilon alone, which a float32 implementation cannot be held to.
- The data is float32 values, computed on in float64 and stored as float32. A MAPE value is of
  the order of 10 to 1000, so compare it with a relative tolerance (`1e-5`).
