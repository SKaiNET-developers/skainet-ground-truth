import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

from gt.core import Executable

# UC-005: mean absolute error and mean squared error (metric cases, see TS-008/README.md)
#
# A regression metric case has `target_encoding = "value"`: the targets are values with the
# shape of the predictions. The reference is computed over all batches together, on the
# float32 values the fixture stores.

VALUE = {"target_encoding": "value"}

REFERENCES = {"mae": mean_absolute_error, "mse": mean_squared_error}


def _case(name, seed, batch_shapes):
    g = torch.Generator().manual_seed(seed)
    inputs = []
    for shape in batch_shapes:
        targets = torch.randn(*shape, generator=g)
        inputs += [targets + 0.5 * torch.randn(*shape, generator=g), targets]
    width = batch_shapes[0][1]
    y_pred = torch.cat([t.reshape(-1, width) for t in inputs[0::2]]).double().numpy()
    y_true = torch.cat([t.reshape(-1, width) for t in inputs[1::2]]).double().numpy()
    return inputs, torch.tensor([REFERENCES[name](y_true, y_pred)])


@Executable("MAE, one output, one batch", op_type="metric.mae", op_params=VALUE)
def mae_one_batch():
    return _case("mae", 8501, [(32, 1)])


@Executable("MAE, three outputs, two batches of different size", op_type="metric.mae", op_params=VALUE)
def mae_two_batches():
    return _case("mae", 8502, [(32, 3), (20, 3)])


@Executable("MSE, one output, one batch", op_type="metric.mse", op_params=VALUE)
def mse_one_batch():
    return _case("mse", 8503, [(32, 1)])


@Executable("MSE, three outputs, two batches of different size", op_type="metric.mse", op_params=VALUE)
def mse_two_batches():
    return _case("mse", 8504, [(32, 3), (20, 3)])
