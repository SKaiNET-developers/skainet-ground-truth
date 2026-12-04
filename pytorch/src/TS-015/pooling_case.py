import torch
import torch.nn.functional as F

# Shared by the UC files of TS-015 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.


def _global(reduce, x, params):
    """Reduce H and W of `[N, C, H, W]`; the result is `[N, C]`, or `[N, C, 1, 1]` with keep_dims."""
    out = reduce(x, 1)
    return out if params.get("keep_dims", 0) else out.flatten(1)


def _avg_pool1d(x, params):
    kwargs = dict(params)
    if "count_include_pad" in kwargs:
        kwargs["count_include_pad"] = bool(kwargs["count_include_pad"])
    return F.avg_pool1d(x, **kwargs)


# name -> the reference; `params` is the dict the case passes as `op_params`.
REFERENCES = {
    "global_avg_pool2d": lambda x, params: _global(F.adaptive_avg_pool2d, x, params),
    "global_max_pool2d": lambda x, params: _global(F.adaptive_max_pool2d, x, params),
    "max_pool1d": lambda x, params: F.max_pool1d(x, **params),
    "avg_pool1d": _avg_pool1d,
}


def with_gradients(name, params, seed, shape):
    """A case with gradients on random values: ([input], output, seed of the backward pass).

    The data is float32 values computed on in float64, so the stored reference is the float32
    nearest to the exact result. Random values have no ties, so the gradient of a maximum is
    not a matter of convention.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g).double().requires_grad_()
    out = REFERENCES[name](x, params)
    d_out = torch.randn(*out.shape, generator=g).double()  # loss = sum(output * d_out)
    return [x], out, d_out
