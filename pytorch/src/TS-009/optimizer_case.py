import torch

# Shared by the UC files of TS-009 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.


def trajectory(optimizer_class, params, seed, steps=5, shape=(2, 3), gradient_scale=1.0):
    """An optimizer case: ([start, grad_1, ..., grad_n], value after every step).

    `params` is the same dict the case passes as `op_params`, so what the fixture records is
    what the reference ran with. `beta1`/`beta2` become `betas`, and `amsgrad` a bool.
    `clip_grad_norm` and `clip_grad_value` are not arguments of the optimizer: the gradient of
    every step is clipped with `torch.nn.utils.clip_grad_norm_` / `clip_grad_value_` before
    the step. `gradient_scale` multiplies the random gradients; the default leaves them as
    they are drawn.
    """
    kwargs = dict(params)
    clip_norm = kwargs.pop("clip_grad_norm", None)
    clip_value = kwargs.pop("clip_grad_value", None)
    if "beta1" in kwargs or "beta2" in kwargs:
        defaults = optimizer_class([torch.nn.Parameter(torch.zeros(1))]).defaults["betas"]
        kwargs["betas"] = (kwargs.pop("beta1", defaults[0]), kwargs.pop("beta2", defaults[1]))
    for flag in ("amsgrad", "decoupled_weight_decay"):
        if flag in kwargs:
            kwargs[flag] = bool(kwargs[flag])

    g = torch.Generator().manual_seed(seed)
    start = torch.randn(*shape, generator=g)
    gradients = [torch.randn(*shape, generator=g) * gradient_scale for _ in range(steps)]

    value = torch.nn.Parameter(start.clone())
    optimizer = optimizer_class([value], **kwargs)
    after = []
    for gradient in gradients:
        optimizer.zero_grad()
        value.grad = gradient.clone()
        if clip_norm is not None:
            torch.nn.utils.clip_grad_norm_([value], max_norm=clip_norm)
        if clip_value is not None:
            torch.nn.utils.clip_grad_value_([value], clip_value=clip_value)
        optimizer.step()
        after.append(value.detach().clone())
    return [start, *gradients], torch.stack(after)
