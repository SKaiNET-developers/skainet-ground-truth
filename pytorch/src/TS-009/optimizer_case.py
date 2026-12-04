import torch

# Shared by the UC files of TS-009 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.


def trajectory(optimizer_class, params, seed, steps=5, shape=(2, 3)):
    """An optimizer case: ([start, grad_1, ..., grad_n], value after every step).

    `params` is the same dict the case passes as `op_params`, so what the fixture records is
    what the reference ran with. `beta1`/`beta2` become `betas`, and `amsgrad` a bool.
    """
    kwargs = dict(params)
    if "beta1" in kwargs or "beta2" in kwargs:
        defaults = optimizer_class([torch.nn.Parameter(torch.zeros(1))]).defaults["betas"]
        kwargs["betas"] = (kwargs.pop("beta1", defaults[0]), kwargs.pop("beta2", defaults[1]))
    if "amsgrad" in kwargs:
        kwargs["amsgrad"] = bool(kwargs["amsgrad"])

    g = torch.Generator().manual_seed(seed)
    start = torch.randn(*shape, generator=g)
    gradients = [torch.randn(*shape, generator=g) for _ in range(steps)]

    value = torch.nn.Parameter(start.clone())
    optimizer = optimizer_class([value], **kwargs)
    after = []
    for gradient in gradients:
        optimizer.zero_grad()
        value.grad = gradient.clone()
        optimizer.step()
        after.append(value.detach().clone())
    return [start, *gradients], torch.stack(after)
