"""Prints which conv_transpose2d argument combinations PyTorch rejects.

Not a use case: the file name does not start with "UC-", so the gt runner does not load it.
A rejected call has no output, so it cannot be a fixture. The table in README.md was written
from this script's output; run it again after a PyTorch upgrade:

    python src/TS-010/rejected_arguments.py
"""
import torch
import torch.nn.functional as F

C_IN, C_OUT, IN_H, IN_W, K_H, K_W = 4, 4, 3, 4, 3, 2

PROBES = [
    ("output_padding 2 with stride 2, dilation 1", dict(stride=(2, 2), output_padding=(2, 2))),
    ("output_padding 1 with stride 1, dilation 1", dict(output_padding=(1, 1))),
    ("output_padding 1 with stride 1, dilation 2", dict(output_padding=(1, 1), dilation=(2, 2))),
    ("groups 3 with 4 input channels", dict(groups=3)),
    ("padding 3 (larger than the output)", dict(padding=(3, 3))),
    ("padding -1", dict(padding=(-1, -1))),
    ("stride 0", dict(stride=(0, 0))),
]


def probe(label, weight, **kwargs):
    x = torch.randn(1, C_IN, IN_H, IN_W)
    try:
        y = F.conv_transpose2d(x, weight, **kwargs)
        print(f"accepted  {label}: output {list(y.shape)}")
    except Exception as e:  # noqa: BLE001 - report whatever PyTorch raises
        print(f"rejected  {label}: {type(e).__name__}: {str(e).splitlines()[0]}")


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}")
    for label, kwargs in PROBES:
        probe(label, torch.randn(C_IN, C_OUT, K_H, K_W), **kwargs)
    probe("weight with 3 input channels for a 4-channel input", torch.randn(3, C_OUT, K_H, K_W))
