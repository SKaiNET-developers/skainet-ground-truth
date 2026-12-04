import torch
import torch.nn.functional as F

from gt.core import Executable

# UC-001: zero padding and cropping of the two spatial dimensions (see TS-017/README.md)
#
# `pad` and `crop` are [left, right, top, bottom], the order of torch.nn.functional.pad.


def _input(seed, shape=(2, 3, 5, 6)):
    g = torch.Generator().manual_seed(seed)
    return g, torch.randn(*shape, generator=g).double().requires_grad_()


def _pad(seed, pad):
    g, x = _input(seed)
    out = F.pad(x, tuple(pad), mode="constant", value=0.0)
    return [x], out, torch.randn(*out.shape, generator=g).double()


def _crop(seed, crop):
    g, x = _input(seed)
    left, right, top, bottom = crop
    out = x[:, :, top:x.shape[2] - bottom, left:x.shape[3] - right]
    return [x], out, torch.randn(*out.shape, generator=g).double()


PAD_SAME = {"pad": [1, 1, 1, 1]}
PAD_EACH = {"pad": [1, 2, 3, 4]}
PAD_WIDTH = {"pad": [2, 0, 0, 0]}
PAD_NONE = {"pad": [0, 0, 0, 0]}
CROP_SAME = {"crop": [1, 1, 1, 1]}
CROP_EACH = {"crop": [1, 2, 0, 3]}
CROP_HEIGHT = {"crop": [0, 0, 2, 1]}
CROP_NONE = {"crop": [0, 0, 0, 0]}


@Executable("Zero padding, 1 on every side", op_type="zero_pad2d", op_params=PAD_SAME, gradients=True)
def pad_same():
    return _pad(17101, PAD_SAME["pad"])


@Executable("Zero padding, another amount on every side", op_type="zero_pad2d", op_params=PAD_EACH, gradients=True)
def pad_each():
    return _pad(17102, PAD_EACH["pad"])


@Executable("Zero padding on the left only", op_type="zero_pad2d", op_params=PAD_WIDTH, gradients=True)
def pad_left():
    return _pad(17103, PAD_WIDTH["pad"])


@Executable("Zero padding of nothing", op_type="zero_pad2d", op_params=PAD_NONE, gradients=True)
def pad_none():
    return _pad(17104, PAD_NONE["pad"])


@Executable("Cropping, 1 on every side", op_type="crop2d", op_params=CROP_SAME, gradients=True)
def crop_same():
    return _crop(17105, CROP_SAME["crop"])


@Executable("Cropping, another amount on every side", op_type="crop2d", op_params=CROP_EACH, gradients=True)
def crop_each():
    return _crop(17106, CROP_EACH["crop"])


@Executable("Cropping of the height only", op_type="crop2d", op_params=CROP_HEIGHT, gradients=True)
def crop_height():
    return _crop(17107, CROP_HEIGHT["crop"])


@Executable("Cropping of nothing", op_type="crop2d", op_params=CROP_NONE, gradients=True)
def crop_none():
    return _crop(17108, CROP_NONE["crop"])
