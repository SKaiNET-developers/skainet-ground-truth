import torch
import torch.nn.functional as F
from torch import nn

# The networks of TS-026 (see README.md): narrow versions of the fixed-shape part of two
# detectors, built here in code. Nothing is downloaded and no pretrained weight is used.
# Not a use case: the file name does not start with "UC-".

ANCHORS = 2
CLASSES = 3


def conv_act(inputs, outputs, kernel, stride=1, groups=1, activation=None):
    """A convolution with a bias, and an activation where one is given.

    There is no batch normalization in these networks. The exporter folds one into the
    convolution before it, and that arithmetic rounds differently on another CPU: the weights of
    the stored model would then differ in their last bit from one machine to the next, and a
    consumer that checks its copy of the suite against a fresh one would fail. Without it the
    exporter stores every weight as it was drawn.
    """
    layers = [nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups)]
    if activation is not None:
        layers.append(activation())
    return nn.Sequential(*layers)


class SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Conv2d(channels, channels // 4, 1)
        self.expand = nn.Conv2d(channels // 4, channels, 1)
        self.gate = nn.Hardsigmoid()

    def forward(self, x):
        return x * self.gate(self.expand(F.relu(self.reduce(self.pool(x)))))


class InvertedResidual(nn.Module):
    """The block of MobileNetV3: expand, depthwise, squeeze and excite, project."""

    def __init__(self, inputs, expanded, outputs, stride, activation):
        super().__init__()
        self.residual = stride == 1 and inputs == outputs
        self.body = nn.Sequential(
            conv_act(inputs, expanded, 1, activation=activation),
            conv_act(expanded, expanded, 3, stride, groups=expanded, activation=activation),
            SqueezeExcite(expanded),
            conv_act(expanded, outputs, 1),
        )

    def forward(self, x):
        return x + self.body(x) if self.residual else self.body(x)


class Pyramid(nn.Module):
    """A feature pyramid: 1x1 on every level, the coarser level resized to the finer one and added."""

    def __init__(self, channels, width):
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.smooth = nn.ModuleList(nn.Conv2d(width, width, 3, padding=1) for _ in channels)

    def forward(self, levels):
        maps = [lateral(level) for lateral, level in zip(self.lateral, levels)]
        for i in range(len(maps) - 2, -1, -1):
            # The size of the finer map, as torchvision's FeaturePyramidNetwork asks for it:
            # the exporter writes a Resize with `sizes`, computed from a Shape.
            maps[i] = maps[i] + F.interpolate(maps[i + 1], size=maps[i].shape[-2:], mode="nearest")
        return [smooth(m) for smooth, m in zip(self.smooth, maps)]


def flat(x, last):
    """[N, A * last, H, W] to [N, H * W * A, last], as the heads of torchvision's detectors do."""
    n = x.shape[0]
    return x.permute(0, 2, 3, 1).reshape(n, -1, last)


class MobileDetectorBody(nn.Module):
    """The fixed-shape part of an SSDlite: a MobileNetV3-style backbone, a pyramid, depthwise heads."""

    def __init__(self):
        super().__init__()
        self.stem = conv_act(3, 8, 3, 2, activation=nn.Hardswish)
        self.stage1 = InvertedResidual(8, 16, 12, 2, nn.ReLU)
        self.stage2 = nn.Sequential(InvertedResidual(12, 32, 16, 2, nn.Hardswish),
                                    InvertedResidual(16, 32, 16, 1, nn.Hardswish))
        self.stage3 = InvertedResidual(16, 48, 24, 2, nn.Hardswish)
        self.pyramid = Pyramid([16, 24], 16)

        def head(outputs):
            return nn.Sequential(conv_act(16, 16, 3, groups=16, activation=nn.ReLU6), nn.Conv2d(16, outputs, 1))

        self.classes = nn.ModuleList(head(ANCHORS * CLASSES) for _ in range(2))
        self.boxes = nn.ModuleList(head(ANCHORS * 4) for _ in range(2))

    def forward(self, x):
        c4 = self.stage2(self.stage1(self.stem(x)))
        levels = self.pyramid([c4, self.stage3(c4)])
        classes = torch.cat([flat(h(level), CLASSES) for h, level in zip(self.classes, levels)], dim=1)
        boxes = torch.cat([flat(h(level), 4) for h, level in zip(self.boxes, levels)], dim=1)
        return torch.cat([classes, boxes], dim=2)


class Bottleneck(nn.Module):
    """The block of ResNet-50: 1x1, 3x3, 1x1, and a 1x1 on the shortcut where the shape changes."""

    def __init__(self, inputs, middle, outputs, stride):
        super().__init__()
        self.body = nn.Sequential(conv_act(inputs, middle, 1, activation=nn.ReLU),
                                  conv_act(middle, middle, 3, stride, activation=nn.ReLU),
                                  conv_act(middle, outputs, 1))
        self.shortcut = None if stride == 1 and inputs == outputs else conv_act(inputs, outputs, 1, stride)

    def forward(self, x):
        return F.relu(self.body(x) + (x if self.shortcut is None else self.shortcut(x)))


class ResidualDetectorBody(nn.Module):
    """The fixed-shape part of a RetinaNet: a ResNet-style backbone, a pyramid with one more
    level, and heads that are shared by the levels."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv_act(3, 8, 7, 2, activation=nn.ReLU), nn.MaxPool2d(3, 2, 1))
        self.layer1 = nn.Sequential(Bottleneck(8, 4, 16, 1), Bottleneck(16, 4, 16, 1))
        self.layer2 = Bottleneck(16, 8, 24, 2)
        self.layer3 = Bottleneck(24, 8, 32, 2)
        self.pyramid = Pyramid([16, 24, 32], 16)
        self.extra = nn.Conv2d(16, 16, 3, 2, 1)

        def head(outputs):
            return nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, outputs, 3, padding=1))

        self.classes = head(ANCHORS * CLASSES)
        self.boxes = head(ANCHORS * 4)

    def forward(self, x):
        c3 = self.layer1(self.stem(x))
        c4 = self.layer2(c3)
        levels = self.pyramid([c3, c4, self.layer3(c4)])
        levels.append(self.extra(levels[-1]))
        classes = torch.cat([flat(self.classes(level), CLASSES) for level in levels], dim=1)
        boxes = torch.cat([flat(self.boxes(level), 4) for level in levels], dim=1)
        return torch.cat([classes, boxes], dim=2)
