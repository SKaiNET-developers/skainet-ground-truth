import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exported_model import exported_case, picture, seeded  # noqa: E402
from networks import MobileDetectorBody  # noqa: E402

# UC-001: the fixed-shape part of an SSDlite-style detector (see TS-026/README.md)

G = globals()
# 40x40: the maps of the pyramid are 5x5 and 3x3 (and 10x10 in UC-002), so a map is resized
# by a factor that is not a whole number, as it happens with pictures of any real size.
PICTURE = picture(26101, 1, 3, 40, 40)

for opset in (13, 17):
    exported_case(G, f"mobile_detector_body_opset_{opset}",
                  f"MobileNetV3-style backbone, pyramid and depthwise heads, exported at opset {opset}",
                  seeded(MobileDetectorBody(), 26100), PICTURE, opset)
