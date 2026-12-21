import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, int64, onnx_case, randn  # noqa: E402

# UC-017: RoiAlign, which reads a grid of fixed size out of each region of a feature map
# (see TS-023/README.md)

G = globals()

MAP = randn(29001, 2, 3, 12, 16)

# Regions [x1, y1, x2, y2] in the coordinates of the picture: inside the map, of uneven size,
# reaching past its border, a single point, and one with its corners the other way round.
INSIDE = float32(1.0, 1.0, 9.0, 7.0, 0.0, 0.0, 15.0, 11.0, 4.5, 2.25, 11.75, 9.5).reshape(3, 4)
UNEVEN = float32(0.3, 0.7, 13.1, 4.9, 6.2, 1.1, 7.9, 10.6).reshape(2, 4)
OUTSIDE = float32(-3.0, -2.0, 6.0, 5.0, 10.0, 8.0, 20.0, 15.0, -4.0, -4.0, -1.5, -1.5).reshape(3, 4)
POINT = float32(5.0, 5.0, 5.0, 5.0, 3.25, 7.5, 3.25, 7.5).reshape(2, 4)
FLIPPED = float32(9.0, 7.0, 1.0, 1.0).reshape(1, 4)


def roi_align(name, description, rois, batch, feature_map=MAP, opset=20, **attributes):
    """The regions and their batch positions are inputs: a detector computes them."""
    onnx_case(G, f"roi_align_{name}", f"RoiAlign {description}", "RoiAlign", opset=opset,
              feeds=[feature_map, rois, batch], result_dtype=np.float32, **attributes)


roi_align("defaults", "with its defaults: one output element a region and channel", INSIDE, int64(0, 1, 0))
roi_align("grid", "to a grid of 3 by 4", INSIDE, int64(0, 1, 0), output_height=3, output_width=4)
roi_align("two_samples", "with 2 by 2 samples for every output element", INSIDE, int64(0, 1, 0),
          output_height=3, output_width=4, sampling_ratio=2)
roi_align("one_sample", "with one sample for every output element", INSIDE, int64(1, 1, 0),
          output_height=2, output_width=2, sampling_ratio=1)
roi_align("three_samples", "with 3 by 3 samples", UNEVEN, int64(0, 1), output_height=4, output_width=3,
          sampling_ratio=3)
roi_align("adaptive_samples", "with as many samples as the size of the region asks for", UNEVEN, int64(1, 0),
          output_height=2, output_width=5)
roi_align("scale_half", "of regions in a picture twice the size of the map", INSIDE * 2, int64(0, 1, 0),
          output_height=3, output_width=3, sampling_ratio=2, spatial_scale=0.5)
roi_align("scale_quarter", "of regions in a picture four times the size of the map", INSIDE * 4, int64(1, 0, 1),
          output_height=2, output_width=4, spatial_scale=0.25)
roi_align("past_the_border", "of regions that reach past the border of the map", OUTSIDE, int64(0, 1, 0),
          output_height=3, output_width=3, sampling_ratio=2)
roi_align("single_point", "of regions that are a single point", POINT, int64(0, 1), output_height=2,
          output_width=2, sampling_ratio=2)
roi_align("flipped_corners", "of a region whose corners are the other way round", FLIPPED, int64(0),
          output_height=2, output_width=2, sampling_ratio=2)
# Mode max: each sample is the largest of its four corners after each is multiplied by its
# weight, not the interpolated value. ONNX Runtime and the reference implementation of ONNX
# agree on this to the last bit, so this is what an operator has to compute.
roi_align("max", "that takes the largest sample", INSIDE, int64(0, 1, 0), output_height=3, output_width=4,
          sampling_ratio=2, mode="max")
roi_align("max_one_sample", "that takes the largest of one sample", INSIDE, int64(0, 1, 0), output_height=3,
          output_width=4, sampling_ratio=1, mode="max")
roi_align("max_adaptive", "that takes the largest of an adaptive number of samples", UNEVEN, int64(0, 1),
          output_height=2, output_width=2, mode="max")
roi_align("output_half_pixel", "without the half pixel shift: the form of opset 10", INSIDE, int64(0, 1, 0),
          output_height=3, output_width=4, sampling_ratio=2, coordinate_transformation_mode="output_half_pixel")
roi_align("output_half_pixel_adaptive", "without the half pixel shift and with adaptive samples", UNEVEN,
          int64(1, 0), output_height=2, output_width=3, coordinate_transformation_mode="output_half_pixel")
roi_align("output_half_pixel_past_the_border", "without the half pixel shift past the border", OUTSIDE,
          int64(0, 1, 0), output_height=2, output_width=2, sampling_ratio=2,
          coordinate_transformation_mode="output_half_pixel")
roi_align("output_half_pixel_max", "without the half pixel shift, the largest sample", INSIDE, int64(0, 1, 0),
          output_height=2, output_width=2, sampling_ratio=2, mode="max",
          coordinate_transformation_mode="output_half_pixel")
roi_align("one_channel", "of a map with one channel and one picture", float32(0.5, 0.5, 4.5, 3.5).reshape(1, 4),
          int64(0), feature_map=np.arange(30, dtype=np.float32).reshape(1, 1, 5, 6), output_height=2,
          output_width=2, sampling_ratio=2)
roi_align("many_regions", "of 20 random regions",
          (np.random.default_rng(29002).random((20, 4)) * float32(7.0, 5.0, 7.0, 5.0)
           + float32(0.0, 0.0, 8.0, 6.0)).astype(np.float32),
          np.random.default_rng(29003).integers(0, 2, 20).astype(np.int64), output_height=4, output_width=4,
          sampling_ratio=2)
roi_align("no_regions_skipped", "with every region in the second picture", INSIDE, int64(1, 1, 1),
          output_height=2, output_width=3, sampling_ratio=2)
# Opsets 13 to 15 hold the form of opset 10: no coordinate_transformation_mode, no half pixel shift.
roi_align("opset_13", "at opset 13", INSIDE, int64(0, 1, 0), opset=13, output_height=3, output_width=4,
          sampling_ratio=2)
roi_align("opset_13_adaptive", "at opset 13 with adaptive samples", UNEVEN, int64(0, 1), opset=13, output_height=2,
          output_width=2)
roi_align("opset_13_max", "at opset 13, the largest sample", INSIDE, int64(0, 1, 0), opset=13, output_height=2,
          output_width=2, sampling_ratio=2, mode="max")
roi_align("opset_16", "at opset 16", INSIDE, int64(0, 1, 0), opset=16, output_height=3, output_width=4,
          sampling_ratio=2)
