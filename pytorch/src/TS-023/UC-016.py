import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, int64, onnx_case, randn  # noqa: E402

# UC-016: ScatterND, and NonMaxSuppression, the last step of a detection model
# (see TS-023/README.md)

G = globals()

P53 = 2 ** 53

# --- ScatterND: a copy of the data with the updates written at the index rows. ---

DATA = randn(28001, 4, 5, 6)


def scatter_nd(name, description, data, indices, updates, opset=20, stored=False, **attributes):
    """`stored`: the indices are a value of the model, not an input."""
    result = dict(result_dtype=data.dtype if data.dtype != np.float32 else np.float32)
    if stored:
        onnx_case(G, f"scatter_nd_{name}", f"ScatterND {description}", "ScatterND", opset=opset,
                  feeds=[data, updates], node_inputs=["input_0", "indices", "input_1"],
                  constants={"indices": indices}, **result, **attributes)
    else:
        onnx_case(G, f"scatter_nd_{name}", f"ScatterND {description}", "ScatterND", opset=opset,
                  feeds=[data, indices, updates], **result, **attributes)


def distinct_rows(seed, sizes, count):
    """`count` different index rows, so that no element is written twice: the order of the writes
    is then of no account."""
    total = int(np.prod(sizes))
    flat = np.random.default_rng(seed).permutation(total)[:count]
    return np.stack(np.unravel_index(flat, sizes), axis=-1).astype(np.int64)


scatter_nd("elements", "of single elements: full index rows", DATA, distinct_rows(28002, [4, 5, 6], 9),
           randn(28003, 9))
scatter_nd("rows", "of rows of the last axis: index rows of two positions", DATA, distinct_rows(28004, [4, 5], 6),
           randn(28005, 6, 6))
scatter_nd("planes", "of planes: index rows of one position", DATA, int64(3, 0).reshape(2, 1),
           randn(28006, 2, 5, 6))
scatter_nd("index_grid", "with a grid of index rows", DATA, distinct_rows(28007, [4, 5, 6], 6).reshape(2, 3, 3),
           randn(28008, 2, 3))
scatter_nd("matrix", "into a matrix", randn(28009, 5, 7), distinct_rows(28010, [5, 7], 10), randn(28011, 10))
scatter_nd("row", "into a row", randn(28012, 12), int64(11, 0, 5, 2).reshape(4, 1), randn(28013, 4))
scatter_nd("from_the_end", "with positions counted from the end", DATA, int64(-1, -1, -1, 0, -5, 2).reshape(2, 3),
           randn(28014, 2))
scatter_nd("stored_indices", "at index rows the model stores", DATA, distinct_rows(28015, [4, 5], 3),
           randn(28016, 3, 6), stored=True)
scatter_nd("int64_data", "of int64 values beyond a float64",
           int64(*[P53 + i for i in range(12)]).reshape(3, 4), int64(0, 3, 2, 1, 1, 0).reshape(3, 2),
           int64(-P53 - 1, P53 + 100, 7))
scatter_nd("opset_13", "at opset 13", DATA, distinct_rows(28017, [4, 5, 6], 5), randn(28018, 5), opset=13)
# Reductions (opset 16 and 18): an element that is written twice takes both updates, in any order.
TWICE = int64(1, 2, 3, 0, 0, 0, 1, 2, 3, 0, 0, 0, 3, 4, 5).reshape(5, 3)
for reduction, opset in [("add", 16), ("mul", 16), ("add", 20), ("mul", 20), ("max", 20), ("min", 20)]:
    scatter_nd(f"{reduction}_opset_{opset}", f"with reduction {reduction} at opset {opset}: two index rows are "
               "there twice", DATA, TWICE, randn(28020, 5) * 2, opset=opset, reduction=reduction)
scatter_nd("add_rows", "with reduction add of whole rows, one row twice", DATA,
           int64(0, 1, 2, 2, 0, 1).reshape(3, 2), randn(28021, 3, 6), reduction="add")

# --- NonMaxSuppression: of boxes that overlap, the one with the best score stays. ---
# The result is a list of [batch, class, box] rows, and its length depends on the values.


def nms(name, description, boxes, scores, max_boxes=None, iou=None, score=None, opset=20, **attributes):
    constants = {}
    inputs = ["input_0", "input_1"]
    for key, value, dtype in [("max_boxes", max_boxes, np.int64), ("iou", iou, np.float32),
                              ("score", score, np.float32)]:
        if value is None:
            inputs.append("")
        else:
            constants[key] = np.array([value], dtype=dtype)
            inputs.append(key)
    while inputs[-1] == "":
        inputs.pop()
    onnx_case(G, f"nms_{name}", f"NonMaxSuppression {description}", "NonMaxSuppression", opset=opset,
              feeds=[boxes, scores], node_inputs=inputs, constants=constants, result_dtype=np.int64, **attributes)


def random_boxes(seed, batches, count, flipped=False):
    """Boxes [y1, x1, y2, x2] inside a 10 by 10 square, many of them overlapping."""
    generator = np.random.default_rng(seed)
    corner = generator.random((batches, count, 2)) * 7
    size = generator.random((batches, count, 2)) * 4 + 0.5
    boxes = np.concatenate([corner, corner + size], axis=-1).astype(np.float32)
    if flipped:  # the two corners the other way round: the standard allows any diagonal pair
        boxes = boxes[..., [2, 3, 0, 1]]
    return boxes


def random_scores(seed, batches, classes, count):
    """Distinct scores between 0 and 1, so that the order of the boxes is the same everywhere."""
    values = np.random.default_rng(seed).permutation(batches * classes * count).astype(np.float32)
    return ((values + 1) / (batches * classes * count + 1)).reshape(batches, classes, count)


# The example of the standard: six boxes, three of them almost the same.
SIX = float32(0.0, 0.0, 1.0, 1.0, 0.0, 0.1, 1.0, 1.1, 0.0, -0.1, 1.0, 0.9,
              0.0, 10.0, 1.0, 11.0, 0.0, 10.1, 1.0, 11.1, 0.0, 100.0, 1.0, 101.0).reshape(1, 6, 4)
SIX_SCORES = float32(0.9, 0.75, 0.6, 0.95, 0.5, 0.3).reshape(1, 1, 6)
nms("six_boxes", "of six boxes, three of them almost the same", SIX, SIX_SCORES, max_boxes=3, iou=0.5, score=0.0)
nms("six_boxes_score_threshold", "with a score threshold that drops boxes", SIX, SIX_SCORES, max_boxes=3, iou=0.5,
    score=0.4)
nms("six_boxes_at_most_two", "that keeps at most two boxes", SIX, SIX_SCORES, max_boxes=2, iou=0.5, score=0.0)
nms("six_boxes_all_kept", "with more boxes allowed than there are", SIX, SIX_SCORES, max_boxes=100, iou=0.5,
    score=0.0)
nms("six_boxes_no_overlap_allowed", "with an overlap threshold of 0: boxes that touch at all are dropped", SIX,
    SIX_SCORES, max_boxes=6, iou=0.0, score=0.0)
nms("six_boxes_any_overlap_allowed", "with an overlap threshold of 1: no box is dropped", SIX, SIX_SCORES,
    max_boxes=6, iou=1.0, score=0.0)
nms("six_boxes_centers", "of boxes given as centre, width and height",
    float32(0.5, 0.5, 1.0, 1.0, 0.5, 0.6, 1.0, 1.0, 0.5, 0.4, 1.0, 1.0,
            0.5, 10.5, 1.0, 1.0, 0.5, 10.6, 1.0, 1.0, 0.5, 100.5, 1.0, 1.0).reshape(1, 6, 4),
    SIX_SCORES, max_boxes=3, iou=0.5, score=0.0, center_point_box=1)
nms("flipped_corners", "of boxes whose corners are given the other way round", SIX[..., [2, 3, 0, 1]], SIX_SCORES,
    max_boxes=3, iou=0.5, score=0.0)
nms("identical_boxes", "of boxes that are all the same: one stays",
    np.tile(float32(0.0, 0.0, 1.0, 1.0), (1, 5, 1)), float32(0.5, 0.9, 0.7, 0.8, 0.6).reshape(1, 1, 5),
    max_boxes=3, iou=0.5, score=0.0)
nms("two_classes", "with two classes: each is suppressed on its own", SIX,
    np.concatenate([SIX_SCORES, SIX_SCORES[..., ::-1]], axis=1), max_boxes=2, iou=0.5, score=0.0)
nms("two_batches", "with two batches", np.concatenate([SIX, SIX[:, ::-1]], axis=0),
    np.concatenate([SIX_SCORES, SIX_SCORES], axis=0), max_boxes=2, iou=0.5, score=0.0)
nms("random_boxes", "of 40 random boxes", random_boxes(28030, 1, 40), random_scores(28031, 1, 1, 40),
    max_boxes=40, iou=0.3, score=0.0)
nms("random_boxes_batches_and_classes", "of 30 random boxes in 2 batches and 3 classes",
    random_boxes(28032, 2, 30), random_scores(28033, 2, 3, 30), max_boxes=5, iou=0.4, score=0.2)
nms("random_boxes_flipped", "of 25 random boxes with flipped corners", random_boxes(28034, 1, 25, flipped=True),
    random_scores(28035, 1, 2, 25), max_boxes=25, iou=0.5, score=0.1)
nms("random_centers", "of 30 random boxes given as centre, width and height",
    np.concatenate([np.random.default_rng(28036).random((1, 30, 2)) * 8,
                    np.random.default_rng(28037).random((1, 30, 2)) * 3 + 0.5], axis=-1).astype(np.float32),
    random_scores(28038, 1, 1, 30), max_boxes=30, iou=0.3, score=0.0, center_point_box=1)
nms("default_thresholds", "without thresholds: the overlap threshold is 0 and no score is too low", SIX, SIX_SCORES,
    max_boxes=6)
nms("opset_13", "at opset 13", SIX, SIX_SCORES, max_boxes=3, iou=0.5, score=0.0, opset=13)
