import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_case import float32, int32, int64, onnx_case, randn  # noqa: E402

# UC-015: the index operators of a detection model: TopK, GatherElements and GatherND
# (see TS-023/README.md)

G = globals()

P53 = 2 ** 53

# --- TopK: the k largest or smallest values along an axis, and where they were. ---
# A node has two outputs; each case holds one of them.

VALUES = ["result", "indices"]
INDICES = ["values", "result"]


def top_k(name, description, x, k, opset=20, **attributes):
    """Two cases: the values, and the int64 positions they came from."""
    common = dict(opset=opset, feeds=[x], node_inputs=["input_0", "k"], constants={"k": int64(k)}, **attributes)
    onnx_case(G, f"top_k_{name}_values", f"TopK {description}: the values", "TopK", node_outputs=VALUES, **common)
    onnx_case(G, f"top_k_{name}_indices", f"TopK {description}: the positions", "TopK", node_outputs=INDICES,
              result_dtype=np.int64, **common)


# Distinct values, so that the order is the same for every implementation.
SCORES = (np.random.default_rng(27001).permutation(120).reshape(2, 5, 12).astype(np.float32) - 60) / 8
top_k("last_axis", "of the last axis, k = 3", SCORES, 3)
top_k("axis_0", "of axis 0, k = 1", SCORES, 1, axis=0)
top_k("inner_axis", "of axis 1, k = 4", SCORES, 4, axis=1)
top_k("negative_axis", "of axis -2, k = 2", SCORES, 2, axis=-2)
top_k("smallest", "of the last axis, the 3 smallest", SCORES, 3, largest=0)
top_k("smallest_inner_axis", "of axis 1, the 2 smallest", SCORES, 2, axis=1, largest=0)
top_k("whole_axis", "with k the size of the axis: the axis sorted downwards", SCORES, 12)
top_k("whole_axis_smallest", "with k the size of the axis, smallest first: the axis sorted upwards", SCORES, 12,
      largest=0)
top_k("row", "of a row, k = 5", randn(27002, 40), 5)
top_k("opset_13", "at opset 13", SCORES, 3, opset=13)
# Equal values: the one with the lower position comes first, for the largest and the smallest.
TIES = float32(1, 3, 3, 2, 3, 0, 5, 5, 5, 5, 5, 5, 0, -1, 0, -1, 0, -1, 2, 2, 1, 1, 0, 0).reshape(4, 6)
top_k("equal_values", "with equal values: the lower position first", TIES, 4)
top_k("equal_values_smallest", "of the smallest with equal values: the lower position first", TIES, 4, largest=0)
top_k("equal_values_axis_0", "of axis 0 with equal values", TIES, 3, axis=0)
top_k("infinities", "with infinite values", float32(1, np.inf, -np.inf, 0, 3e38, -3e38, 2, np.inf).reshape(2, 4), 3)
# int64 values that are equal as floats: the order is the one of the integers.
LONGS = int64(P53, P53 + 1, P53 + 2, -P53, -P53 - 1, 7, P53 + 3, 0, -P53 - 2, P53 - 1, 1, -1).reshape(2, 6)
top_k("int64", "of int64 values that are equal as floats", LONGS, 3)
top_k("int64_smallest", "of int64 values, the 3 smallest", LONGS, 3, largest=0)

# --- GatherElements: one element per index, along an axis. The result has the shape of the indices. ---

DATA = randn(27010, 3, 4, 5)


def positions(seed, size, *shape):
    """Random int64 positions on an axis of the given size, negative ones (from the end) among them."""
    return np.random.default_rng(seed).integers(-size, size, shape, dtype=np.int64)


def gather_elements(name, description, data, indices, opset=20, stored=False, **attributes):
    """`stored`: the indices are a value of the model, not an input."""
    result = dict(result_dtype=data.dtype) if data.dtype != np.float32 else dict(result_dtype=np.float32)
    if stored:
        onnx_case(G, f"gather_elements_{name}", f"GatherElements {description}", "GatherElements", opset=opset,
                  feeds=[data], node_inputs=["input_0", "indices"], constants={"indices": indices}, **result,
                  **attributes)
    else:
        onnx_case(G, f"gather_elements_{name}", f"GatherElements {description}", "GatherElements", opset=opset,
                  feeds=[data, indices], **result, **attributes)


gather_elements("axis_0", "along axis 0, the default", DATA, positions(27011, 3, 3, 4, 5))
gather_elements("axis_1", "along axis 1", DATA, positions(27012, 4, 3, 4, 5), axis=1)
gather_elements("last_axis", "along the last axis", DATA, positions(27013, 5, 3, 4, 5), axis=-1)
gather_elements("more_indices", "along axis 1 with more indices than the axis has elements", DATA,
                positions(27014, 4, 3, 9, 5), axis=1)
gather_elements("one_index", "along the last axis with one index for each row: what follows an ArgMax", DATA,
                positions(27015, 5, 3, 4, 1), axis=2)
gather_elements("matrix", "of a matrix along axis 1", randn(27016, 4, 6), positions(27017, 6, 4, 3), axis=1)
gather_elements("row", "of a row", randn(27018, 9), positions(27019, 9, 14))
gather_elements("int32_indices", "by int32 indices", DATA, positions(27020, 4, 3, 4, 5).astype(np.int32), axis=1)
gather_elements("stored_indices", "by indices the model stores", DATA, positions(27021, 5, 3, 4, 2), stored=True,
                axis=2)
gather_elements("int64_data", "of int64 values beyond a float64", LONGS, positions(27022, 6, 2, 4), axis=1)
gather_elements("opset_13", "at opset 13", DATA, positions(27023, 4, 3, 2, 5), opset=13, axis=1)

# --- GatherND: an index is a row of positions; it picks an element, or a slice when the row is short. ---


def gather_nd(name, description, data, indices, opset=20, stored=False, **attributes):
    result = dict(result_dtype=data.dtype) if data.dtype != np.float32 else dict(result_dtype=np.float32)
    if stored:
        onnx_case(G, f"gather_nd_{name}", f"GatherND {description}", "GatherND", opset=opset, feeds=[data],
                  node_inputs=["input_0", "indices"], constants={"indices": indices}, **result, **attributes)
    else:
        onnx_case(G, f"gather_nd_{name}", f"GatherND {description}", "GatherND", opset=opset, feeds=[data, indices],
                  **result, **attributes)


def rows(seed, sizes, *leading):
    """Random index rows: column `i` holds positions on an axis of `sizes[i]`, negative ones among them."""
    generator = np.random.default_rng(seed)
    columns = [generator.integers(-size, size, leading, dtype=np.int64) for size in sizes]
    return np.stack(columns, axis=-1)


gather_nd("elements", "with full index rows: one element each", DATA, rows(27030, [3, 4, 5], 6))
gather_nd("element_grid", "with a grid of full index rows", DATA, rows(27031, [3, 4, 5], 2, 3))
gather_nd("rows", "with index rows of two positions: a row of the last axis each", DATA, rows(27032, [3, 4], 5))
gather_nd("planes", "with index rows of one position: a plane each", DATA, rows(27033, [3], 4))
gather_nd("one_row", "with one index row and nothing in front of it", DATA, int64(2, -1, 0))
gather_nd("matrix", "of a matrix: the elements of a path through it", randn(27034, 6, 7),
          rows(27035, [6, 7], 8))
gather_nd("batch", "with one batch axis: each index row reads its own batch", DATA, rows(27036, [4, 5], 3, 2),
          batch_dims=1)
gather_nd("batch_slices", "with one batch axis and short index rows", DATA, rows(27037, [4], 3, 6), batch_dims=1)
gather_nd("two_batch_axes", "with two batch axes", DATA, rows(27038, [5], 3, 4, 2), batch_dims=2)
gather_nd("stored_indices", "by index rows the model stores", DATA, rows(27040, [3, 4], 2, 2), stored=True)
gather_nd("int64_data", "of int64 values beyond a float64", LONGS, rows(27041, [2, 6], 5))
gather_nd("opset_13", "at opset 13", DATA, rows(27042, [3, 4, 5], 3), opset=13)
