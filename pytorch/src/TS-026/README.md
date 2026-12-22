# TS-026: networks exported to ONNX (ONNX Runtime reference)

This test suite holds *exported model cases*: a small network written by `torch.onnx.export`,
one input, and the result of ONNX Runtime. A consumer imports the model and must give the same
result. TS-023 is the reference for an importer operator by operator; this suite is the
reference for the forms an exporter writes around them, which a model of one node does not have:

- no shape is declared for a value inside the graph;
- the bounds of a `Clip` (a `ReLU6`) are outputs of `Constant` nodes;
- `interpolate(size=...)` is a `Resize` with `sizes`, computed from a `Shape`, a `Slice` and a
  `Concat`, and by a factor that is not a whole number;
- a `Reshape` to a shape that is put together from a `Shape`, a `Gather` and constants;
- more than a hundred nodes in a row, so that an error of one of them reaches the result.

Reference: ONNX Runtime (`onnxruntime`, CPU provider), on the file the exporter wrote. The
exporter is the TorchScript exporter of `torch`, with the settings a user leaves alone; the
model is checked by `onnx.checker` before it is stored. The versions are pinned in
`requirements.txt`.

How a case is written (see "Exported model cases" in `CONTRACT.md`):
- `op_type` is `onnx.exported_model`.
- `op.model` is the model file as a hexadecimal string. It is the file ONNX Runtime ran.
- `op.opset` is the opset of the model: 13, the oldest a consumer of TS-023 accepts, and 17,
  the newest this exporter writes.
- `op.operators` lists the operators of the model with the number of their nodes
  (`Add:2 Clip:4 Concat:6 ...`), so that a reader sees what a case holds without decoding it.
- `input_0` is the graph input `input_0`, a picture of `[1, 3, 40, 40]` with values in [0, 1).
- `result` is the graph output `result`, the only output of the model.

The networks (`networks.py`) are the fixed-shape part of two detectors: backbone, feature
pyramid and heads, up to the raw outputs. The decoding of boxes and the suppression are not
part of them: their shapes depend on the values. Every level gives class scores and box
offsets; they are flattened, joined over the levels and joined with each other, so that the
model has one output of `[1, positions, classes + 4]`.

What keeps the suite small and its values useful:
- **Narrow networks, built in code.** 8 to 48 channels; a model file is 80 to 110 kB. Nothing is
  downloaded, and no pretrained weight is used or stored.
- **Seeded weights, stored as drawn.** `seeded` draws every weight from a generator with a
  fixed seed. A case fails in the generator when its largest result is not between 0.1 and
  100: with the default initializers a deep network gives results of the order 1e-15, which
  compare as equal to anything.
- **No batch normalization.** The exporter folds one into the convolution before it, and that
  arithmetic rounds differently on another CPU, so the bytes of the model would depend on the
  machine that generated the suite. The convolutions have a bias in its place. With that, the
  model of a case is the same file wherever it is generated; its result is not, to the last
  bit, and is compared with a tolerance like every other result.
- **A 40x40 picture.** The maps of the pyramid are 10x10, 5x5 and 3x3, so a resize is by a
  factor that is not a whole number. A larger picture would also not fit a consumer that keeps
  the cases as source code.

Use Cases (UC files):
- UC-001: the fixed-shape part of an SSDlite-style detector: a MobileNetV3-style backbone
  (inverted residuals, depthwise convolutions, squeeze and excite, `Hardswish`), a pyramid of
  two levels, depthwise heads with `ReLU6`; at opsets 13 and 17 (2 cases). At opset 13 the
  exporter writes `Hardswish` as `HardSigmoid` and `Mul`.
- UC-002: the fixed-shape part of a RetinaNet-style detector: a ResNet-style backbone
  (bottleneck blocks, `MaxPool`), a pyramid of three levels and one more level by a strided
  convolution, heads shared by the levels; at opsets 13 and 17 (2 cases)
