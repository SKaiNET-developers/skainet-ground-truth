# TS-012: Silero VAD (ONNX Runtime reference)

This test suite holds *model cases*: the output of a whole ONNX model, run by ONNX Runtime. A
consumer that imports the same model file must give the same output. The suite is the gate for
importing `silero_vad.onnx` without hand edits.

Reference: ONNX Runtime (`onnxruntime`, CPU provider) on the pinned model:
silero-vad v6.3 (MIT), commit `63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01`,
`src/silero_vad/data/silero_vad.onnx`,
sha256 `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`.
`silero_vad_model.py` downloads the file once and verifies the checksum on every run. Set
`SILERO_VAD_ONNX` to use a local copy; it is verified in the same way.

How a case is written:
- `op_type="onnx.silero_vad"`
- There is no input tensor. The audio is generated, and a consumer generates the same audio:
  it would be 180,000 samples per case as a tensor.
- The result holds the speech probability of every frame, shape `[frames]`.
- `op_params` holds `seed`, `frames`, `sample_rate`, `frame` (samples per frame) and `context`
  (samples of the previous frame that are put in front of each frame).

How the audio is generated and fed, so that a consumer can do the same:
- A 31-bit generator with the state `seed & 0x7FFFFFFF`. For each sample:
  `state = (1103515245 * state + 12345) & 0x7FFFFFFF`, and the sample is
  `state / 2^30 - 1` computed in 64-bit floats and then rounded to a 32-bit float.
- Each frame takes the next `frame` samples. The model input `input` is the last `context`
  samples of the previous frame (zeros for the first frame) followed by the frame, shape
  `[1, context + frame]`.
- The model input `state` is `[2, 1, 128]`, zeros for the first frame; after each frame it is
  the model output `stateN`. The model input `sr` is `sample_rate`.
- The probability of the frame is element `[0, 0]` of the model output `output`.

Use Cases (UC files):
- UC-001: three clips of 350 frames, seeds 1, 2 and 3 (1050 frames in all)

How to run:
- From the `pytorch` directory with your environment activated: `gt src/TS-012 results`

Notes:
- The state is carried over 350 frames, so a small error in one frame shows in the later ones.
  An absolute tolerance of `1e-4` on a probability is enough for a 32-bit float implementation.
- The run needs network access once, for the model file.
