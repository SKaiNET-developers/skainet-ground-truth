import os
import sys

import numpy as np
import onnxruntime as ort
import torch

from gt.core import Executable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from silero_vad_model import model_path  # noqa: E402

# UC-001: Silero VAD speech probabilities, frame by frame (see TS-012/README.md)

SAMPLE_RATE = 16000
FRAME = 512
CONTEXT = 64
FRAMES = 350


class Lcg:
    """The audio: a 31-bit linear congruential generator a consumer reproduces bit for bit."""

    def __init__(self, seed):
        self.state = seed & 0x7FFFFFFF

    def next_sample(self):
        self.state = (1103515245 * self.state + 12345) & 0x7FFFFFFF
        return np.float32(self.state / float(1 << 30) - 1.0)


def speech_probabilities(params):
    """([], the probability of every frame). `params` is the dict the case passes as `op_params`."""
    session = ort.InferenceSession(model_path(), providers=["CPUExecutionProvider"])
    rng = Lcg(params["seed"])
    frame_len, context_len = params["frame"], params["context"]
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros(context_len, dtype=np.float32)
    probabilities = []
    for _ in range(params["frames"]):
        frame = np.array([rng.next_sample() for _ in range(frame_len)], dtype=np.float32)
        audio = np.concatenate([context, frame]).reshape(1, context_len + frame_len)
        out, state = session.run(
            None,
            {"input": audio, "state": state, "sr": np.array(params["sample_rate"], dtype=np.int64)},
        )
        probabilities.append(out[0, 0])
        context = frame[-context_len:]
    return [], torch.tensor(np.array(probabilities, dtype=np.float32))


def clip(seed):
    return {"seed": seed, "frames": FRAMES, "sample_rate": SAMPLE_RATE, "frame": FRAME, "context": CONTEXT}


CLIP_1, CLIP_2, CLIP_3 = clip(1), clip(2), clip(3)


@Executable("Silero VAD, 350 frames of generated audio, seed 1", op_type="onnx.silero_vad", op_params=CLIP_1)
def clip_seed1():
    return speech_probabilities(CLIP_1)


@Executable("Silero VAD, 350 frames of generated audio, seed 2", op_type="onnx.silero_vad", op_params=CLIP_2)
def clip_seed2():
    return speech_probabilities(CLIP_2)


@Executable("Silero VAD, 350 frames of generated audio, seed 3", op_type="onnx.silero_vad", op_params=CLIP_3)
def clip_seed3():
    return speech_probabilities(CLIP_3)
