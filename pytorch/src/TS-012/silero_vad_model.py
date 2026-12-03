import hashlib
import os
import urllib.request

# Shared by the UC files of TS-012 (see README.md). Not a use case: the file name does not
# start with "UC-", so the gt runner does not load it.

# silero-vad v6.3 (MIT), pinned by commit and checksum.
COMMIT = "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01"
URL = f"https://raw.githubusercontent.com/snakers4/silero-vad/{COMMIT}/src/silero_vad/data/silero_vad.onnx"
SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def model_path():
    """The pinned silero_vad.onnx: `$SILERO_VAD_ONNX` if set, else downloaded once. Always verified."""
    path = os.environ.get("SILERO_VAD_ONNX")
    if not path:
        cache = os.path.join(os.path.expanduser("~"), ".cache", "skainet-ground-truth")
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, f"silero_vad-{COMMIT[:12]}.onnx")
        if not os.path.isfile(path):
            urllib.request.urlretrieve(URL, path)
    actual = sha256(path)
    if actual != SHA256:
        raise RuntimeError(f"{path}: checksum {actual}, expected {SHA256}")
    return path
