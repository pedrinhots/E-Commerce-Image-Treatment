"""Local AI upscaler for low-resolution photos (Real-ESRGAN General x4v3).

Model: Qualcomm AI Hub export of realesr-general-x4v3 (BSD-3-Clause), ONNX,
~5 MB, fixed 128x128 input -> 512x512 output. Downloaded once to
~/.modelos-imagens/real_esrgan_general_x4v3/ on first use.

The photo is cut into overlapping 128 px tiles, each tile is enlarged 4x and
the tiles are blended back with soft edges, so no seams show.
"""
from __future__ import annotations

import io
import os
import threading
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

URL = ("https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/"
       "real_esrgan_general_x4v3/releases/v0.69.0/real_esrgan_general_x4v3-onnx-float.zip")
HOME = Path(os.environ.get("MODELS_DIR", Path.home() / ".modelos-imagens")) / "real_esrgan_general_x4v3"
TILE, SCALE, OVERLAP = 128, 4, 16

_session = None
_lock = threading.Lock()


def _model_path() -> Path:
    found = list(HOME.rglob("*.onnx"))
    if found:
        return found[0]
    import requests
    HOME.mkdir(parents=True, exist_ok=True)
    r = requests.get(URL, timeout=300)
    r.raise_for_status()
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(HOME)
    return next(HOME.rglob("*.onnx"))


def _get_session():
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.enable_cpu_mem_arena = False
            _session = ort.InferenceSession(str(_model_path()), opts,
                                            providers=["CPUExecutionProvider"])
        return _session


def _weights() -> np.ndarray:
    """Blend mask for one output tile: 1 in the middle, fading at the edges."""
    n, o = TILE * SCALE, OVERLAP * SCALE
    ramp = np.ones(n, np.float32)
    ramp[:o] = np.linspace(0.05, 1, o)
    ramp[-o:] = np.linspace(1, 0.05, o)
    return np.outer(ramp, ramp)[..., None]


def upscale4(img: Image.Image) -> Image.Image:
    """4x enlargement of an RGB image."""
    sess = _get_session()
    name = sess.get_inputs()[0].name
    rgb = np.asarray(img.convert("RGB"), np.float32) / 255
    h, w, _ = rgb.shape
    # pad to at least one tile, reflecting the edges
    ph, pw = max(h, TILE), max(w, TILE)
    if (ph, pw) != (h, w):
        rgb = np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    step = TILE - OVERLAP
    ys = list(range(0, ph - TILE, step)) + [ph - TILE]
    xs = list(range(0, pw - TILE, step)) + [pw - TILE]
    out = np.zeros((ph * SCALE, pw * SCALE, 3), np.float32)
    acc = np.zeros((ph * SCALE, pw * SCALE, 1), np.float32)
    wgt = _weights()
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            tile = rgb[y:y + TILE, x:x + TILE].transpose(2, 0, 1)[None]
            res = sess.run(None, {name: np.ascontiguousarray(tile)})[0][0].transpose(1, 2, 0)
            Y, X = y * SCALE, x * SCALE
            out[Y:Y + TILE * SCALE, X:X + TILE * SCALE] += res * wgt
            acc[Y:Y + TILE * SCALE, X:X + TILE * SCALE] += wgt
    out = (out / np.maximum(acc, 1e-6))[:h * SCALE, :w * SCALE]
    return Image.fromarray((out.clip(0, 1) * 255 + 0.5).astype(np.uint8))


def enhance(img: Image.Image, target_long: int) -> Image.Image:
    """Enlarge so the long side reaches at least target_long, keeping alpha.
    Returns the image unchanged when it is already big enough."""
    if max(img.size) >= target_long:
        return img
    alpha = img.getchannel("A") if img.mode in ("RGBA", "LA") else None
    big = upscale4(img)
    if alpha is not None:
        big.putalpha(alpha.resize(big.size, Image.LANCZOS))
    return big
