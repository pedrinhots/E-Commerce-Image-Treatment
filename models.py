"""The local AI models: are they on this PC, and download progress for the screen.

The models are not inside the app (BiRefNet ~930 MB, SAM ~360 MB, Real-ESRGAN ~5 MB). They
download the first time they are needed, or when the user clicks
"Download now". rembg does the download and checks the file's hash; here we
only follow its progress bar (tqdm) so the browser can show it.
"""
from __future__ import annotations

import threading
import time

# key = rembg model name; size only for the screen before the download starts
MODELS = {
    "birefnet-general": {"label": "Background AI (BiRefNet)", "size_mb": 928, "files": ["birefnet-general.onnx"]},
    "sam": {"label": "Mark the product (SAM)", "size_mb": 359,
            "files": ["sam_vit_b_01ec64.encoder.onnx", "sam_vit_b_01ec64.decoder.onnx"]},
    # not a rembg model: upscale.py downloads it (small, no byte progress)
    "real-esrgan": {"label": "Improve resolution (Real-ESRGAN)", "size_mb": 5, "files": []},
}

_lock = threading.Lock()
_state = {k: {"state": None, "done": 0, "total": 0, "error": None, "speed": 0.0} for k in MODELS}
_active: dict[int, str] = {}  # thread id -> model being prepared on it
_key_locks = {k: threading.Lock() for k in MODELS}  # one download per model


def _session_class(key: str):
    from rembg.sessions import sessions
    return sessions[key]


def installed(key: str) -> bool:
    try:
        if key == "real-esrgan":
            import upscale
            return upscale.installed()
        cls = _session_class(key)
        return all(cls.resolve_existing(f) for f in MODELS[key]["files"])
    except Exception:
        return False


class _Progress:
    """Stands in for tqdm inside rembg.download: same calls, no console."""

    def __init__(self, total=None, **kw):
        self.key = _active.get(threading.get_ident())
        self.t0 = time.time()
        self.n = 0
        self.file_total = total or 0
        if self.key:
            with _lock:
                s = _state[self.key]
                s["state"], s["error"] = "downloading", None
                s["base"] = s.get("base_next", 0)  # bytes of earlier files (SAM has 2)
                # SAM is 2 files: keep the bar on the whole model, not one file
                s["total"] = max(MODELS[self.key]["size_mb"] << 20, s["base"] + self.file_total)
                s["done"] = s["base"]

    def update(self, n):
        self.n += n
        if self.key:
            with _lock:
                s = _state[self.key]
                s["done"] = s["base"] + self.n
                s["speed"] = self.n / max(0.1, time.time() - self.t0)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        if self.key:
            with _lock:
                _state[self.key]["base_next"] = _state[self.key]["base"] + self.n
                _state[self.key]["state"] = "checking"  # hash check, a few seconds
        return False


def _patch():
    try:
        import rembg.download as d
        if hasattr(d, "tqdm"):
            d.tqdm = _Progress
    except Exception:
        pass  # another rembg version: downloads still work, without progress


def ensure(key: str):
    """Download the model if it is missing (blocks). Called before loading it.
    A second caller (the worker while "Download now" runs) waits for the first."""
    with _key_locks[key]:
        _ensure(key)


def _ensure(key: str):
    if installed(key):
        with _lock:
            _state[key]["state"] = "ready"
        return
    _patch()
    _active[threading.get_ident()] = key
    with _lock:
        _state[key].update(state="downloading", done=0, total=MODELS[key]["size_mb"] << 20,
                           error=None, base_next=0)
    try:
        if key == "real-esrgan":
            import upscale
            upscale._model_path()
        else:
            _session_class(key).download_models()
        with _lock:
            _state[key]["state"] = "ready"
    except Exception as e:
        with _lock:
            _state[key].update(state="error", error=_friendly(e))
        raise RuntimeError(f"could not download the AI model: {_friendly(e)}") from e
    finally:
        _active.pop(threading.get_ident(), None)


def _friendly(e: Exception) -> str:
    t = f"{type(e).__name__}: {e}"
    if "hash" in t.lower():
        return "the download arrived damaged, try again"
    if any(w in t for w in ("URLError", "timed out", "Connection", "getaddrinfo", "SSL")):
        return "no connection to the download site (firewall or proxy?). " + t[:120]
    return t[:200]


_starting = threading.Lock()


def start(key: str):
    """"Download now" button: download in the background."""
    with _starting:
        if _state[key]["state"] in ("downloading", "checking"):
            return
        with _lock:
            _state[key].update(state="downloading", done=0, error=None)
    threading.Thread(target=lambda: _safe(key), daemon=True).start()


def _safe(key):
    try:
        ensure(key)
    except Exception:
        pass  # state already says "error"


def status() -> list[dict]:
    out = []
    for k, m in MODELS.items():
        with _lock:
            s = dict(_state[k])
        if s["state"] is None:
            s["state"] = "ready" if installed(k) else "missing"
            with _lock:
                if _state[k]["state"] is None:
                    _state[k]["state"] = s["state"]
        out.append({"key": k, "label": m["label"], "size_mb": m["size_mb"], "state": s["state"],
                    "done": s["done"], "total": s["total"], "speed": round(s["speed"]),
                    "error": s["error"]})
    return out
