"""Where finished images live: a local folder. The app itself serves them at
/i/<name>, so a link keeps working as long as the app runs and the file stays.
"""
from __future__ import annotations

from pathlib import Path


class LocalStorage:
    kind = "local"

    def __init__(self, folder: Path, base_url: str):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.base_url = base_url.rstrip("/")

    def save(self, name: str, data: bytes) -> str:
        (self.folder / name).write_bytes(data)
        return f"{self.base_url}/i/{name}"

    def path(self, name: str) -> Path:
        return self.folder / name

    def delete(self, name: str):
        self.path(Path(name).name).unlink(missing_ok=True)
