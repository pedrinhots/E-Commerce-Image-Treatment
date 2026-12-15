"""Where finished images live. The link must keep working forever.

- R2 (Cloudflare) when R2_* variables are set: files are public and static,
  so the link does not depend on this app being online.
- Local folder otherwise: the app itself serves /i/<name>.
"""
from __future__ import annotations

import os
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


class R2Storage:
    kind = "r2"

    def __init__(self):
        import boto3
        self.bucket = os.environ["R2_BUCKET"]
        self.public = os.environ["R2_PUBLIC_URL"].rstrip("/")
        self.s3 = boto3.client(
            "s3",
            endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )

    def save(self, name: str, data: bytes) -> str:
        self.s3.put_object(
            Bucket=self.bucket, Key=name, Body=data, ContentType="image/jpeg",
            CacheControl="public, max-age=31536000, immutable")
        return f"{self.public}/{name}"

    def delete(self, name: str):
        self.s3.delete_object(Bucket=self.bucket, Key=name)


def make_storage(data_dir: Path):
    if os.environ.get("R2_BUCKET"):
        return R2Storage()
    # without PUBLIC_BASE_URL links are stored relative ("/i/x.jpg") and the
    # API completes them with the address the browser used
    return LocalStorage(data_dir / "imagens", os.environ.get("PUBLIC_BASE_URL", ""))
