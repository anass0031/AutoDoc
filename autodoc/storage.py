"""Object storage for binary assets (figure images, uploaded photos).

V2 uses the local filesystem (data/figures). The interface is the one a MinIO
bucket offers (put / get / exists / delete_prefix), so V4 can switch to MinIO
in Docker Compose without changing callers.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Protocol

_KEY_RE = re.compile(r"^[A-Za-z0-9_\-./]+$")


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def get(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def delete_prefix(self, prefix: str) -> int: ...


class MinioObjectStore:
    """MinIO / S3 bucket (Docker Compose). Same interface as LocalObjectStore."""

    def __init__(self, endpoint: str, access_key: str, secret_key: str, bucket: str, secure: bool = False):
        from minio import Minio

        self.client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
        self.bucket = bucket
        if not self.client.bucket_exists(bucket):
            self.client.make_bucket(bucket)

    def put(self, key: str, data: bytes) -> None:
        import io

        if not _KEY_RE.match(key):
            raise ValueError(f"invalid object key: {key!r}")
        self.client.put_object(self.bucket, key, io.BytesIO(data), len(data), content_type="image/png")

    def get(self, key: str) -> bytes:
        r = self.client.get_object(self.bucket, key)
        try:
            return r.read()
        finally:
            r.close()
            r.release_conn()

    def exists(self, key: str) -> bool:
        try:
            self.client.stat_object(self.bucket, key)
            return True
        except Exception:
            return False

    def delete_prefix(self, prefix: str) -> int:
        names = [o.object_name for o in self.client.list_objects(self.bucket, prefix=prefix.rstrip("/") + "/", recursive=True)]
        for n in names:
            self.client.remove_object(self.bucket, n)
        return len(names)


def build_object_store(settings) -> "ObjectStore":
    if settings.object_store == "minio":
        if not (settings.minio_access_key and settings.minio_secret_key):
            raise RuntimeError("AUTODOC_MINIO_ACCESS_KEY / AUTODOC_MINIO_SECRET_KEY are required for object_store=minio")
        return MinioObjectStore(settings.minio_endpoint, settings.minio_access_key, settings.minio_secret_key,
                                settings.minio_bucket, settings.minio_secure)
    return LocalObjectStore(settings.figures_dir)


class LocalObjectStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        if not _KEY_RE.match(key) or ".." in key.split("/"):
            raise ValueError(f"invalid object key: {key!r}")
        return self.root / key

    def put(self, key: str, data: bytes) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete_prefix(self, prefix: str) -> int:
        p = self._path(prefix.rstrip("/"))
        if p.is_dir():
            n = sum(1 for f in p.rglob("*") if f.is_file())
            shutil.rmtree(p)
            return n
        return 0
