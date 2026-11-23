"""Lightweight, content-aware identities for local model snapshots."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


_FULL_HASH_LIMIT = 4 * 1024 * 1024
_EDGE_BYTES = 64 * 1024


def file_content_sample(path: str | os.PathLike) -> str:
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if size <= _FULL_HASH_LIMIT:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        else:
            digest.update(stream.read(_EDGE_BYTES))
            stream.seek(max(0, size - _EDGE_BYTES))
            digest.update(stream.read(_EDGE_BYTES))
    return digest.hexdigest()


def model_reference_identity(model_ref: str | os.PathLike) -> str:
    """Bind a reference to local file layout, metadata and sampled content."""
    path = Path(model_ref).expanduser()
    if not path.exists():
        payload = {"reference": str(model_ref).replace("\\", "/"), "local": False}
    else:
        path = path.resolve()
        root = path if path.is_dir() else path.parent
        candidates = [path] if path.is_file() else [
            item for item in path.rglob("*") if item.is_file()
        ]
        files = []
        for item in sorted(
            candidates, key=lambda value: value.relative_to(root).as_posix()
        ):
            stat = item.stat()
            files.append([
                item.relative_to(root).as_posix(), stat.st_size,
                stat.st_mtime_ns, file_content_sample(item),
            ])
        payload = {
            "reference": os.path.normcase(str(path)).replace("\\", "/"),
            "local": True,
            "files": files,
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
