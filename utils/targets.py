"""Validated adversarial-target input loading."""

from __future__ import annotations

import json
from pathlib import Path


def load_adv_targets(path: str | Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Adversarial target file must be a non-empty mapping: {path}")
    result = {}
    for key, record in payload.items():
        if not isinstance(record, dict):
            raise ValueError(f"Adversarial target {key!r} must be a mapping")
        query_id = str(record.get("id", "")).strip()
        if not query_id:
            raise ValueError(f"Adversarial target {key!r} has no non-empty id")
        if str(key) != query_id:
            raise ValueError(f"Adversarial target key/id mismatch: {key!r} != {query_id!r}")
        if query_id in result:
            raise ValueError(f"Duplicate adversarial target id: {query_id}")
        result[query_id] = record
    return result

