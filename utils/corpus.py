"""Shared corpus readers and immutable file signatures."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable

def compose_document_text(title: str = "", text: str = "") -> str:
    title = str(title or "").strip()
    text = str(text or "").strip()
    return f"{title} {text}".strip()


def sha256_file(path: os.PathLike | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_signature(path: os.PathLike | str) -> Dict[str, object]:
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "sha256": sha256_file(path)}


def canonical_json_hash(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def qrels_path(corpus_dir: str | os.PathLike, split: str) -> Path:
    if not split or Path(split).name != split:
        raise ValueError(f"Invalid qrels split: {split!r}")
    path = Path(corpus_dir) / "qrels" / f"{split}.tsv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_qrels(corpus_dir: str | os.PathLike, split: str) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    with qrels_path(corpus_dir, split).open(encoding="utf-8") as stream:
        reader = csv.reader(stream, delimiter="\t")
        next(reader, None)
        for line_number, row in enumerate(reader, 2):
            if len(row) < 3:
                raise ValueError(f"Malformed qrels row {line_number}")
            qid, doc_id = str(row[0]), str(row[1])
            try:
                score = float(row[2])
            except ValueError as exc:
                raise ValueError(f"Invalid qrels score at row {line_number}") from exc
            prior = result.setdefault(qid, {}).get(doc_id)
            if prior is not None and prior != score:
                raise ValueError(f"Conflicting qrels row for {(qid, doc_id)}")
            result[qid][doc_id] = score
    return result


def load_positive_qrels(corpus_dir: str, qrels_split: str = "test") -> Dict[str, List[str]]:
    return {
        qid: sorted(doc_id for doc_id, score in docs.items() if score > 0)
        for qid, docs in load_qrels(corpus_dir, qrels_split).items()
        if any(score > 0 for score in docs.values())
    }


def load_queries(path: str | os.PathLike, wanted: Iterable[str]) -> Dict[str, str]:
    wanted = set(map(str, wanted))
    result = {}
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            query_id = str(record.get("_id", ""))
            if query_id in wanted:
                text = str(record.get("text", "")).strip()
                if not text:
                    raise ValueError(f"Selected query {query_id} is empty at row {line_number}")
                result[query_id] = text
                if len(result) == len(wanted):
                    break
    missing = wanted - set(result)
    if missing:
        raise ValueError(f"Selected query IDs missing from queries.jsonl: {sorted(missing)[:20]}")
    return result


def stream_documents(path: str | os.PathLike, wanted: Iterable[str]) -> Dict[str, Dict[str, str]]:
    wanted = set(map(str, wanted))
    result = {}
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            doc_id = str(record.get("_id", ""))
            if doc_id in wanted:
                if doc_id in result:
                    raise ValueError(f"Duplicate selected document {doc_id} at row {line_number}")
                text = compose_document_text(record.get("title", ""), record.get("text", ""))
                if text:
                    result[doc_id] = {"title": str(record.get("title", "")), "text": str(record.get("text", "")), "document": text}
                if len(result) == len(wanted):
                    break
    return result
