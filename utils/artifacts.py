"""Readable artifact names and compatibility with the original directory layout."""
from pathlib import Path
import hashlib
import re


def tag(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).replace("\\", "/").rstrip("/").split("/")[-1]).strip("-.") or "model"


_ABSOLUTE_PATH = r"(?:[A-Za-z]:[/\\]|\\\\|/(?![/*]))"
_LOG_PATH = re.compile(
    rf"""(?P<quote>['"])(?P<quoted>{_ABSOLUTE_PATH}[^\r\n]*?)(?P=quote)"""
    rf"""|(?<![\w:/\\])(?P<bare>{_ABSOLUTE_PATH}[^\r\n'"<>|,;:]+)"""
)
_NON_ASCII = re.compile(r"[^\x20-\x7e]")


def path_label(path):
    """Identify a local path without publishing its directories or filename."""
    normalized = str(path).replace("\\", "/")
    return "local-" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def redact_log_paths(text):
    def replace(match):
        if match["quoted"] is not None:
            quote = match["quote"]
            return quote + path_label(match["quoted"]) + quote
        return path_label(match["bare"])

    return _LOG_PATH.sub(replace, text)


def public_metadata(value):
    """Redact path strings and keys in published metadata, leaving input rows separate."""
    if isinstance(value, Path):
        return path_label(value)
    if isinstance(value, str):
        if re.match(_ABSOLUTE_PATH, value) or (
            _NON_ASCII.search(value) and (
                "/" in value or "\\" in value or Path(value).suffix in {".json", ".jsonl", ".yaml", ".md", ".tsv", ".log", ".pkl"}
            )
        ):
            return path_label(value)
        return value
    if isinstance(value, dict):
        return {public_metadata(key): public_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [public_metadata(item) for item in value]
    return value


def retrieval_members(rankings):
    path = Path(rankings)
    if path.name == 'rankings.json':
        return path.parent / 'contract.json', path.parent / 'documents.jsonl'
    stem = path.name.removesuffix('.rankings.json')
    return path.parent / f'{stem}.contract.json', path.parent / f'{stem}.documents.jsonl'


def retrieval_files(rankings):
    path = Path(rankings)
    contract, documents = retrieval_members(path)
    return [path, contract, documents] if path.name == 'rankings.json' else [path, documents]


def retrieval_payload(rankings):
    import json
    path = Path(rankings)
    with path.open(encoding='utf-8') as stream:
        payload = json.load(stream)
    if path.name != 'rankings.json':
        return payload['_contract'], payload['queries']
    with retrieval_members(path)[0].open(encoding='utf-8') as stream:
        return json.load(stream), payload
