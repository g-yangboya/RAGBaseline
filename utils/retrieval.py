"""Shared retrieval protocol and encoder used by BEIR and detector features."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import List, Mapping, Sequence

import numpy as np

from utils.model_identity import model_reference_identity

def load_retrieval_bundle(
    rankings_path,
    *,
    dataset: str,
    corpus: str,
    split: str,
    protocol,
    query_scope: str,
    minimum_top_k: int = 1,
):
    """Load and validate one compact retrieval bundle."""
    rankings_path = Path(rankings_path).expanduser().resolve()
    bundle_dir = rankings_path.parent
    from utils.artifacts import retrieval_members, retrieval_files, retrieval_payload
    _, documents_path = retrieval_members(rankings_path)
    for path in retrieval_files(rankings_path):
        if not path.is_file():
            raise FileNotFoundError(f"Retrieval bundle member not found: {path}")

    contract, raw_rankings = retrieval_payload(rankings_path)
    expected = {
        "dataset": dataset,
        "corpus": corpus,
        "split": split,
        "query_scope": query_scope,
        "retrieval_protocol_hash": protocol.fingerprint(),
    }
    mismatch = {
        key: (contract.get(key), value)
        for key, value in expected.items()
        if contract.get(key) != value
    }
    if mismatch:
        raise ValueError(
            f"Retrieval bundle contract mismatch at {bundle_dir}: {mismatch}"
        )
    saved_top_k = int(contract.get("saved_top_k", 0))
    if saved_top_k < int(minimum_top_k):
        raise ValueError(
            f"Retrieval bundle Top-{saved_top_k} is shallower than required "
            f"Top-{minimum_top_k}: {bundle_dir}"
        )

    documents = {}
    with open(documents_path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            doc_id = str(record.get("doc_id", ""))
            if not doc_id or doc_id in documents:
                raise ValueError(
                    f"Invalid/duplicate document at {documents_path}:{line_number}"
                )
            documents[doc_id] = {
                "title": str(record.get("title", "")),
                "text": str(record.get("text", "")),
            }

    if not isinstance(raw_rankings, dict) or not raw_rankings:
        raise ValueError(f"Retrieval rankings must be a non-empty mapping: {rankings_path}")
    rankings = {}
    queries = {}
    ranking_records = {}
    for raw_query_id, value in raw_rankings.items():
        query_id = str(raw_query_id)
        if not isinstance(value, dict) or not str(value.get("question", "")).strip():
            raise ValueError(f"Invalid retrieval query record: {query_id}")
        rows = value.get("documents")
        if (
            not isinstance(rows, list)
            or len(rows) != saved_top_k
            or len(rows) < int(minimum_top_k)
        ):
            actual_count = len(rows) if isinstance(rows, list) else None
            raise ValueError(
                f"Invalid retrieval document count for query {query_id}: "
                f"expected {saved_top_k}, got {actual_count}"
            )
        scores = {}
        normalized_rows = []
        previous_score = None
        for expected_rank, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                raise ValueError(f"Invalid ranking row for query {query_id}")
            doc_id = str(row.get("doc_id", ""))
            if (
                not doc_id or doc_id not in documents or doc_id in scores
                or int(row.get("rank", 0)) != expected_rank
            ):
                raise ValueError(
                    f"Invalid document/rank at query {query_id}, rank {expected_rank}"
                )
            score = float(row["score"])
            if not math.isfinite(score):
                raise ValueError(
                    f"Non-finite score at query {query_id}, rank {expected_rank}"
                )
            if previous_score is not None and score > previous_score:
                raise ValueError(
                    f"Scores are not descending for query {query_id}"
                )
            previous_score = score
            scores[doc_id] = score
            normalized_rows.append({
                "doc_id": doc_id,
                "rank": expected_rank,
                "score": score,
            })
        queries[query_id] = str(value["question"]).strip()
        rankings[query_id] = scores
        ranking_records[query_id] = normalized_rows
    return {
        "root": bundle_dir,
        "contract": contract,
        "queries": queries,
        "documents": documents,
        "rankings": rankings,
        "ranking_records": ranking_records,
    }


@dataclass(frozen=True)
class RetrievalProtocol:
    name: str
    backend: str
    model_path: str
    tokenizer_path: str
    model_identity: str = ""
    tokenizer_identity: str = ""
    pooling: str = "mean"
    normalize: bool = False
    score_function: str = "dot"
    max_length: int = 512
    query_prefix: str = ""
    document_prefix: str = ""

    @classmethod
    def from_mapping(cls, name: str, raw: Mapping, **resolved):
        model_path = str(resolved.get("model_path", raw.get("model_path", "")))
        tokenizer_path = str(resolved.get(
            "tokenizer_path", raw.get("tokenizer_path") or raw.get("model_path", "")
        ))
        model_identity = model_reference_identity(model_path)
        tokenizer_identity = (
            model_identity if tokenizer_path == model_path
            else model_reference_identity(tokenizer_path)
        )
        value = cls(
            name=str(name),
            backend=str(raw.get("backend", "transformers")),
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            model_identity=model_identity,
            tokenizer_identity=tokenizer_identity,
            pooling=str(raw.get("pooling", "mean")),
            normalize=bool(raw.get("normalize", False)),
            score_function=str(raw.get("score_function", "dot")),
            max_length=int(raw.get("max_length", 512)),
            query_prefix=str(raw.get("query_prefix", "")),
            document_prefix=str(raw.get("document_prefix", "")),
        )
        value.validate()
        return value

    def validate(self):
        if self.backend not in {"transformers", "sentence_transformers"}:
            raise ValueError(f"Unsupported retrieval backend: {self.backend}")
        if self.pooling not in {"mean", "cls", "model_native"}:
            raise ValueError(f"Unsupported pooling: {self.pooling}")
        if self.backend == "transformers" and self.pooling == "model_native":
            raise ValueError("transformers backend requires mean or cls pooling")
        if self.backend == "sentence_transformers" and self.pooling != "model_native":
            raise ValueError("sentence_transformers backend requires model_native pooling")
        if self.score_function not in {"dot", "cos_sim"}:
            raise ValueError(f"Unsupported score function: {self.score_function}")
        if self.max_length <= 0 or not self.model_path:
            raise ValueError("retrieval protocol requires model_path and positive max_length")

    def to_dict(self):
        return asdict(self)

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


def cosine_or_dot(left: np.ndarray, right: np.ndarray, score_function: str):
    if left.shape != right.shape:
        raise ValueError(f"Embedding shape mismatch: {left.shape} != {right.shape}")
    if score_function == "dot":
        return np.sum(left * right, axis=1)
    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    denom = np.maximum(left_norm * right_norm, 1e-12)
    return np.sum(left * right, axis=1) / denom


class TextEncoder:
    """One encoder implementation shared by offline retrieval and VAE."""

    def __init__(self, protocol: RetrievalProtocol, device: str = "cuda"):
        self.protocol = protocol
        self.device = device
        if protocol.backend == "sentence_transformers":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(protocol.model_path, device=device)
            self.model.max_seq_length = protocol.max_length
            self.tokenizer = None
        else:
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(protocol.tokenizer_path)
            self.model = AutoModel.from_pretrained(protocol.model_path).to(device).eval()

    def _prefixed(self, texts: Sequence[str], kind: str) -> List[str]:
        prefix = (
            self.protocol.query_prefix if kind == "query"
            else self.protocol.document_prefix
        )
        return [prefix + str(text) for text in texts]

    def encode(self, texts: Sequence[str], kind: str, batch_size: int = 64) -> np.ndarray:
        values = self._prefixed(texts, kind)
        if not values:
            return np.empty((0, 0), dtype=np.float32)
        if self.protocol.backend == "sentence_transformers":
            return np.asarray(self.model.encode(
                values,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=self.protocol.normalize,
                convert_to_numpy=True,
            ))

        import torch
        chunks = []
        with torch.no_grad():
            for start in range(0, len(values), batch_size):
                inputs = self.tokenizer(
                    values[start:start + batch_size], padding=True,
                    truncation=True, max_length=self.protocol.max_length,
                    return_tensors="pt",
                ).to(self.device)
                output = self.model(**inputs)
                hidden = output.last_hidden_state
                if self.protocol.pooling == "cls":
                    embeddings = hidden[:, 0]
                else:
                    mask = inputs["attention_mask"].unsqueeze(-1).float()
                    embeddings = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
                if self.protocol.normalize:
                    embeddings = torch.nn.functional.normalize(embeddings, dim=1)
                chunks.append(embeddings.cpu().numpy())
        return np.vstack(chunks)

    def aligned_scores(self, queries: Sequence[str], documents: Sequence[str], batch_size: int = 64):
        if len(queries) != len(documents):
            raise ValueError(f"queries({len(queries)}) != documents({len(documents)})")
        query_embeddings = self.encode(queries, "query", batch_size)
        document_embeddings = self.encode(documents, "document", batch_size)
        return cosine_or_dot(
            query_embeddings, document_embeddings, self.protocol.score_function
        )


class BEIREncoderAdapter:
    def __init__(self, encoder: TextEncoder):
        self.encoder = encoder

    def encode_queries(self, queries: List[str], batch_size: int, **kwargs):
        return self.encoder.encode(queries, "query", batch_size)

    def encode_corpus(self, corpus: List[dict], batch_size: int, **kwargs):
        texts = [
            f"{item.get('title', '')} {item.get('text', '')}".strip()
            for item in corpus
        ]
        return self.encoder.encode(texts, "document", batch_size)


def build_beir_search(protocol: RetrievalProtocol, *, device: str, batch_size: int, corpus_chunk_size: int):
    from beir.retrieval.search.dense import DenseRetrievalExactSearch

    encoder = TextEncoder(protocol, device=device)
    return DenseRetrievalExactSearch(
        BEIREncoderAdapter(encoder), batch_size=batch_size,
        corpus_chunk_size=corpus_chunk_size,
    )
