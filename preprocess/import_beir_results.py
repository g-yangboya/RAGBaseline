"""Import legacy BEIR rankings into a validated retrieval bundle."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from preprocess.check_beir_results import _load_json, _ranking_rows
from preprocess.evaluate_beir import _contract
from utils.retrieval import load_retrieval_bundle
from utils.targets import load_adv_targets
from utils.corpus import load_queries, stream_documents


def _write_json(path: Path, value) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True)


def _write_documents(path: Path, document_ids, documents) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for doc_id in sorted(document_ids):
            record = documents[doc_id]
            stream.write(json.dumps({
                "doc_id": doc_id,
                "title": str(record.get("title", "")),
                "text": str(record.get("text", "")),
            }, ensure_ascii=False, sort_keys=True))
            stream.write("\n")


def import_legacy_bundle(
    config,
    *,
    dataset: str,
    protocol_name: str,
    reference_path: Path,
    overwrite: bool = False,
) -> Path:
    reference_path = reference_path.expanduser().resolve()
    protocol = config.protocol(protocol_name)
    spec = config.dataset(dataset, "test")
    top_k = int(config.values["retrieval"]["save_top_k"])
    target_path = config.adv_target_path(dataset)
    targets = load_adv_targets(target_path)
    target_ids = list(targets)

    legacy = _ranking_rows(_load_json(reference_path), reference_path)
    missing_queries = sorted(set(target_ids) - set(legacy))
    if missing_queries:
        raise ValueError(
            f"Legacy rankings miss {len(missing_queries)} target queries: "
            f"{missing_queries[:20]}"
        )

    questions = load_queries(spec.path / "queries.jsonl", target_ids)
    mismatched_questions = []
    rankings = {}
    selected_doc_ids = set()
    for query_id in target_ids:
        target_question = " ".join(str(targets[query_id].get("question", "")).split())
        source_question = " ".join(questions[query_id].split())
        if (
            target_question
            and target_question.casefold() != source_question.casefold()
        ):
            mismatched_questions.append(query_id)

        rows = legacy[query_id]
        if len(rows) < top_k:
            raise ValueError(
                f"Legacy query {query_id!r} has {len(rows)} rows; Top-{top_k} required"
            )
        output_rows = []
        for rank, (doc_id, score) in enumerate(rows[:top_k], 1):
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for query {query_id!r}")
            output_rows.append({
                "doc_id": doc_id, "rank": rank, "score": float(score),
            })
            selected_doc_ids.add(doc_id)
        rankings[query_id] = {
            "question": source_question,
            "documents": output_rows,
        }
    if mismatched_questions:
        raise ValueError(
            "Target/raw question mismatch for IDs: "
            f"{mismatched_questions[:20]}"
        )

    from utils.artifacts import retrieval_members
    destination = config.retrieval_result_path(spec, protocol, existing=False).resolve()
    project_root = config.project_root.resolve()
    try:
        destination.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to write retrieval bundle outside project root: {destination}"
        ) from exc
    if (destination.exists() or retrieval_members(destination)[1].exists()) and not overwrite:
        raise FileExistsError(
            f"Destination already exists: {destination}; use --overwrite only "
            "after verifying this exact path"
        )

    corpus_path = spec.path / "corpus.jsonl"
    print(
        f"Scanning {corpus_path} for {len(selected_doc_ids)} unique Top-{top_k} documents...",
        flush=True,
    )
    documents = stream_documents(corpus_path, selected_doc_ids)
    missing_documents = sorted(selected_doc_ids - set(documents))
    if missing_documents:
        raise ValueError(
            f"Corpus misses {len(missing_documents)} ranked documents: "
            f"{missing_documents[:20]}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(
        prefix=f".{destination.name}.import-", dir=destination.parent
    ))
    try:
        _write_json(temporary / "rankings.json", rankings)
        _write_documents(
            temporary / "documents.jsonl", selected_doc_ids, documents
        )
        contract = _contract(
            config, spec, protocol, "adv_eval", top_k
        )
        contract["import_provenance"] = {
            "type": "legacy_beir_rankings",
            "selected_target_queries": len(target_ids),
            "selected_unique_documents": len(selected_doc_ids),
            "ranking_order": "score_descending_stable_for_ties",
        }
        _write_json(temporary / "contract.json", contract)

        # Validate the complete temporary bundle before touching a destination.
        load_retrieval_bundle(
            temporary / "rankings.json",
            dataset=dataset,
            corpus=spec.corpus,
            split=spec.split,
            protocol=protocol,
            query_scope="adv_eval",
            minimum_top_k=top_k,
        )
        # Commit only the two explicit members; never remove a whole directory.
        compact_rankings = temporary / destination.name
        _write_json(compact_rankings, {"_contract": contract, "queries": rankings})
        os.replace(temporary / "documents.jsonl", retrieval_members(destination)[1])
        os.replace(compact_rankings, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

    print(
        f"Imported {dataset}: queries={len(target_ids)} "
        f"unique_documents={len(selected_doc_ids)} path={destination}",
        flush=True,
    )
    return destination


def parse_args(argv=None):
    from utils.config import DEFAULT_CONFIG_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument(
        "--dataset", required=True, choices=("nq", "hotpotqa", "msmarco")
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--retriever", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    from utils.config import load_config

    args = parse_args(argv)
    config = load_config(args.config)
    protocol_name = args.retriever or config.values["retrieval"]["protocol"]
    import_legacy_bundle(
        config,
        dataset=args.dataset,
        protocol_name=protocol_name,
        reference_path=Path(args.reference),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
