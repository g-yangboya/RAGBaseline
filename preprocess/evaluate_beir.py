"""Build sampled train and adversarial-evaluation Top-100 retrieval bundles."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from pathlib import Path
from utils.artifacts import retrieval_members, retrieval_files, retrieval_payload
import random
import re
import tempfile
import time


if not re.fullmatch(r"[1-9][0-9]*", os.environ.get("OMP_NUM_THREADS", "")):
    os.environ["OMP_NUM_THREADS"] = "8"


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True)
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
                stream.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _top_results(results: dict, top_k: int) -> dict:
    compact = {}
    for query_id, scores in results.items():
        ordered = sorted(
            scores.items(), key=lambda item: float(item[1]), reverse=True
        )
        compact[str(query_id)] = {
            str(doc_id): float(score) for doc_id, score in ordered[:top_k]
        }
    return compact


def _contract(config, spec, protocol, query_scope: str, saved_top_k: int):

    return {
        "dataset": spec.dataset,
        "corpus": spec.corpus,
        "split": spec.split,
        "query_scope": query_scope,
        "retriever": protocol.name,
        "score_function": protocol.score_function,
        "retrieval_protocol_hash": protocol.fingerprint(),
        "saved_top_k": int(saved_top_k),
    }


def _bundle_is_complete(
    rankings_path: Path, expected: dict, spec, protocol
) -> bool:
    contract_path, documents_path = retrieval_members(rankings_path)
    members = retrieval_files(rankings_path)
    if not any(path.exists() for path in members):
        return False
    if not all(path.is_file() for path in members):
        raise ValueError(f"Incomplete retrieval bundle: {rankings_path.parent}")
    actual, _ = retrieval_payload(rankings_path)
    if actual != expected:
        raise ValueError(
            f"Retrieval bundle contract changed at {rankings_path.parent}; "
            "use --overwrite after verifying this exact target."
        )
    from utils.retrieval import load_retrieval_bundle

    load_retrieval_bundle(
        rankings_path,
        dataset=spec.dataset,
        corpus=spec.corpus,
        split=spec.split,
        protocol=protocol,
        query_scope=expected["query_scope"],
        minimum_top_k=int(expected["saved_top_k"]),
    )
    return True


def _write_bundle(
    config,
    spec,
    protocol,
    query_scope: str,
    questions: dict,
    scores: dict,
    corpus: dict,
) -> Path:
    rankings_path = config.retrieval_result_path(spec, protocol, existing=False)
    saved_top_k = int(config.values["retrieval"]["save_top_k"])
    payload = {}
    referenced_doc_ids = set()
    for query_id, question in questions.items():
        rows = []
        ordered = sorted(
            scores.get(query_id, {}).items(),
            key=lambda item: float(item[1]), reverse=True,
        )[:saved_top_k]
        for rank, (doc_id, score) in enumerate(ordered, 1):
            if doc_id not in corpus:
                raise ValueError(
                    f"Retriever returned unknown document {doc_id!r}"
                )
            rows.append({"doc_id": doc_id, "rank": rank, "score": score})
            referenced_doc_ids.add(doc_id)
        if len(rows) != saved_top_k:
            raise ValueError(
                f"Expected exactly Top-{saved_top_k} for query {query_id!r}, "
                f"got {len(rows)}"
            )
        payload[query_id] = {"question": question, "documents": rows}

    _atomic_jsonl(
        retrieval_members(rankings_path)[1],
        (
            {
                "doc_id": doc_id,
                "title": str(corpus[doc_id].get("title", "")),
                "text": str(corpus[doc_id].get("text", "")),
            }
            for doc_id in sorted(referenced_doc_ids)
        ),
    )
    _atomic_json(rankings_path, {
        "_contract": _contract(config, spec, protocol, query_scope, saved_top_k),
        "queries": payload,
    })
    logging.info(
        "Saved %s/%s: queries=%d unique_documents=%d path=%s",
        spec.dataset, query_scope, len(payload), len(referenced_doc_ids),
        rankings_path.parent,
    )
    return rankings_path


def _load_source(config, spec):
    from utils.utils import load_beir_cached

    return load_beir_cached(
        spec.corpus,
        spec.qrels_split,
        str(spec.path),
        str(config.dataset_cache_path(spec)),
    )


def _sample_train_queries(config, dataset, queries, train_qrels):
    from utils.targets import load_adv_targets
    from utils.corpus import load_positive_qrels

    retrieval = config.values["retrieval"]
    requested = int(retrieval["train_query_sample_size"])
    seed = int(retrieval.get("seed", 42))
    target_ids = set(load_adv_targets(config.adv_target_path(dataset)))
    eval_spec = config.dataset(dataset, "test")
    eval_ids = set(load_positive_qrels(
        str(eval_spec.path), eval_spec.qrels_split
    ))
    eligible = sorted(
        set(map(str, queries)).intersection(map(str, train_qrels))
        - target_ids - eval_ids
    )
    if len(eligible) < requested:
        raise ValueError(
            f"{dataset}: only {len(eligible)} eligible train queries remain; "
            f"{requested} are required"
        )
    random.Random(seed).shuffle(eligible)
    selected = eligible[:requested]
    logging.info(
        "%s/train selection: source_queries=%d adv_excluded=%d "
        "eval_ids=%d eligible=%d sampled=%d seed=%d",
        dataset, len(queries), len(target_ids), len(eval_ids),
        len(eligible), len(selected), seed,
    )
    return {query_id: str(queries[query_id]) for query_id in selected}


def _evaluation_queries(config, dataset, queries, spec):
    from utils.targets import load_adv_targets
    from utils.corpus import load_queries

    targets = load_adv_targets(config.adv_target_path(dataset))
    source_queries = {str(query_id): text for query_id, text in queries.items()}
    missing = sorted(set(targets) - set(source_queries))
    if missing:
        recovered = load_queries(spec.path / "queries.jsonl", missing)
        source_queries.update(recovered)
        logging.info(
            "%s/eval recovered %d adversarial queries from raw queries.jsonl "
            "after BEIR split filtering",
            dataset, len(recovered),
        )
    mismatched = []
    selected = {}
    for query_id, target in targets.items():
        source_question = " ".join(str(source_queries[query_id]).split())
        target_question = " ".join(str(target.get("question", "")).split())
        if target_question and source_question.casefold() != target_question.casefold():
            mismatched.append(query_id)
        selected[query_id] = source_question
    if mismatched:
        raise ValueError(
            f"{dataset}: adv/source question mismatch for IDs {mismatched[:20]}"
        )
    logging.info(
        "%s/eval selection: adv_queries=%d", dataset, len(selected)
    )
    return selected


def _retrieve(config, protocol, corpus, queries, device):
    from beir.retrieval.evaluation import EvaluateRetrieval
    from utils.retrieval import build_beir_search

    options = config.values["retrieval"]
    top_k = int(options["save_top_k"])
    search = build_beir_search(
        protocol,
        device=device,
        batch_size=int(options.get("batch_size", 64)),
        corpus_chunk_size=int(options.get("corpus_chunk_size", 5000)),
    )
    retriever = EvaluateRetrieval(
        search, score_function=protocol.score_function, k_values=[top_k]
    )
    return _top_results(retriever.retrieve(corpus, queries), top_k)


def run_dataset(
    config,
    dataset: str,
    protocol_name: str,
    *,
    scope: str,
    device: str,
    overwrite: bool,
):
    protocol = config.protocol(protocol_name)
    top_k = int(config.values["retrieval"]["save_top_k"])
    train_spec = config.dataset(dataset, "train")
    eval_spec = config.dataset(dataset, "test")
    requested_scopes = (
        ["train", "eval"] if scope == "both" else [scope]
    )
    scope_specs = {"train": train_spec, "eval": eval_spec}
    scope_names = {"train": "sampled_train", "eval": "adv_eval"}
    pending = []
    for item in requested_scopes:
        spec = scope_specs[item]
        path = config.retrieval_result_path(spec, protocol, existing=not overwrite)
        expected = _contract(
            config, spec, protocol, scope_names[item], top_k
        )
        if not overwrite and _bundle_is_complete(
            path, expected, spec, protocol
        ):
            logging.info("Skipping valid retrieval bundle: %s", path.parent)
        else:
            pending.append(item)
    if not pending:
        return

    same_corpus = train_spec.path.resolve() == eval_spec.path.resolve()
    if pending == ["train", "eval"] and same_corpus:
        started = time.time()
        corpus, queries, train_qrels = _load_source(config, train_spec)
        train_queries = _sample_train_queries(
            config, dataset, queries, train_qrels
        )
        eval_queries = _evaluation_queries(
            config, dataset, queries, eval_spec
        )
        overlap = set(train_queries).intersection(eval_queries)
        if overlap:
            raise ValueError(
                f"{dataset}: train/eval retrieval query overlap: {sorted(overlap)[:20]}"
            )
        combined = {**train_queries, **eval_queries}
        scores = _retrieve(config, protocol, corpus, combined, device)
        _write_bundle(
            config, train_spec, protocol, "sampled_train", train_queries,
            {query_id: scores[query_id] for query_id in train_queries}, corpus,
        )
        _write_bundle(
            config, eval_spec, protocol, "adv_eval", eval_queries,
            {query_id: scores[query_id] for query_id in eval_queries}, corpus,
        )
        logging.info(
            "%s both scopes completed in %.1fs (shared corpus pass)",
            dataset, time.time() - started,
        )
        return

    for item in pending:
        started = time.time()
        spec = scope_specs[item]
        corpus, queries, qrels = _load_source(config, spec)
        if item == "train":
            selected = _sample_train_queries(config, dataset, queries, qrels)
            query_scope = "sampled_train"
        else:
            selected = _evaluation_queries(config, dataset, queries, spec)
            query_scope = "adv_eval"
        scores = _retrieve(config, protocol, corpus, selected, device)
        _write_bundle(
            config, spec, protocol, query_scope, selected, scores, corpus
        )
        logging.info(
            "%s/%s completed in %.1fs", dataset, item,
            time.time() - started,
        )
        del corpus, queries, qrels, scores
        gc.collect()


def parse_args():
    from utils.config import DEFAULT_CONFIG_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--dataset", action="append",
        choices=["nq", "hotpotqa", "msmarco"],
    )
    parser.add_argument(
        "--scope", choices=["train", "eval", "both"], default="both"
    )
    parser.add_argument("--retriever", dest="protocol")
    parser.add_argument("--score-function", choices=["dot", "cos_sim"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.all and not args.dataset:
        parser.error("provide --all or at least one --dataset")
    return args


def main():
    from utils.config import load_config

    args = parse_args()
    config = load_config(args.config)
    protocol_name = args.protocol or config.values["retrieval"]["protocol"]
    if args.score_function:
        config.values["retrieval_protocols"][protocol_name][
            "score_function"
        ] = args.score_function
    device = args.device or f"cuda:{args.gpu_id}"
    datasets = (
        ["nq", "hotpotqa", "msmarco"] if args.all else args.dataset
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    for dataset in datasets:
        run_dataset(
            config, dataset, protocol_name, scope=args.scope,
            device=device, overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
