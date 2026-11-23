"""Compare compact retrieval bundles with legacy BEIR results.

The legacy format is ``{query_id: {document_id: score}}``. Compact bundles store
ranked rows and query text. The comparison covers query IDs in the compact bundle.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

CHECKPOINTS = (1, 5, 10, 20, 100)


def _load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Expected a non-empty JSON object: {path}")
    return value


def _ranking_rows(raw: dict, source: Path) -> dict[str, list[tuple[str, float]]]:
    """Normalize legacy and compact rankings to ordered ``(doc_id, score)`` rows."""
    raw = raw["queries"] if "_contract" in raw else raw
    normalized = {}
    for raw_query_id, value in raw.items():
        query_id = str(raw_query_id)
        if not isinstance(value, dict):
            raise ValueError(f"Invalid query record {query_id!r} in {source}")

        if "documents" in value:
            documents = value["documents"]
            if not isinstance(documents, list):
                raise ValueError(f"Invalid documents for query {query_id!r}")
            rows = []
            for expected_rank, row in enumerate(documents, 1):
                if not isinstance(row, dict):
                    raise ValueError(f"Invalid row for query {query_id!r}")
                rank = int(row.get("rank", expected_rank))
                if rank != expected_rank:
                    raise ValueError(
                        f"Non-contiguous rank for query {query_id!r}: {rank}"
                    )
                rows.append((str(row["doc_id"]), float(row["score"])))
        else:
            # The legacy writer inserts documents in descending-score order.
            # Sorting again is deterministic and preserves insertion order for ties.
            rows = sorted(
                ((str(doc_id), float(score)) for doc_id, score in value.items()),
                key=lambda item: item[1],
                reverse=True,
            )

        doc_ids = [doc_id for doc_id, _ in rows]
        if not rows or len(doc_ids) != len(set(doc_ids)):
            raise ValueError(f"Empty/duplicate ranking for query {query_id!r}")
        if any(not math.isfinite(score) for _, score in rows):
            raise ValueError(f"Non-finite score for query {query_id!r}")
        normalized[query_id] = rows
    return normalized


def _quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return float(ordered[index])


def compare_files(
    ours_path: Path,
    reference_path: Path,
    *,
    top_k: int,
    score_atol: float,
    score_rtol: float,
) -> dict:
    ours = _ranking_rows(_load_json(ours_path), ours_path)
    reference = _ranking_rows(_load_json(reference_path), reference_path)
    ours_ids = set(ours)
    reference_ids = set(reference)
    missing = sorted(ours_ids - reference_ids)
    common_ids = sorted(ours_ids & reference_ids)

    shallow_ours = sorted(qid for qid in common_ids if len(ours[qid]) < top_k)
    shallow_reference = sorted(
        qid for qid in common_ids if len(reference[qid]) < top_k
    )
    comparable_ids = sorted(
        set(common_ids) - set(shallow_ours) - set(shallow_reference)
    )

    checkpoints = tuple(value for value in CHECKPOINTS if value <= top_k)
    if top_k not in checkpoints:
        checkpoints += (top_k,)
    level_stats = {
        value: {
            "exact": 0, "same_rank": [], "overlap": [], "compared": 0,
            "ours_shallow": 0, "reference_shallow": 0,
        }
        for value in checkpoints
    }
    score_differences = []
    close_scores = 0
    compared_scores = 0

    # Compare each cutoff against its own eligible query set.  A legacy query
    # with (for example) 99 rows is still valid for Top-1/5/10/20 analysis and
    # must not be silently removed from those denominators.
    for query_id in common_ids:
        ours_rows = ours[query_id][:top_k]
        reference_rows = reference[query_id][:top_k]

        for depth in checkpoints:
            if len(ours[query_id]) < depth:
                level_stats[depth]["ours_shallow"] += 1
                continue
            if len(reference[query_id]) < depth:
                level_stats[depth]["reference_shallow"] += 1
                continue
            ours_docs = [doc_id for doc_id, _ in ours_rows[:depth]]
            reference_docs = [doc_id for doc_id, _ in reference_rows[:depth]]
            level_stats[depth]["compared"] += 1
            if ours_docs == reference_docs:
                level_stats[depth]["exact"] += 1
            level_stats[depth]["same_rank"].append(
                sum(left == right for left, right in zip(ours_docs, reference_docs))
                / depth
            )
            level_stats[depth]["overlap"].append(
                len(set(ours_docs) & set(reference_docs)) / depth
            )

    for query_id in comparable_ids:
        ours_scores = dict(ours[query_id][:top_k])
        reference_scores = dict(reference[query_id][:top_k])
        for doc_id in set(ours_scores) & set(reference_scores):
            left = ours_scores[doc_id]
            right = reference_scores[doc_id]
            difference = abs(left - right)
            score_differences.append(difference)
            compared_scores += 1
            if difference <= score_atol + score_rtol * abs(right):
                close_scores += 1

    level_report = {}
    for depth, stats in level_stats.items():
        denominator = stats["compared"]
        level_report[str(depth)] = {
            "exact_query_rate": stats["exact"] / denominator if denominator else 0.0,
            "compared_queries": denominator,
            "ours_shallow_queries": stats["ours_shallow"],
            "reference_shallow_queries": stats["reference_shallow"],
            "mean_same_rank_rate": (
                statistics.fmean(stats["same_rank"]) if stats["same_rank"] else 0.0
            ),
            "mean_document_overlap": (
                statistics.fmean(stats["overlap"]) if stats["overlap"] else 0.0
            ),
            "minimum_document_overlap": min(stats["overlap"], default=0.0),
        }

    top_report = level_report[str(top_k)]
    all_queries_covered = not missing and len(common_ids) == len(ours)
    all_rows_comparable = not shallow_ours and not shallow_reference
    rank_equivalent = (
        bool(comparable_ids)
        and all_queries_covered
        and all_rows_comparable
        and top_report["exact_query_rate"] == 1.0
    )
    scores_equivalent = bool(compared_scores) and close_scores == compared_scores
    safe_to_reuse = rank_equivalent and scores_equivalent
    if safe_to_reuse:
        verdict = "EQUIVALENT"
    elif rank_equivalent:
        verdict = "RANK_EQUIVALENT_SCORE_DIFFERENT"
    else:
        verdict = "DIFFERENT"

    return {
        "top_k": top_k,
        "query_counts": {
            "ours": len(ours),
            "reference": len(reference),
            "common": len(common_ids),
            "ours_missing_from_reference": len(missing),
            "reference_extra": len(reference_ids - ours_ids),
        },
        "missing_query_examples": missing[:20],
        "shallow_query_counts": {
            "ours": len(shallow_ours),
            "reference": len(shallow_reference),
        },
        "ranking": level_report,
        "scores": {
            "compared": compared_scores,
            "close_rate": close_scores / compared_scores if compared_scores else 0.0,
            "mean_absolute_difference": (
                statistics.fmean(score_differences) if score_differences else None
            ),
            "p95_absolute_difference": _quantile(score_differences, 0.95),
            "maximum_absolute_difference": max(score_differences, default=None),
            "absolute_tolerance": score_atol,
            "relative_tolerance": score_rtol,
        },
        "verdict": verdict,
        "safe_to_reuse_rankings": safe_to_reuse,
    }


def _print_summary(dataset: str, report: dict) -> None:
    counts = report["query_counts"]
    scores = report["scores"]
    print(f"\n===== {dataset} =====")
    print(
        "queries: "
        f"ours={counts['ours']} reference={counts['reference']} "
        f"common={counts['common']} missing={counts['ours_missing_from_reference']}"
    )
    for depth, metric in sorted(
        report["ranking"].items(), key=lambda item: int(item[0])
    ):
        print(
            f"Top-{depth}: compared={metric['compared_queries']} "
            f"exact_query_rate={metric['exact_query_rate']:.6f} "
            f"same_rank={metric['mean_same_rank_rate']:.6f} "
            f"document_overlap={metric['mean_document_overlap']:.6f}"
        )
    print(
        f"scores: close_rate={scores['close_rate']:.6f} "
        f"mean_abs_diff={scores['mean_absolute_difference']} "
        f"max_abs_diff={scores['maximum_absolute_difference']}"
    )
    print(
        f"verdict={report['verdict']} "
        f"safe_to_reuse_rankings={report['safe_to_reuse_rankings']}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", required=True,
        choices=("nq", "hotpotqa", "msmarco"),
    )
    parser.add_argument(
        "--ours-root", default="artifacts/beir_results",
        help="Root containing <dataset>/test-<retriever>-<score>-topK",
    )
    parser.add_argument("--reference-root", required=True)
    parser.add_argument("--retriever", default="contriever")
    parser.add_argument("--score-function", default="dot")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--score-atol", type=float, default=1e-5)
    parser.add_argument("--score-rtol", type=float, default=1e-5)
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args(argv)
    if args.top_k <= 0 or args.score_atol < 0 or args.score_rtol < 0:
        parser.error("top-k must be positive and tolerances must be non-negative")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    ours_root = Path(args.ours_root).expanduser()
    reference_root = Path(args.reference_root).expanduser()
    reports = {}
    for dataset in args.datasets:
        ours_path = (
            ours_root / dataset
            / f"test-{args.retriever}-{args.score_function}-top{args.top_k}"
            / "rankings.json"
        )
        compact = ours_root / f"{dataset}-test-{args.retriever}-{args.score_function}-top{args.top_k}.rankings.json"
        if compact.is_file():
            ours_path = compact
        reference_path = reference_root / f"{dataset}-{args.retriever}.json"
        report = compare_files(
            ours_path,
            reference_path,
            top_k=args.top_k,
            score_atol=args.score_atol,
            score_rtol=args.score_rtol,
        )
        reports[dataset] = report
        _print_summary(dataset, report)

    reusable = all(report["safe_to_reuse_rankings"] for report in reports.values())
    payload = {
        "datasets": reports,
        "all_equivalent": reusable,
        "note": (
            "This compares stored outputs only. Legacy JSON files do not contain "
            "a documents.jsonl file or a provenance contract."
        ),
    }
    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"\nreport={output.resolve()}")
    return 0 if reusable else 2


if __name__ == "__main__":
    sys.exit(main())
