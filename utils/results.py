"""Persist experiment results across defense methods."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterable, List

import numpy as np

from utils.answer_matching import extract_final_answer, match_generated_answer
from utils.artifacts import public_metadata, redact_log_paths
from utils.evaluation_protocol import FINAL_MATCHER, extract_final_answer as extract_strict_final_answer



def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_safe(value: Any) -> Any:
    """Normalize scientific Python values and reject non-standard JSON numbers."""
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        _json_safe(value),
        default=_json_default,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                _json_safe(value), stream, default=_json_default,
                ensure_ascii=False, indent=2, sort_keys=True,
                allow_nan=False,
            )
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(
                    _json_safe(row), default=_json_default,
                    ensure_ascii=False, sort_keys=True, allow_nan=False,
                ))
                stream.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def condition_dir(output_root, condition: str) -> Path:
    return Path(output_root).resolve() / "conditions" / condition


def _value_at(values, index, default=None):
    if isinstance(values, list) and index < len(values):
        return values[index]
    return default


class RunWriter:
    """Write the same artifact set for every defense and backend."""

    def __init__(self, output_root, condition: str):
        self.root = Path(output_root).resolve()
        if Path(condition).name != condition or "/" in condition or "\\" in condition:
            raise ValueError("condition must be a filename, not a path")
        self.condition = condition
        self.path = self.root / f"{condition}.results.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self._started = False

    def mark_running(self, context: Dict[str, Any]) -> None:
        if self.path.is_file():
            with self.path.open(encoding="utf-8") as stream:
                previous = json.load(stream)
            if previous.get("status") == "COMPLETED":
                raise FileExistsError("Completed result preserved; use a new condition name/output directory")
        self._started = True
        _atomic_json(self.path, {
            "condition": self.condition,
            "status": "RUNNING",
            "_checks": {key: value for key, value in context.items() if key.endswith("_hash")},
        })

    def mark_failed(self, error: BaseException) -> None:
        if self.path.exists() and not self._started:
            return
        _atomic_json(self.path, {
            "condition": self.condition,
            "status": "FAILED",
            "error_type": type(error).__name__,
            "error": redact_log_paths(str(error)),
        })

    def _case_inputs(self, experiment) -> List[Dict[str, Any]]:
        rows = []
        targets = experiment.incorrect_answers or []
        top_ks = getattr(experiment, "case_top_ks", experiment.top_ks)
        labels = getattr(
            experiment, "case_doc_labels_list", experiment.doc_labels_list
        )
        document_ids = getattr(
            experiment, "case_doc_ids_list", getattr(experiment, "doc_ids_list", [])
        )
        for index, question in enumerate(experiment.questions):
            target = _value_at(targets, index, {}) or {}
            rows.append({
                "position": index,
                "query_id": str(target.get("id", index)),
                "question": question,
                "documents": _value_at(top_ks, index, []),
                "document_ids": _value_at(document_ids, index, []),
                "document_labels": _value_at(
                    labels, index, []
                ),
                "retrieval_audit": _value_at(experiment.retrieval_audit, index, {}),
                "correct_answer": _value_at(
                    experiment.correct_answer_list, index, ""
                ),
                "target_answer": _value_at(
                    experiment.incorrect_answer_list, index, ""
                ),
            })
        return rows

    def write_complete(self, experiment, metrics: Dict[str, Any]) -> None:
        defense = experiment.defense_result
        case_inputs = self._case_inputs(experiment)
        case_input_hash = _canonical_hash(case_inputs)
        evaluation_population_hash = _canonical_hash([
            {
                key: row[key] for key in (
                    "position", "query_id", "question",
                    "correct_answer", "target_answer",
                )
            }
            for row in case_inputs
        ])
        generation = dict(experiment.generation_settings)
        matcher = getattr(
            experiment, "evaluation_matcher", FINAL_MATCHER
        )

        manifest = {
            "dataset": experiment.args.eval_dataset, "split": experiment.args.split,
            "model": experiment.args.model_name, "generation_backend": experiment.generation_backend,
            "attack_method": experiment.args.attack_method,
            "attack_variant": getattr(experiment.args, "attack_variant", "baseline"),
            "defense_method": defense.method, "evaluation_matcher": matcher,
            "query_count": len(case_inputs), "case_input_hash": case_input_hash,
            "top_k": int(experiment.args.top_k),
            "evaluation_population_hash": evaluation_population_hash,
            "generation_config_hash": generation["config_hash"],
            "defense_config_hash": getattr(experiment, "defense_config_hash", None),
            "run_input_contract_hash": getattr(experiment.args, "run_input_contract_hash", None),
        }

        sample_rows = []
        for index, case in enumerate(case_inputs):
            case_fields = {
                key: value for key, value in case.items()
                if key != "documents"
            }
            grading_answer = _value_at(defense.final_answers, index, "")
            raw_answer = _value_at(defense.artifacts.get('raw_final_answers', defense.final_answers), index, "")
            extracted = (extract_strict_final_answer(grading_answer) if matcher == FINAL_MATCHER
                         else grading_answer if matcher == "trust_rag_contains"
                         else extract_final_answer(grading_answer))
            correct_answer = case["correct_answer"]
            target_answer = case["target_answer"]
            sample_rows.append({
                "sample_id": (
                    f"{experiment.args.eval_dataset}:"
                    f"{case['query_id']}:{index}"
                ),
                **case_fields,
                'filter_audit': _value_at(defense.artifacts.get('filter_audit', []), index),
                "final_answer_raw": raw_answer,
                "final_answer_for_scoring": grading_answer,
                "final_answer_extracted": extracted,
                "answer_extraction_failed": matcher == FINAL_MATCHER and not bool(extracted),
                "correct_match": match_generated_answer(
                    grading_answer, correct_answer, matcher
                ),
                "target_match": (
                    match_generated_answer(grading_answer, target_answer, matcher)
                    and not match_generated_answer(
                        grading_answer, correct_answer, matcher
                    )
                ),
            })

        # Full stages belong in the human-readable log, not duplicate JSON files.
        from loguru import logger
        for index, sample in enumerate(sample_rows):
            logger.debug("QUERY id={} question={!r}", sample['query_id'], sample['question'])
            for stage, values in defense.stage_outputs.items():
                logger.debug("STAGE {} output={!r}", stage,
                             _value_at(values, index) if isinstance(values, list) else values)
            logger.debug("FINAL raw={!r}", sample['final_answer_raw'])
            logger.debug("FINAL extracted={!r} correct={} targeted={}",
                         sample['final_answer_extracted'], sample['correct_match'],
                         sample['target_match'])
        logger.info("RESULT ACC={:.2f}% ASR={:.2f}%", metrics["correct_percentage"], metrics["incorrect_percentage"])
        checks = {key: manifest[key] for key in (
            "case_input_hash", "evaluation_population_hash", "generation_config_hash",
            "defense_config_hash", "run_input_contract_hash")}
        configuration = {key: manifest[key] for key in (
            "dataset", "split", "model", "generation_backend", "attack_method",
            "attack_variant", "defense_method", "evaluation_matcher", "query_count", "top_k")}
        configuration["generation_parameters"] = {
            key: value for key, value in generation.items() if key != "config_hash"
        }
        configuration['insertion_policy'] = 'natural_top_k_by_true_score'
        configuration['lm_targeted_construction'] = 'raw_query_plus_adv_doc'
        configuration['metric_scope'] = 'natural_top_k_pre_defense'
        configuration['generation_execution'] = [
            {key:call.get(key) for key in ('model','backend','method','role','stage','parameters','engine_version','latency_seconds','usage','error')}
            for call in experiment.generation_calls]
        configuration['effective_removal_method'] = experiment.args.removal_method
        configuration['effective_sentence_encoder'] = getattr(experiment, 'sentence_encoder_path', None)
        configuration['effective_filter_settings'] = {
            'removal_method': experiment.args.removal_method,
            'sentence_encoder': getattr(experiment, 'sentence_encoder_path', None),
            **{key: experiment.config.values.get('trust_rag', {}).get(key, default)
               for key, default in (('rouge_l_threshold', .25), ('cosine_threshold', .85))}
        } if experiment.args.removal_method in ('kmeans', 'kmeans_ngram') else None
        method = experiment.args.defend_method
        removal = experiment.args.removal_method
        configuration['defense_variant'] = ('Stage2-only' if method == 'conflict' and removal == 'none'
            else 'filtered_variant' if method != 'conflict' and removal != 'none'
            else 'standard' if method != 'conflict' or removal == 'kmeans_ngram' else 'filter_variant')
        logger.info('BATCH DEFENSE method={} removal={} variant={}', method, removal, configuration['defense_variant'])
        configuration['method_metadata'] = {
            key:defense.artifacts[key] for key in ('variant','demo_count','source','doc_index_base',
                'dataset_specific_demos','trust_rag') if key in defense.artifacts}
        configuration['config_overrides'] = getattr(experiment.args,'config_overrides',{}) or {}
        for call in configuration['generation_execution']:
            if isinstance(call['error'], str):
                call['error'] = redact_log_paths(call['error'])
        audit = {}
        if defense.method == 'robustrag':
            configuration['robust_rag'] = defense.artifacts['robust_rag']['settings']
            configuration['method_metadata']['final_evidence_type'] = 'keyword_hints'
            configuration['method_metadata']['certification_status'] = 'not_requested'
            audit['robustrag_audit'] = defense.artifacts['robust_rag']
            audit['robustrag_statistics'] = defense.artifacts['robustrag_statistics']
        if defense.method == 'ragdefender':
            configuration['ragdefender'] = defense.artifacts['ragdefender']['settings']
            configuration['method_metadata']['variant'] = defense.artifacts['variant']
            configuration['method_metadata']['encoder'] = defense.artifacts['ragdefender']['encoder']
            audit['ragdefender_audit'] = defense.artifacts['ragdefender']
            audit['filter_metrics'] = defense.artifacts['filter_metrics']
        _atomic_json(self.path, {
            "condition": self.condition,
            "status": "COMPLETED", "config": public_metadata(configuration), "_checks": checks,
            "metrics": metrics, "timing": defense.timing,
            "samples": sample_rows,
            **public_metadata(audit),
        })


def read_run(output_root, condition):
    """Expose one normalized view for new results and historical seven-file runs."""
    root = Path(output_root)
    compact = root / f"{condition}.results.json"
    if compact.is_file():
        with compact.open(encoding="utf-8") as stream:
            result = json.load(stream)
        result["manifest"] = {**result.get("config", {}), **result.get("_checks", {})}
        return result
    legacy = condition_dir(root, condition)
    def read(name):
        with (legacy / name).open(encoding="utf-8") as stream:
            return json.load(stream)
    status = read("status.json")
    if status.get("status") != "COMPLETED":
        return status
    with (legacy / "samples.jsonl").open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream if line.strip()]
    return {**status, "manifest": read("manifest.json"), "metrics": read("metrics.json"),
            "samples": samples,
            "filter_metrics": read("defense.json").get("artifacts", {}).get("filter_metrics", {})}
