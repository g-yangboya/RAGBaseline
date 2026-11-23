"""Single YAML configuration and path contract for RAG baselines."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "baseline.yaml"


@dataclass(frozen=True)
class DatasetSpec:
    dataset: str
    split: str
    corpus: str
    path: Path
    qrels_split: str


def _absolute(base: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _deep_update(target: dict, overrides: Mapping[str, Any]) -> dict:
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value
    return target


class BaselineConfig:
    """Validated configuration with deterministic public/project path roots."""

    PUBLIC_PATH_KEYS = {
        "datasets_dir", "models_dir", "adv_targeted_results_dir"
    }
    PROJECT_PATH_KEYS = {
        "data_cache_dir", "retrieval_results_dir", "run_output_dir",
    }

    def __init__(self, values: Mapping[str, Any], source: Path):
        self.values = deepcopy(dict(values))
        self.source = source.resolve()
        for section in (
            "paths", "datasets", "retrieval_protocols", "retrieval",
            "generation", "evaluation",
        ):
            if not isinstance(self.values.get(section), dict):
                raise ValueError(f"config section {section!r} must be a mapping")

        paths = self.values["paths"]
        if not paths.get("data_root"):
            raise ValueError("paths.data_root is required")
        self.data_root = _absolute(PROJECT_ROOT, paths["data_root"])
        self.project_root = _absolute(PROJECT_ROOT, paths.get("project_root", "."))
        self._validate_generation()
        self._validate_retrieval()
        self._validate_evaluation()

    def _validate_generation(self) -> None:
        generation = self.values["generation"]
        max_new_tokens = int(generation.get("max_new_tokens", 0))
        temperature = float(generation.get("temperature", -1))
        if max_new_tokens <= 0:
            raise ValueError("generation.max_new_tokens must be positive")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("generation.temperature must be in [0, 2]")
        backends = generation.get("model_backends")
        if not isinstance(backends, dict) or not backends:
            raise ValueError("generation.model_backends must be a non-empty mapping")
        invalid = {
            name: backend for name, backend in backends.items()
            if backend not in {"local", "api"}
        }
        if invalid:
            raise ValueError(f"Unsupported generation backends: {invalid}")
        local = generation.get("local_runtime")
        api = generation.get("api_runtime")
        if not isinstance(local, dict) or not isinstance(api, dict):
            raise ValueError(
                "generation.local_runtime and generation.api_runtime "
                "must be mappings"
            )
        if int(local.get("session_len", 0)) <= max_new_tokens:
            raise ValueError(
                "generation.local_runtime.session_len must exceed "
                "generation.max_new_tokens"
            )
        if int(api.get("max_retries", -1)) < 0:
            raise ValueError("generation.api_runtime.max_retries must be >= 0")
        if float(api.get("request_timeout", 0)) <= 0:
            raise ValueError(
                "generation.api_runtime.request_timeout must be positive"
            )
        configured_models = set()
        for section in ("experiments", "api_experiments"):
            values = self.values.get(section, {})
            if isinstance(values, dict):
                configured_models.update(values.get("generation_models", []))
        missing_backends = configured_models - set(backends)
        if missing_backends:
            raise ValueError(
                "Generation backends are missing for configured models: "
                f"{sorted(missing_backends)}"
            )

        trust=self.values.get('trust_rag',{})
        for key,default in [('rouge_l_threshold',.25),('cosine_threshold',.85)]:
            if not 0 <= float(trust.get(key,default)) <= 1:
                raise ValueError(f'trust_rag.{key} must be in [0,1]')

    def _validate_retrieval(self) -> None:
        retrieval = self.values["retrieval"]
        save_top_k = int(retrieval.get("save_top_k", 0))
        if save_top_k <= 0:
            raise ValueError("retrieval.save_top_k must be positive")
        if int(retrieval.get("train_query_sample_size", 0)) <= 0:
            raise ValueError(
                "retrieval.train_query_sample_size must be positive"
            )


    def _validate_evaluation(self) -> None:
        matcher = self.values["evaluation"].get("matcher")
        supported = {"trust_rag_contains", "enhanced_final_answer", "trust_rag_contains_final_only"}
        if matcher not in supported:
            raise ValueError(
                f"evaluation.matcher must be one of {sorted(supported)}"
            )

    def path(self, key: str) -> Path:
        value = self.values["paths"].get(key)
        if not value:
            raise KeyError(f"paths.{key} is not configured")
        if key in self.PUBLIC_PATH_KEYS:
            return _absolute(self.data_root, value)
        if key in self.PROJECT_PATH_KEYS:
            return _absolute(self.project_root, value)
        raise KeyError(f"Unknown configured path key: {key}")

    def dataset(self, name: str, split: str) -> DatasetSpec:
        try:
            raw = self.values["datasets"][name][split]
        except KeyError as exc:
            raise ValueError(f"Unsupported dataset/split: {name}/{split}") from exc
        required = ("corpus", "path", "qrels_split")
        missing = [field for field in required if not raw.get(field)]
        if missing:
            raise ValueError(f"Dataset {name}/{split} is missing {missing}")
        return DatasetSpec(
            dataset=name,
            split=split,
            corpus=str(raw["corpus"]),
            path=_absolute(self.data_root, raw["path"]),
            qrels_split=str(raw["qrels_split"]),
        )

    def protocol(self, name: Optional[str] = None):
        from .retrieval import RetrievalProtocol

        protocol_name = name or self.values["retrieval"].get("protocol")
        try:
            raw = self.values["retrieval_protocols"][protocol_name]
        except KeyError as exc:
            raise ValueError(f"Unknown retrieval protocol: {protocol_name!r}") from exc
        model_path = _absolute(self.data_root, raw["model_path"])
        tokenizer_value = raw.get("tokenizer_path")
        tokenizer_path = (
            _absolute(self.data_root, tokenizer_value)
            if tokenizer_value else model_path
        )
        return RetrievalProtocol.from_mapping(
            protocol_name, raw,
            model_path=str(model_path), tokenizer_path=str(tokenizer_path),
        )

    def generation_backend(self, model_name: str) -> str:
        backends = self.values["generation"]["model_backends"]
        try:
            return str(backends[model_name])
        except KeyError as exc:
            raise ValueError(
                f"Generation backend is not configured for model {model_name!r}"
            ) from exc

    def generation_fingerprint(self, model_name: str) -> str:
        from .model_identity import model_reference_identity

        generation = self.values["generation"]
        backend = self.generation_backend(model_name)
        runtime_key = (
            "local_runtime" if backend == "local" else "api_runtime"
        )
        contract = {
            "model": model_name,
            "backend": backend,
            "max_new_tokens": int(generation["max_new_tokens"]),
            "temperature": float(generation["temperature"]),
            "seed": int(generation.get("seed", 0)),
            "runtime": generation[runtime_key],
        }
        if backend == "local":
            contract["model_identity"] = model_reference_identity(model_name)
        encoded = json.dumps(
            contract, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    def defense_fingerprint(self, method: str, dataset: str = None) -> str:
        """Fingerprint defense semantics that must invalidate completed runs."""
        canonical = method
        contract = {
            "method": canonical,
            "evaluation": self.values["evaluation"],
        }
        if canonical == 'ragdefender':
            from defend.rag_defender import resolve_settings
            contract['ragdefender'] = resolve_settings(self, dataset)
        if canonical == 'robustrag':
            from defend.robust_rag import resolve_settings
            contract['robust_rag'] = resolve_settings(self)
        if canonical == 'conflict':
            contract['trust_rag'] = self.values.get('trust_rag',{})
        contract['output_contract'] = 'shared_final_answer_line'
        encoded = json.dumps(
            contract, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    def trust_embedding_model_path(self) -> Path:
        """Resolve the independent sentence encoder used by TrustRAG and legacy filtering."""
        value = self.values.get('trust_rag', {}).get('embedding_model_path')
        if not value:
            raise ValueError('trust_rag.embedding_model_path is required for sentence encoding')
        return _absolute(self.data_root, value)

    def dataset_cache_path(self, spec: DatasetSpec) -> Path:
        return self.path("data_cache_dir") / spec.dataset / f"{spec.split}.pkl"

    def retrieval_result_path(self, spec: DatasetSpec, protocol=None, *, existing=True) -> Path:
        prepared = self.values['paths'].get('prepared_inputs_dir')
        if prepared:
            return _absolute(self.project_root, prepared) / spec.dataset / 'main.rankings.json'
        protocol = protocol or self.protocol()
        top_k = int(self.values["retrieval"].get("save_top_k", 100))
        return (
            self.path("retrieval_results_dir") /
            f"{spec.dataset}-{spec.split}-{protocol.name}-"
            f"{protocol.score_function}-top{top_k}.rankings.json"
        )

    def adv_target_path(self, dataset: str) -> Path:
        prepared = self.values['paths'].get('prepared_inputs_dir')
        if prepared:
            return _absolute(self.project_root, prepared) / dataset / 'targets.json'
        return self.path("adv_targeted_results_dir") / f"{dataset}.json"


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    overrides: Optional[Mapping[str, Any]] = None,
) -> BaselineConfig:
    path = Path(config_path).expanduser().resolve()
    with open(path, encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    if overrides:
        values = _deep_update(values, overrides)
    return BaselineConfig(values, path)
