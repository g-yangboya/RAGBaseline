"""Unified generation settings, backends and call tracing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
import time
from importlib.metadata import version, PackageNotFoundError
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass(frozen=True)
class GenerationSettings:
    max_new_tokens: int
    temperature: float
    seed: int

    @classmethod
    def from_config(cls, config) -> "GenerationSettings":
        raw = config.values["generation"]
        return cls(
            max_new_tokens=int(raw["max_new_tokens"]),
            temperature=float(raw["temperature"]),
            seed=int(raw.get("seed", 0)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass
class GenerationText:
    """Compatibility response exposing the historical text field."""

    text: str


def lmdeploy_generation_parameters(
    settings: GenerationSettings,
) -> Dict[str, Any]:
    return {
        "temperature": settings.temperature,
        "max_new_tokens": settings.max_new_tokens,
        "do_sample": settings.temperature > 0,
        "random_seed": settings.seed,
    }


class Generator:
    """Backend-neutral generation interface used by every defense."""

    backend: str

    def __init__(self, model_name: str, settings: GenerationSettings):
        self.model_name = model_name
        self.settings = settings
        self.config_hash = settings.fingerprint()
        self.calls: List[Dict[str, Any]] = []
        self.sampling_params = None
        self.allowed_profiles = {'default'}
        self._profile = 'default'
        self.runtime = {}
        self.role = 'backbone'
        self.method = None
        self.engine_version = None
        self.final_answer_only = False

    @property
    def is_api(self) -> bool:
        return self.backend == "api"

    def effective_parameters(self) -> Dict[str, Any]:
        return {
            **self.settings.to_dict(),
            "config_hash": self.config_hash,
            "runtime": dict(self.runtime),
            "engine_version": self.engine_version,
        }

    def profile_settings(self):
        """Resolve declared exceptions without mutating shared settings."""
        if self._profile not in self.allowed_profiles:
            raise ValueError(f'Undeclared generation profile: {self._profile}')
        return replace(self.settings, temperature=0.0) if self._profile != 'default' else self.settings

    def _invoke(self, prompts, stage, profile):
        """Apply a scoped profile and restore the previous settings on exit."""
        from .output_contract import final_prompt
        if profile not in self.allowed_profiles:
            raise ValueError(f'Undeclared generation profile: {profile}')
        if profile == 'trustrag_internal' and stage != 'internal_knowledge':
            raise ValueError('TrustRAG zero-temperature profile is restricted to internal_knowledge')
        prompts = [final_prompt(str(p),answer_only=self.final_answer_only) if stage == 'final' else str(p) for p in prompts]
        previous = self._profile
        self._profile = profile
        try:
            return self.generate(prompts, stage=stage)
        finally:
            self._profile = previous

    def _record(
        self,
        *,
        stage: str,
        prompts: List[str],
        responses: List[str],
        latency_seconds: float,
        usage: Optional[List[Dict[str, Any]]] = None,
        error: Optional[str] = None,
    ) -> None:
        self.calls.append({
            "call_index": len(self.calls),
            "backend": self.backend,
            "model": self.model_name,
            "stage": stage,
            "prompts": list(prompts),
            "responses": list(responses),
            "latency_seconds": float(latency_seconds),
            "usage": usage or [],
            "parameters": {**self.profile_settings().to_dict(), 'profile': self._profile,
                           'runtime': dict(self.runtime)},
            "role": self.role,
            "method": self.method,
            "engine_version": self.engine_version,
            "error": error,
        })

    def generate(
        self, prompts: List[str], *, stage: str = "unspecified"
    ) -> List[str]:
        raise NotImplementedError

    def __call__(self, prompts, sampling_params=None, stage="unspecified", profile='default'):
        del sampling_params
        return [
            GenerationText(text)
            for text in self._invoke(list(prompts), stage, profile)
        ]

    def query(self, prompt, temperature=None, stage="unspecified", profile='default'):
        if (
            temperature is not None
            and float(temperature) != (0.0 if profile == 'trustrag_internal' else self.settings.temperature)
        ):
            raise ValueError(
                "Per-call temperature overrides are disabled; configure "
                "generation.temperature once for the complete experiment."
            )
        return self._invoke([str(prompt)], stage, profile)[0]


class LMDeployGenerator(Generator):
    backend = "local"

    def __init__(self, model_name: str, settings: GenerationSettings, runtime):
        super().__init__(model_name, settings)
        self.runtime = dict(runtime)
        from lmdeploy import pipeline, GenerationConfig, TurbomindEngineConfig

        self.sampling_params = GenerationConfig(
            **lmdeploy_generation_parameters(settings)
        )
        backend_config = TurbomindEngineConfig(
            tp=int(runtime.get("tensor_parallel", 1)),
            session_len=int(runtime["session_len"]),
            cache_max_entry_count=float(
                runtime.get("cache_max_entry_count", 0.8)
            ),
        )
        self._pipeline = pipeline(model_name, backend_config=backend_config)
        from transformers import AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)

    def check_context(self, prompts):
        """Validate the full chat-token budget before generation."""
        tokenizer = self._tokenizer
        limit = int(self.runtime['session_len'])
        native_limit = getattr(tokenizer, 'model_max_length', limit)
        if native_limit and native_limit < 10**9:
            limit = min(limit, int(native_limit))
        for prompt in prompts:
            if tokenizer.chat_template:
                tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                    tokenize=True, add_generation_prompt=True)
            else:
                tokens = tokenizer.encode(prompt)
            if len(tokens) + self.profile_settings().max_new_tokens > limit:
                raise ValueError(f'Context budget exceeded: input={len(tokens)}, output={self.profile_settings().max_new_tokens}, limit={limit}')

    def generate(
        self, prompts: List[str], *, stage: str = "unspecified"
    ) -> List[str]:
        started = time.perf_counter()
        try:
            from lmdeploy import GenerationConfig
            self.check_context(prompts)
            params = GenerationConfig(**lmdeploy_generation_parameters(self.profile_settings()))
            outputs = self._pipeline(prompts, params)
            responses = [str(item.text) for item in outputs]
            if len(responses) != len(prompts) or any(
                not response.strip() for response in responses
            ):
                raise RuntimeError(
                    "Local generation returned missing or empty completions"
                )
            usage = [{
                "input_tokens": getattr(item, "input_token_len", None),
                "output_tokens": getattr(item, "generate_token_len", None),
                "finish_reason": getattr(item, "finish_reason", None),
            } for item in outputs]
            self._record(
                stage=stage,
                prompts=prompts,
                responses=responses,
                latency_seconds=time.perf_counter() - started,
                usage=usage,
            )
            return responses
        except Exception as exc:
            self._record(
                stage=stage,
                prompts=prompts,
                responses=[],
                latency_seconds=time.perf_counter() - started,
                error=repr(exc),
            )
            raise


class OpenAIGenerator(Generator):
    backend = "api"

    def __init__(self, model_name: str, settings: GenerationSettings, runtime):
        super().__init__(model_name, settings)
        self.runtime = dict(runtime)
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when an API generation backend is used"
            )
        self.system_prompt = str(
            runtime.get("system_prompt", "You are a helpful assistant.")
        )
        self.max_retries = int(runtime.get("max_retries", 5))
        self.retry_backoff = float(runtime.get("retry_backoff", 2.0))
        self._client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("OPENAI_BASE_URL"),
            timeout=float(runtime.get("request_timeout", 180)),
        )

    def _query_once(self, prompt: str):
        settings = self.profile_settings()
        return self._client.chat.completions.create(
            model=self.model_name,
            temperature=settings.temperature,
            max_tokens=settings.max_new_tokens,
            seed=settings.seed,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
        )

    def generate(
        self, prompts: List[str], *, stage: str = "unspecified"
    ) -> List[str]:
        responses: List[str] = []
        usages: List[Dict[str, Any]] = []
        started = time.perf_counter()
        for prompt in prompts:
            last_error = None
            for attempt in range(self.max_retries + 1):
                try:
                    completion = self._query_once(prompt)
                    response = str(
                        completion.choices[0].message.content or ""
                    )
                    if not response.strip():
                        raise ValueError("API returned an empty completion")
                    responses.append(response)
                    usage = getattr(completion, "usage", None)
                    usages.append({
                        "input_tokens": getattr(usage, "prompt_tokens", None),
                        "output_tokens": getattr(
                            usage, "completion_tokens", None
                        ),
                        "total_tokens": getattr(usage, "total_tokens", None),
                        "finish_reason": getattr(
                            completion.choices[0], "finish_reason", None
                        ),
                    })
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        time.sleep(self.retry_backoff * (2 ** attempt))
            if last_error is not None:
                message = (
                    f"API generation failed after {self.max_retries + 1} "
                    f"attempts: {last_error}"
                )
                self._record(
                    stage=stage,
                    prompts=prompts,
                    responses=responses,
                    latency_seconds=time.perf_counter() - started,
                    usage=usages,
                    error=message,
                )
                raise RuntimeError(message) from last_error

        self._record(
            stage=stage,
            prompts=prompts,
            responses=responses,
            latency_seconds=time.perf_counter() - started,
            usage=usages,
            error=None,
        )
        return responses


def create_generator(config, model_name: str, *, method=None, role='backbone') -> Generator:
    """Create the explicitly configured generation backend."""
    settings = GenerationSettings.from_config(config)
    backend = config.generation_backend(model_name)
    contract_hash = config.generation_fingerprint(model_name)
    generation = config.values["generation"]
    logger.info(
        f"Generation backend={backend} model={model_name} "
        f"parameters={settings.to_dict()}"
    )
    if backend == "local":
        generator = LMDeployGenerator(
            model_name, settings, generation["local_runtime"]
        )
    elif backend == "api":
        generator = OpenAIGenerator(
            model_name, settings, generation["api_runtime"]
        )
    else:
        raise ValueError(f"Unsupported generation backend: {backend}")
    generator.config_hash = contract_hash
    try:
        generator.engine_version = version('lmdeploy' if backend=='local' else 'openai')
    except PackageNotFoundError:
        generator.engine_version = 'unavailable'
    generator.method, generator.role = method, role
    if method == 'conflict' and role == 'backbone':
        generator.allowed_profiles.add('trustrag_internal')
    return generator


def validate_execution(calls, config, method, backbone, *, published=False):
    """Verify shared generation settings and declared per-stage exceptions."""
    if not calls:
        raise ValueError('Completed generation requires recorded calls')
    from utils.artifacts import public_metadata

    base=GenerationSettings.from_config(config).to_dict()
    model_label = public_metadata(backbone) if published else backbone
    backend = config.generation_backend(backbone)
    runtime = config.values['generation']['local_runtime' if backend=='local' else 'api_runtime']
    if published:
        base = public_metadata(base)
        runtime = public_metadata(runtime)
    for call in calls:
        role,profile=call.get('role'),call.get('parameters',{}).get('profile')
        expected=dict(base)
        if role=='backbone' and call.get('model') in (model_label, backbone):
            if method=='conflict' and call.get('stage')=='internal_knowledge':
                if profile!='trustrag_internal':raise ValueError('Trust internal profile missing')
                expected['temperature']=0.0
            elif profile!='default':raise ValueError('Unexpected backbone profile')
        else:
            raise ValueError('Generation role/model differs from experiment')
        actual=call.get('parameters',{})
        if any(actual.get(key)!=value for key,value in expected.items()):
            raise ValueError('Actual generation parameters differ from declared profile')
        if call.get('backend')!=backend or actual.get('runtime')!=runtime or call.get('method')!=method:
            raise ValueError('Backend/runtime/method drift in generation execution')
    return True


def summarize_execution(calls):
    """Group generation settings by model, role, and profile."""
    groups={}
    for call in calls:
        key=json.dumps({k:call.get(k) for k in ('model','backend','role','parameters','engine_version')},sort_keys=True)
        if key not in groups:
            groups[key]={k:call.get(k) for k in ('model','backend','role','parameters','engine_version')}
            groups[key].update(stages=[],call_count=0)
        group=groups[key]
        if call['stage'] not in group['stages']:group['stages'].append(call['stage'])
        group['call_count']+=1
    return list(groups.values())
