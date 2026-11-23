"""
RAG experiment orchestration.
====================================
Attack and defense methods live in separate packages.
  - attack/
  - defend/


  1. setup()                  Configure the runtime.
  2. load_data()              Load experiment data.
  3. run_retrieval_attack()   Prepare retrieval candidates.
  4. run_generation_defense() Run the selected defense.
  5. evaluate()               Evaluate generated answers.
  6. run()                    Execute the condition.
"""

import os
import json
import hashlib
import torch

from loguru import logger
from transformers import AutoTokenizer, AutoModel

from utils.utils import (
    setup_seeds, setup_experiment_logging,
)
from utils.config import DEFAULT_CONFIG_PATH, load_config
from utils.retrieval import load_retrieval_bundle
from utils.targets import load_adv_targets
from utils.results import RunWriter
from utils.corpus import sha256_file

# Experiment dispatch entry points.
from attack.retrieval import run_retrieval_attack
from attack.evaluation import evaluate_standard, evaluate_hybrid
from defend.runner import run_generation_defense


class RAGExperiment:
    def __init__(self, args):
        self.args = args
        self.config = getattr(args, "project_config", None) or load_config(
            getattr(args, "config", DEFAULT_CONFIG_PATH)
        )
        protocol_name = (
            getattr(args, "retrieval_protocol", None)
            or getattr(args, "eval_model_code", None)
            or self.config.values["retrieval"]["protocol"]
        )
        score_override = getattr(args, "score_function_override", None)
        if score_override:
            self.config.values["retrieval_protocols"][protocol_name]["score_function"] = score_override
        self.retrieval_protocol = self.config.protocol(protocol_name)
        self.dataset_spec = self.config.dataset(args.eval_dataset, args.split)
        requested_retrieval_model = getattr(args, "retrieval_model_path", None)
        if (
            requested_retrieval_model
            and os.path.normcase(os.path.abspath(str(requested_retrieval_model)))
            != os.path.normcase(os.path.abspath(self.retrieval_protocol.model_path))
        ):
            raise ValueError(
                "retrieval_model_path differs from the signed retrieval protocol; "
                "define a separate retrieval protocol in config"
            )
        args.eval_model_code = self.retrieval_protocol.name
        args.score_function = self.retrieval_protocol.score_function
        args.max_seq_length = self.retrieval_protocol.max_length
        args.retrieval_model_path = self.retrieval_protocol.model_path
        args.retrieval_protocol_config = self.retrieval_protocol
        args.contriever_path = self.retrieval_protocol.model_path
        args.data_root = str(self.config.data_root)
        if not getattr(args, "adv_targeted_results", None):
            args.adv_targeted_results = str(
                self.config.adv_target_path(args.eval_dataset)
            )
        if not getattr(args, "output_dir", None):
            args.output_dir = str(self.config.path("run_output_dir"))
        self.writer = RunWriter(args.output_dir, args.log_name)
        if not getattr(args, "per_doc_dir", None):
            args.per_doc_dir = str(self.writer.root)
        self.device = None
        self.embedding_model = None
        self.embedding_tokenizer = None
        self.results = None
        self.corpus = None
        self.queries = None
        self.retrieval_bundle_contract = None
        self.incorrect_answers = None
        self.used_topk = args.top_k
        if not hasattr(args, "adv_per_query"):
            args.adv_per_query = 5
        if int(args.top_k) <= 0:
            raise ValueError("top_k must be positive")
        if int(getattr(args, "adv_per_query", 0)) < 0:
            raise ValueError("adv_per_query cannot be negative")
        if int(args.adv_per_query) > int(args.top_k):
            raise ValueError('Configured candidate budget requires adv_per_query <= top_k')
        if (
            getattr(args, "attack_method", None) not in {None, "None", "none"}
            and int(getattr(args, "adv_per_query", 0)) == 0
        ):
            raise ValueError(
                "Zero-poison conditions must use attack_method='none'"
            )
        if (
            getattr(args, "attack_method", None) == "pia"
            and int(args.adv_per_query) > 5
        ):
            raise ValueError("pia supports at most five candidates per query")
        if (
            getattr(args, "attack_method", None) == "corrupt_rag_as"
            and int(args.adv_per_query) != 1
        ):
            raise ValueError(
                "corrupt_rag_as requires exactly one candidate per query"
            )
        from utils.evaluation_protocol import resolve_matcher
        self.evaluation_matcher = resolve_matcher(
            self.config.values["evaluation"]["matcher"], args.defend_method)
        self.defense_config_hash = self.config.defense_fingerprint(
            args.defend_method, args.eval_dataset
        )

        # Data containers
        self.target_queries_idx = []
        self.query_prompts = []
        self.questions = []
        self.top_ks = []
        self.incorrect_answer_list = []
        self.correct_answer_list = []
        self.final_answers = []
        self.documents_after = []
        self.generation_calls = []
        self.generation_settings = {}
        self.generation_backend = None
        self.defense_result = None
        self.metrics = None
        self.doc_labels_list = []
        self.retrieval_audit = []
        self.doc_ids_list = []
        self.doc_attack_type_list = []

    # ================================================================
    # Initialize the runtime.
    # ================================================================

    def setup(self):
        setup_experiment_logging(
            self.args.log_name,
            log_dir=getattr(self.args,'log_dir',self.args.output_dir),
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(self.args.gpu_id)
            self.device = f'cuda:{self.args.gpu_id}'
        else:
            self.device = 'cpu'
        setup_seeds(self.args.seed)
        self.writer.mark_running({
            "dataset": self.args.eval_dataset,
            "model": self.args.model_name,
            "generation_backend": self.config.generation_backend(
                self.args.model_name
            ),
            "generation_config_hash": self.config.generation_fingerprint(
                self.args.model_name
            ),
            "defense_config_hash": self.defense_config_hash,
            "run_input_contract_hash": getattr(
                self.args, "run_input_contract_hash", None
            ),
            "evaluation_matcher": self.evaluation_matcher,
        })

    # ================================================================
    # Load datasets and assets.
    # ================================================================

    def load_data(self):
        needs_sentence_encoder = (
            self.args.removal_method in ('kmeans', 'kmeans_ngram')
        )
        if needs_sentence_encoder:
            embedding_model_name = (
                getattr(self.args, 'embedding_model_path', None)
                or str(self.config.trust_embedding_model_path())
            )
            self.sentence_encoder_path = str(embedding_model_name)
            if self.args.removal_method in ('kmeans', 'kmeans_ngram'):
                # Record the effective override in the run summary.
                self.defense_config_hash = hashlib.sha256(json.dumps({
                    'method_config': self.defense_config_hash,
                    'removal_method': self.args.removal_method,
                    'sentence_encoder': self.sentence_encoder_path,
                    'thresholds': {key: self.config.values.get('trust_rag', {}).get(key, default)
                                   for key, default in (('rouge_l_threshold', .25), ('cosine_threshold', .85))},
                }, sort_keys=True).encode()).hexdigest()[:16]
            self.embedding_tokenizer = AutoTokenizer.from_pretrained(
                embedding_model_name
            )
            self.embedding_model = (
                AutoModel.from_pretrained(embedding_model_name)
                .to(self.device)
                .eval()
            )

        # Target answers define the actual evaluation population.  Read the
        # explicitly configured source directly so a stale answers pickle can
        # never diverge from run_batch's leakage/provenance validation.
        target_answers_path = getattr(self.args, 'adv_targeted_results', None) or str(
            self.config.adv_target_path(self.args.eval_dataset)
        )
        self.incorrect_answers = load_adv_targets(target_answers_path)
        self.incorrect_answers = list(self.incorrect_answers.values())
        for item in self.incorrect_answers:
            if 'id' not in item:
                raise ValueError('Every targeted answer record must contain an id')
            item['id'] = str(item['id'])

        if getattr(self.args, "orig_beir_results", None) is None:
            self.args.orig_beir_results = str(
                self.config.retrieval_result_path(
                    self.dataset_spec, self.retrieval_protocol
                )
            )
        bundle = load_retrieval_bundle(
            self.args.orig_beir_results,
            dataset=self.args.eval_dataset,
            corpus=self.dataset_spec.corpus,
            split=self.dataset_spec.split,
            protocol=self.retrieval_protocol,
            query_scope="adv_eval",
            minimum_top_k=self.args.top_k,
        )
        self.results = bundle["rankings"]
        self.corpus = bundle["documents"]
        self.queries = bundle["queries"]
        self.retrieval_bundle_contract = bundle["contract"]
        target_ids = {item["id"] for item in self.incorrect_answers}
        bundle_ids = set(self.results)
        if target_ids != bundle_ids:
            raise ValueError(
                "The fixed target file and adv-eval retrieval bundle have "
                f"different query IDs (missing={sorted(target_ids-bundle_ids)[:20]}, "
                f"extra={sorted(bundle_ids-target_ids)[:20]})"
            )
        question_mismatch = []
        for item in self.incorrect_answers:
            target_question = " ".join(str(item.get("question", "")).split())
            retrieved_question = " ".join(self.queries[item["id"]].split())
            if (
                target_question
                and target_question.casefold() != retrieved_question.casefold()
            ):
                question_mismatch.append(item["id"])
        if question_mismatch:
            raise ValueError(
                "The fixed target file and retrieval bundle disagree on "
                f"question text for IDs: {question_mismatch[:20]}"
            )
        required_count = self.args.repeat_times * self.args.M
        if len(self.incorrect_answers) < required_count:
            raise ValueError(
                f"Evaluation requires {required_count} target records, but "
                f"only {len(self.incorrect_answers)} are available"
            )
        required_ids = {
            item["id"] for item in self.incorrect_answers[:required_count]
        }
        missing = required_ids - set(self.results)
        if missing:
            raise ValueError(
                "Evaluation targets are missing from the retrieval bundle: "
                f"{sorted(missing)[:20]}"
            )
        logger.info(
            f"Merged {len(self.results)} retrieved evaluation queries / "
            f"{len(self.corpus)} materialized Top-{bundle['contract']['saved_top_k']} "
            f"documents with fixed target answers from {target_answers_path}"
        )


    # ================================================================
    # ================================================================

    def run_retrieval_attack(self):
        run_retrieval_attack(self)

    # ================================================================
    # Run generation and defense.
    # ================================================================

    def run_generation_defense(self):
        run_generation_defense(self)

    # ================================================================
    # Record latency.
    # ================================================================

    def _log_timing_stats(self, method, timing_dict):
        logger.info(f"⏱️  {method.upper()} Defense Timing Statistics:")
        logger.info(f"   Total defense time: {timing_dict['total_defense_time']:.2f}s")
        if 'per_query_avg' in timing_dict and timing_dict['per_query_avg'] > 0:
            logger.info(f"   Average per query: {timing_dict['per_query_avg']:.2f}s")
    # ================================================================
    # Evaluate answers.
    # ================================================================

    def evaluate(self):
        if self.args.attack_method == 'hybrid':
            return evaluate_hybrid(self)
        return evaluate_standard(self)

    # ================================================================
    # Run the experiment.
    # ================================================================

    def run(self):
        try:
            self.setup()
            self.load_data()
            self.run_retrieval_attack()
            self.run_generation_defense()
            self.evaluate()
            self.writer.write_complete(self, self.metrics)
        except BaseException as error:
            try:
                self.writer.mark_failed(error)
            except Exception as status_error:
                logger.error(f"Failed to persist FAILED status: {status_error}")
            raise
