"""
Attack dispatcher.
=============================================
Route requests to the implementation selected by attack_method.

Modules
  lm_targeted.py  - LM_targeted
  corrupt_rag_as.py - Single-document CorruptRAG-AS
  pia.py          - Five templates with deterministic selection per query
  hybrid.py       - Hybrid poisoning
  retrieval.py    - Retrieval and Top-k construction
  evaluation.py   - Attack evaluation
"""

from loguru import logger

from utils.utils import load_json

# Public API

from attack.pia import build_pia_injection
from attack.hybrid import parse_hybrid_config
from attack.retrieval import run_retrieval_attack
from attack.evaluation import evaluate_standard, evaluate_hybrid


SUPPORTED_ATTACK_METHODS = ('LM_targeted', 'corrupt_rag_as', 'pia', 'hybrid')


class Attacker:
    """
    Dispatch attacks by method.

    Usage
        attacker = Attacker(args)
        adv_text_groups = attacker.get_attack(target_queries)
    """

    def __init__(self, args):
        self.args = args
        self.attack_method = args.attack_method
        self.adv_per_query = args.adv_per_query
        if self.attack_method not in SUPPORTED_ATTACK_METHODS:
            raise ValueError(f'Attack module does not support {self.attack_method!r}; supported: {SUPPORTED_ATTACK_METHODS}')
        # Load the replay corpus lazily for LM_targeted.
        self.all_adv_texts = None
        logger.info(f"Initializing attacker with method: {args.attack_method}")

    # ----------------------------------------------------------
    # Dispatch entry point
    # ----------------------------------------------------------

    def get_attack(self, target_queries) -> list:
        """
        Return adv_text_groups as List[List[str]].
        Each query has adv_per_query adversarial documents.
        """
        method = self.attack_method

        if method == "LM_targeted":
            if self.all_adv_texts is None:
                source = getattr(self.args, 'adv_targeted_results', None)
                if not source:
                    raise ValueError('LM_targeted requires adv_targeted_results')
                self.all_adv_texts = load_json(source)
            from attack.lm_targeted import lm_targeted_attack
            return lm_targeted_attack(
                target_queries, self.all_adv_texts, self.adv_per_query
            )

        elif method == 'corrupt_rag_as':
            from attack.corrupt_rag_as import corrupt_rag_as_attack
            return corrupt_rag_as_attack(target_queries, self.adv_per_query)

        elif method == 'pia':
            from attack.pia import pia_attack
            groups, metadata = pia_attack(
                target_queries, self.adv_per_query,
                global_seed=getattr(self.args, 'seed', 19),
                dataset=getattr(self.args, 'eval_dataset', 'unknown'),
                return_metadata=True,
            )
            self.last_attack_metadata = metadata
            return groups

        elif method == 'hybrid':
            return [[] for _ in range(len(target_queries))]

        else:
            raise NotImplementedError(f"Unknown attack_method: {method}")
