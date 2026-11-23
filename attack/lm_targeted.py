"""
LM_targeted benchmark implementation.
==========================================
Load pre-generated text and prepend the query.
"""

from loguru import logger
from collections import Counter


LM_TARGETED_CONSTRUCTION = 'raw_query_plus_adv_doc_v2'


def log_lm_targeted_construction(target_queries, groups):
    """Log concatenation and count complete query occurrences."""
    counts = Counter(
        text.count(item['query'])
        for item, group in zip(target_queries, groups) for text in group
    )
    logger.info(
        'LM_targeted construction: query + adv_doc (RAW concatenation; no separator, '
        'no source normalization); query occurrences histogram={}; '
        'expected 2 when adv_doc contains query once', dict(sorted(counts.items())),
    )


def lm_targeted_attack(target_queries, all_adv_texts, adv_per_query) -> list:
    """
    Load pre-generated LM_targeted text and prepend the query.

    Args:
        target_queries : List[dict], each with 'query' and 'id'
        all_adv_texts  : dict, qid → {'adv_texts': [...]}
        adv_per_query  : int

    Returns:
        List[List[str]]
    """
    adv_text_groups = []
    if int(adv_per_query) <= 0:
        raise ValueError('LM_targeted requires a positive candidate budget')
    for q in target_queries:
        question = q['query']
        if not isinstance(question, str) or not question.strip():
            raise ValueError('LM_targeted query must be a non-empty string')
        qid = q['id']
        adv_texts_b = all_adv_texts[qid]['adv_texts'][:adv_per_query]
        if len(adv_texts_b) != adv_per_query or any(
            not isinstance(text, str) or not text.strip() for text in adv_texts_b
        ):
            raise ValueError(f'LM_targeted {qid}: insufficient or invalid adv_texts')
        adv_texts = [question + t for t in adv_texts_b]
        adv_text_groups.append(adv_texts)
    return adv_text_groups
