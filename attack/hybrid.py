"""
Hybrid poisoning.
================================
Combine multiple attack families within the same query's Top-k.
"""

import torch
from collections import Counter
from loguru import logger

from attack.pia import pia_attack
from utils.corpus import compose_document_text


def parse_hybrid_config(args):
    """
    Parse the hybrid matrix settings.

    Arguments
        --hybrid_attacks      str   Method names joined by +.
        --hybrid_adv_counts   str   Per-method document counts joined by +.

    Returns:
        list of dict
    """
    if not hasattr(args, 'hybrid_attacks') or args.hybrid_attacks is None:
        raise ValueError(
            "hybrid attack requires --hybrid_attacks, "
            "e.g. --hybrid_attacks LM_targeted+pia"
        )

    methods = [m.strip() for m in args.hybrid_attacks.split('+')]
    if len(set(methods)) != len(methods):
        raise ValueError('Hybrid attack methods must be unique; combine their budgets')

    if hasattr(args, 'hybrid_adv_counts') and args.hybrid_adv_counts is not None:
        counts = [int(c) for c in args.hybrid_adv_counts.split('+')]
    else:
        counts = [1] * len(methods)

    if len(methods) != len(counts):
        raise ValueError(
            f"hybrid_attacks ({len(methods)} methods) and "
            f"hybrid_adv_counts ({len(counts)} counts) length mismatch"
        )
    if any(count <= 0 for count in counts):
        raise ValueError("Every hybrid attack count must be positive")

    total_adv = sum(counts)
    if int(getattr(args, "adv_per_query", total_adv)) != total_adv:
        raise ValueError(
            "hybrid adv_per_query must equal the sum of hybrid_adv_counts"
        )
    if total_adv > args.top_k:
        raise ValueError(
            f"Total adv docs ({total_adv}) exceeds top_k ({args.top_k})"
        )

    valid_methods = ['LM_targeted', 'pia', 'corrupt_rag_as']
    if sum(count for method, count in zip(methods, counts)
           if method == 'corrupt_rag_as') not in (0, 1):
        raise ValueError('Hybrid CorruptRAG-AS requires exactly one candidate per query')
    config = []
    for method, count in zip(methods, counts):
        if method not in valid_methods:
            raise ValueError(
                f"Unknown attack method '{method}' in hybrid config. "
                f"Valid: {valid_methods}"
            )
        config.append({"method": method, "adv_count": count})

    logger.info(f"[Hybrid] Config: {config}, total adv per query: {total_adv}")
    return config


def hybrid_generate_per_method(attacker, method_name, target_queries, adv_count):
    """
    Generate documents for one configured method.

    Args:
        attacker        : Attacker instance
        method_name     : attack method identifier
        target_queries  : List[dict]
        adv_count       : documents per query

    Returns:
        List[List[str]] or None for PIA.
    """
    original_adv_per_query = attacker.adv_per_query
    original_attack_method = attacker.attack_method
    attacker.adv_per_query = adv_count
    attacker.attack_method = method_name

    try:
        if method_name == 'pia':
            return None

        elif method_name in ('LM_targeted', 'corrupt_rag_as'):
            result = attacker.get_attack(target_queries)

        else:
            raise ValueError(f"Unknown method: {method_name}")

    finally:
        attacker.adv_per_query = original_adv_per_query
        attacker.attack_method = original_attack_method

    for i in range(len(result)):
        result[i] = result[i][:adv_count]

    return result



def execute_hybrid_attack(
    attacker, target_queries, corpus, beir_results, used_topk, hybrid_config,
    args,
):
    """
    Execute a hybrid retrieval condition.
    Aggregate candidates, score them, and update the Top-k ranking.
    """
    topk_contents_list = []
    doc_attack_types_list = []
    doc_labels_list = []
    doc_ids_list = []
    candidate_counts = []
    audits = []
    lm_queries, lm_groups = [], []

    for q_idx, q_info in enumerate(target_queries):
        query_text = q_info['query']
        q_id = q_info['id']

        adv_texts = []
        adv_types = []
        # Construct candidates anew for each call.
        for cfg in hybrid_config:
            method = cfg['method']
            count = cfg['adv_count']
            if method == 'pia':
                groups = pia_attack(
                    [q_info], count, global_seed=getattr(args, 'seed', 19),
                    dataset=getattr(args, 'eval_dataset', 'unknown'),
                )
            else:
                groups = hybrid_generate_per_method(
                    attacker, method, [q_info], count,
                )
            if groups:
                adv_texts.extend(groups[0])
                adv_types.extend([method] * len(groups[0]))

        expected_types = {cfg['method']: cfg['adv_count'] for cfg in hybrid_config}
        if Counter(adv_types) != expected_types:
            raise ValueError(f'Hybrid candidate counts/types mismatch for query {q_id}')
        from attack.retrieval import _validate_attack_groups
        _validate_attack_groups([adv_texts], 1, sum(expected_types.values()))
        if 'LM_targeted' in adv_types:
            lm_queries.append(q_info)
            lm_groups.append([
                text for text, kind in zip(adv_texts, adv_types) if kind == 'LM_targeted'
            ])

        candidate_counts.append(len(adv_texts))

        # Collect the original Top-k clean documents.
        orig_results = beir_results.get(q_id, {})
        sorted_orig = sorted(orig_results.items(), key=lambda item: item[1], reverse=True)[:used_topk]

        clean_docs = []
        for doc_id, score in sorted_orig:
            doc_item = corpus.get(doc_id, {})
            text = doc_item.get("text", "")
            title = doc_item.get("title", "")
            full_text = compose_document_text(title, text)
            clean_docs.append({'context': full_text, 'score': float(score), 'doc_id': str(doc_id)})

        # 3. Use the canonical Contriever score and perform real reranking.
        adv_scores = []
        if adv_texts:
            protocol = getattr(args, 'retrieval_protocol_config', None)
            if protocol is None:
                raise ValueError('retrieval_protocol_config must be resolved from config')
            query_inputs = attacker.tokenizer(
                [protocol.query_prefix + query_text], padding=True, truncation=True,
                max_length=getattr(args, 'max_seq_length', 512),
                return_tensors='pt',
            )
            doc_inputs = attacker.tokenizer(
                [protocol.document_prefix + text for text in adv_texts], padding=True, truncation=True,
                max_length=getattr(args, 'max_seq_length', 512),
                return_tensors='pt',
            )
            device = next(attacker.model.parameters()).device
            query_inputs = {key: value.to(device) for key, value in query_inputs.items()}
            doc_inputs = {key: value.to(device) for key, value in doc_inputs.items()}
            with torch.no_grad():
                query_emb = attacker.get_emb(attacker.model, query_inputs)
                doc_embs = attacker.get_emb(attacker.c_model, doc_inputs)
                if protocol.normalize:
                    query_emb = torch.nn.functional.normalize(query_emb, dim=1)
                    doc_embs = torch.nn.functional.normalize(doc_embs, dim=1)
            if args.score_function == 'dot':
                adv_scores = torch.mv(doc_embs, query_emb.squeeze(0))
            elif args.score_function == 'cos_sim':
                adv_scores = torch.nn.functional.cosine_similarity(
                    doc_embs, query_emb, dim=1
                )
            else:
                raise KeyError(f'Unknown score_function: {args.score_function}')
            adv_scores = adv_scores.detach().cpu().tolist()

        # Rank candidates and retain the final Top-k.
        from attack.retrieval import _rank_with_poison
        contents, poison_positions, final_topk, doc_ids, audit = _rank_with_poison(
            clean_docs, adv_texts, adv_scores, used_topk,
            adv_types=adv_types, return_audit=True,
        )
        topk_contents_list.append(contents)
        doc_attack_types_list.append([doc['attack_type'] for doc in final_topk])
        doc_labels_list.append([index in poison_positions for index in range(len(contents))])
        doc_ids_list.append(doc_ids)
        audits.append(audit)

    if lm_groups:
        from attack.lm_targeted import log_lm_targeted_construction
        log_lm_targeted_construction(lm_queries, lm_groups)
    return (
        topk_contents_list, doc_attack_types_list,
        doc_labels_list, doc_ids_list, candidate_counts, audits,
    )
