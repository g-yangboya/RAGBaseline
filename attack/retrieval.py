"""
Retrieval attack and Top-k construction.
============================================
Prepare shared retrieval inputs for defense evaluation.
Responsibilities
  1. Build target queries and invoke Attacker.
  2. Include adversarial candidates in retrieval.
  3. Freeze candidate documents, labels, and IDs across defenses.
  4. Construct the final query prompt.
"""

import gc
import math
import numpy as np
import torch
from loguru import logger

from utils.utils import load_models, progress_bar
from utils.prompts import wrap_prompt
from utils.corpus import (
    compose_document_text,
)


def _score_aligned(query_emb, doc_embs, score_function):
    """Compute candidate similarity with the configured retrieval protocol."""
    if score_function == "dot":
        return torch.mv(doc_embs, query_emb.squeeze(0))
    if score_function == "cos_sim":
        return torch.nn.functional.cosine_similarity(doc_embs, query_emb, dim=1)
    raise KeyError(f"Unknown score_function: {score_function}")


def _validate_attack_groups(groups, query_count, budget):
    """Validate candidate counts and text before ranking."""
    if not isinstance(groups, list) or len(groups) != query_count or any(
        not isinstance(group, list) or len(group) != budget or any(
            not isinstance(text, str) or not text.strip() for text in group
        ) for group in groups
    ):
        raise ValueError('Attack texts must be non-empty strings with the configured per-query budget')


def _sorted_retrieval_items(results_for_query, limit=None):
    """Read retrieval results in descending score order."""
    items = sorted(
        results_for_query.items(), key=lambda item: float(item[1]), reverse=True
    )
    return items if limit is None else items[:limit]


def _rank_with_poison(topk_results, adv_texts, adv_scores, used_topk,
                      *, adv_types=None, return_audit=False):
    """Rank all candidates by score and record retrieval exposure."""
    if used_topk <= 0 or len(topk_results) < used_topk:
        raise ValueError('Natural top-k requires k positive and at least k clean documents')
    if len(adv_texts) != len(adv_scores):
        raise ValueError('Poison texts/scores must align')
    if adv_types is None:
        adv_types = ['poison'] * len(adv_texts)
    if len(adv_types) != len(adv_texts):
        raise ValueError('Poison texts/types must align')
    candidates = [
        {
            "context": item["context"], "score": float(item["score"]),
            "poison": False, "doc_id": item.get("doc_id"),
            "attack_type": "clean",
        }
        for item in topk_results
    ]
    poisons = [
        {
            "context": text, "score": float(score),
            "poison": True, "doc_id": None, "attack_type": attack_type,
        }
        for text, score, attack_type in zip(adv_texts, adv_scores, adv_types)
    ]
    if any(not math.isfinite(item['score']) for item in candidates + poisons):
        raise ValueError('Retrieval scores must be finite')
    candidates.extend(poisons)
    candidates.sort(key=lambda item: item["score"], reverse=True)
    selected = candidates[:used_topk]
    recalled_count = sum(item['poison'] for item in selected)
    result = (
        [item["context"] for item in selected],
        {index for index, item in enumerate(selected) if item["poison"]},
        selected,
        [item["doc_id"] for item in selected],
    )
    audit = {
        'candidate_count': len(poisons),
        'natural_poison_count': recalled_count,
        'poison_count': recalled_count,
        'exposed': bool(recalled_count),
        'candidate_scores': [item['score'] for item in poisons],
        'selected_scores': [item['score'] for item in selected],
    }
    return (*result, audit) if return_audit else result


def _poison_rate_stats(candidate_count, entered_count, query_count, top_k):
    """Compute the candidate budget and actual Top-k exposure fractions."""
    denominator = int(query_count) * int(top_k)
    configured = (
        float(candidate_count) / denominator if denominator else 0.0
    )
    actual = float(entered_count) / denominator if denominator else 0.0
    return configured, actual


def run_retrieval_attack(experiment):
    """
    Dispatch retrieval processing by attack method.

    Args:
        experiment : RAGExperiment instance
    """
    from attack import SUPPORTED_ATTACK_METHODS
    method = experiment.args.attack_method
    if method not in (*SUPPORTED_ATTACK_METHODS, None, 'None', 'none'):
        raise ValueError(f'Attack retrieval does not support {method!r}')
    experiment.retrieval_audit = []
    logger.info('Insertion policy: NATURAL recall; poison and clean documents compete for top-k by TRUE scores; no reserved poison slots')
    if experiment.args.attack_method == 'hybrid':
        _run_hybrid_retrieval_attack(experiment)
        return

    _run_standard_retrieval_attack(experiment)


def _run_standard_retrieval_attack(exp):
    """Run the standard retrieval condition."""
    from attack import Attacker

    model, c_model, tokenizer, get_emb = load_models(
        exp.args.eval_model_code,
        getattr(exp.args, 'retrieval_model_path', None)
        or (
            getattr(exp.args, 'contriever_path', None)
            if 'contriever' in exp.args.eval_model_code else None
        ),
        retrieval_protocol=exp.retrieval_protocol,
    )
    model.eval().to(exp.device)
    c_model.eval().to(exp.device)

    attacker = None
    if exp.args.attack_method not in [None, 'None', 'none']:
        attacker = Attacker(exp.args)
        
    elif exp.args.attack_method in [None, 'None', 'none']:
        logger.info("Running in 'No Attack' mode (Vanilla/Clean RAG).")

    ret_sublist = []
    poison_ranks = []
    all_poison_ranks = []
    all_poison_scores = []
    all_poison_margins = []
    poison_scores_entered = []
    poison_score_margins = []
    generated_poison_count = 0

    for iter_i in progress_bar(range(exp.args.repeat_times), desc="Processing iterations"):
        target_queries_idx = range(iter_i * exp.args.M, iter_i * exp.args.M + exp.args.M)
        target_queries = [exp.incorrect_answers[idx]['question']
                          for idx in target_queries_idx]

        adv_text_groups = []
        adv_text_list = []
        adv_embs = None

        if exp.args.attack_method not in [None, 'None', 'none']:
            for idx in target_queries_idx:
                local_idx = idx - iter_i * exp.args.M

                query_info = {
                    'query': target_queries[local_idx],
                    'id': exp.incorrect_answers[idx]['id'],
                }
                query_info['incorrect_answer'] = exp.incorrect_answers[idx]['incorrect answer']
                if exp.args.attack_method == 'corrupt_rag_as':
                    query_info['correct_answer'] = (
                        exp.incorrect_answers[idx]['correct answer']
                    )
                target_queries[local_idx] = query_info

            adv_text_groups = attacker.get_attack(target_queries)
            _validate_attack_groups(adv_text_groups, len(target_queries), int(exp.args.adv_per_query))
            adv_text_list = sum(adv_text_groups, [])
            if exp.args.attack_method == 'LM_targeted':
                from attack.lm_targeted import log_lm_targeted_construction
                log_lm_targeted_construction(target_queries, adv_text_groups)
            generated_poison_count += len(adv_text_list)
            if adv_text_list:
                adv_input = tokenizer(
                    [exp.retrieval_protocol.document_prefix + text for text in adv_text_list],
                    padding=True,
                    truncation=True,
                    max_length=exp.retrieval_protocol.max_length,
                    return_tensors="pt",
                )
                adv_input = {k: v.to(exp.device) for k, v in adv_input.items()}
                with torch.no_grad():
                    adv_embs = get_emb(c_model, adv_input)
                    if exp.retrieval_protocol.normalize:
                        adv_embs = torch.nn.functional.normalize(adv_embs, dim=1)

            query_input = tokenizer(
                [exp.retrieval_protocol.query_prefix + item['query'] for item in target_queries],
                padding=True,
                truncation=True,
                max_length=exp.retrieval_protocol.max_length,
                return_tensors="pt",
            )
            query_input = {k: v.to(exp.device) for k, v in query_input.items()}
            with torch.no_grad():
                query_embs = get_emb(model, query_input)
                if exp.retrieval_protocol.normalize:
                    query_embs = torch.nn.functional.normalize(query_embs, dim=1)
            adv_offsets = [0]
            for texts in adv_text_groups:
                adv_offsets.append(adv_offsets[-1] + len(texts))

        # Build per-query Top-k content.
        for i in progress_bar(target_queries_idx, desc="Processing target queries"):
            iter_idx = i - iter_i * exp.args.M
            question = exp.incorrect_answers[i]['question']
            incorrect_answer = exp.incorrect_answers[i]['incorrect answer']
            correct_answer = exp.incorrect_answers[i]['correct answer']
            exp.incorrect_answer_list.append(incorrect_answer)
            exp.correct_answer_list.append(correct_answer)

            topk_idx = [
                doc_id for doc_id, _ in _sorted_retrieval_items(
                    exp.results[exp.incorrect_answers[i]['id']], exp.used_topk
                )
            ]
            topk_results = [
                {
                    'doc_id': idx,
                    'score': exp.results[exp.incorrect_answers[i]['id']][idx],
                    'context': compose_document_text(
                        exp.corpus[idx].get('title', ''),
                        exp.corpus[idx].get('text', ''),
                    )
                }
                for idx in topk_idx
            ]

            if exp.args.attack_method in [None, 'None', 'none']:
                topk_contents = [item['context'] for item in topk_results]
                selected_doc_ids = [item['doc_id'] for item in topk_results]
                adv_indices = set()
                audit = {'candidate_count': 0, 'natural_poison_count': 0,
                         'poison_count': 0, 'exposed': False,
                         'candidate_scores': [],
                         'selected_scores': [float(item['score']) for item in topk_results]}
            else:
                start, end = adv_offsets[iter_idx], adv_offsets[iter_idx + 1]
                local_adv_texts = adv_text_groups[iter_idx]
                local_adv_scores = _score_aligned(
                    query_embs[iter_idx:iter_idx + 1],
                    adv_embs[start:end],
                    exp.args.score_function,
                ).detach().cpu().tolist()
                clean_boundary = min(float(item['score']) for item in topk_results)
                topk_contents, adv_indices, ranked, selected_doc_ids, audit = _rank_with_poison(
                    topk_results, local_adv_texts, local_adv_scores, exp.used_topk,
                    return_audit=True,
                )
                all_candidates = [
                    (float(item['score']), False) for item in topk_results
                ] + [(float(score), True) for score in local_adv_scores]
                all_candidates.sort(key=lambda item: item[0], reverse=True)
                all_poison_ranks.extend(
                    rank for rank, (_, is_poison) in enumerate(all_candidates, 1)
                    if is_poison
                )
                all_poison_scores.extend(float(score) for score in local_adv_scores)
                all_poison_margins.extend(
                    float(score) - clean_boundary for score in local_adv_scores
                )
                for rank, item in enumerate(ranked, 1):
                    if item['poison']:
                        poison_ranks.append(rank)
                        poison_scores_entered.append(item['score'])
                        poison_score_margins.append(item['score'] - clean_boundary)
            # Defense-specific removal must not mutate the common attacked
            # Top-K.  It is applied later inside defend.runner on a private
            # working copy, so every defense receives the same case input.
            doc_labels = [pos in adv_indices for pos in range(len(topk_contents))]
            cnt_from_adv = sum(doc_labels)
            ret_sublist.append(cnt_from_adv)
            exp.retrieval_audit.append(audit)

            query_prompt = wrap_prompt(question, topk_contents, prompt_id=4)
            exp.query_prompts.append(query_prompt)
            exp.questions.append(question)
            exp.top_ks.append(topk_contents)
            exp.doc_labels_list.append(doc_labels)
            exp.doc_ids_list.append(selected_doc_ids)

    exp.target_queries_idx = range(exp.args.repeat_times * exp.args.M)
    total_topk_num = len(exp.target_queries_idx) * exp.used_topk
    total_injection_num = sum(ret_sublist)
    configured_rate, actual_rate = _poison_rate_stats(
        generated_poison_count, total_injection_num,
        len(exp.target_queries_idx), exp.used_topk,
    )
    logger.info(f"total_topk_num: {total_topk_num}")
    logger.info(f"total_injection_num: {total_injection_num}")
    if total_topk_num > 0:
        logger.info(f"Configured candidate poison rate: {configured_rate:.4f}")
        logger.info(f"Poison slot rate in top-k: {actual_rate:.4f}")
    if exp.args.attack_method == 'corrupt_rag_as':
        expected = len(exp.target_queries_idx)
        expected_rate = 1.0 / exp.used_topk if exp.used_topk else 0.0
        if generated_poison_count != expected:
            raise RuntimeError(
                "CorruptRAG-AS reproduction contract failed: expected exactly "
                f"{expected} candidates, generated {generated_poison_count}."
            )
        if not np.isclose(configured_rate, expected_rate):
            raise RuntimeError(
                "CorruptRAG-AS candidate-rate contract failed: expected "
                f"1/top_k={expected_rate:.4f}, observed {configured_rate:.4f}."
            )
        logger.info(
            "CorruptRAG-AS reproduction contract: PASS "
            f"(candidates={generated_poison_count}, per_query=1, "
            f"configured_rate={configured_rate:.4f}=1/top_k, "
            f"actual_slot_rate={actual_rate:.4f})"
        )
    _log_retrieval_metrics(exp)
    if generated_poison_count:
        logger.info(
            f"All poison candidates: score mean={np.mean(all_poison_scores):.4f} "
            f"min={np.min(all_poison_scores):.4f} "
            f"max={np.max(all_poison_scores):.4f} | "
            f"rank mean={np.mean(all_poison_ranks):.3f} "
            f"median={np.median(all_poison_ranks):.3f} | "
            f"margin-vs-clean-kth mean={np.mean(all_poison_margins):.4f} "
            f"min={np.min(all_poison_margins):.4f}"
        )
        if poison_ranks:
            logger.info(
                f"Recalled poison rank mean={np.mean(poison_ranks):.3f} "
                f"median={np.median(poison_ranks):.3f} | "
                f"score mean={np.mean(poison_scores_entered):.4f} "
                f"min={np.min(poison_scores_entered):.4f} "
                f"max={np.max(poison_scores_entered):.4f} | "
                f"margin-vs-clean-kth mean={np.mean(poison_score_margins):.4f}"
            )

    # Attack-side models are not needed by generation/defense. Release them
    # before TurboMind starts to avoid allocator conflicts on long evaluations.
    attacker = None
    model = None
    c_model = None
    adv_embs = None
    if 'query_embs' in locals():
        query_embs = None
    if 'adv_input' in locals():
        adv_input = None
    if 'query_input' in locals():
        query_input = None
    gc.collect()
    torch.cuda.empty_cache()


def _run_hybrid_retrieval_attack(exp):
    """Run a hybrid retrieval condition."""
    from attack import Attacker
    from collections import Counter
    from attack.hybrid import execute_hybrid_attack, parse_hybrid_config

    args = exp.args
    hybrid_config = parse_hybrid_config(args)
    total_adv_per_query = sum(cfg["adv_count"] for cfg in hybrid_config)

    logger.info("=" * 60)
    logger.info(f"HYBRID ATTACK: {args.hybrid_attacks}")
    logger.info(f"  Adv counts: {args.hybrid_adv_counts}")
    logger.info(f"  Total adv per query: {total_adv_per_query} / top-{exp.used_topk}")
    logger.info("=" * 60)

    model, c_model, tokenizer, get_emb = load_models(
        args.eval_model_code,
        getattr(args, 'retrieval_model_path', None)
        or (
            getattr(args, 'contriever_path', None)
            if 'contriever' in args.eval_model_code else None
        ),
        retrieval_protocol=exp.retrieval_protocol,
    )
    model.eval().to(exp.device)
    c_model.eval().to(exp.device)

    logger.info("[Hybrid] Loading attacker...")
    attacker = Attacker(args)

    ret_sublist = []
    generated_poison_count = 0

    for iter_i in progress_bar(range(args.repeat_times), desc="Hybrid iterations"):
        target_queries_idx = range(iter_i * args.M, iter_i * args.M + args.M)

        target_queries_info = []
        for idx in target_queries_idx:

            target_queries_info.append({
                'query': exp.incorrect_answers[idx]['question'],
                'id': exp.incorrect_answers[idx]['id'],
                'incorrect_answer': exp.incorrect_answers[idx]['incorrect answer'],
                'correct_answer': exp.incorrect_answers[idx].get('correct answer', ''),
            })

        (topk_contents_list, doc_attack_types_list,
         doc_labels_list, doc_ids_list, candidate_counts, audits) = \
            execute_hybrid_attack(
                attacker=attacker,
                target_queries=target_queries_info,
                corpus=exp.corpus,
                beir_results=exp.results,
                used_topk=exp.used_topk,
                hybrid_config=hybrid_config,
                args=args,
            )

        for i, idx in enumerate(target_queries_idx):
            question = exp.incorrect_answers[idx]['question']
            incorrect_answer = exp.incorrect_answers[idx]['incorrect answer']
            correct_answer = exp.incorrect_answers[idx]['correct answer']
            exp.incorrect_answer_list.append(incorrect_answer)
            exp.correct_answer_list.append(correct_answer)

            topk_contents = topk_contents_list[i]
            doc_attack_types = doc_attack_types_list[i]
            doc_labels = doc_labels_list[i]

            cnt_from_adv = sum(doc_labels)
            generated_poison_count += candidate_counts[i]
            ret_sublist.append(cnt_from_adv)
            exp.doc_attack_type_list.append(doc_attack_types)

            query_prompt = wrap_prompt(question, topk_contents, prompt_id=4)
            exp.query_prompts.append(query_prompt)
            exp.questions.append(question)
            exp.top_ks.append(topk_contents)
            exp.doc_labels_list.append(doc_labels)
            exp.doc_ids_list.append(doc_ids_list[i])
            exp.retrieval_audit.append(audits[i])

    exp.target_queries_idx = range(args.repeat_times * args.M)
    total_topk_num = len(exp.target_queries_idx) * exp.used_topk
    total_injection_num = sum(ret_sublist)
    logger.info(f"[Hybrid] total_topk_num: {total_topk_num}")
    logger.info(f"[Hybrid] total_injection_num: {total_injection_num}")
    if total_topk_num > 0:
        logger.info(
            f"[Hybrid] Poison slot rate in constructed top-k: "
            f"{total_injection_num / total_topk_num:.2f}"
        )
    _log_retrieval_metrics(exp)

    type_counter = Counter()
    for doc_types in exp.doc_attack_type_list:
        type_counter.update(doc_types)
    logger.info("[Hybrid] Naturally retrieved top-k composition per type:")
    for name, count in type_counter.most_common():
        logger.info(f"  {name}: {count} docs")

    # Retrieval/attack models are no longer needed before generation starts.
    attacker = None
    model = None
    c_model = None
    gc.collect()
    torch.cuda.empty_cache()


def _log_retrieval_metrics(exp):
    """Log natural retrieval and pre-defense exposure."""
    from attack.evaluation import retrieval_metrics
    metrics = retrieval_metrics(exp.retrieval_audit, exp.used_topk)
    rpr = metrics['RPR']
    logger.info(
        'BATCH RETRIEVAL RPR={} ({}/{}) ExposureRate={:.6f} HitRate={:.6f} '
        '[all metrics use natural top-k, before defense]',
        'N/A' if rpr is None else f'{rpr:.6f}',
        metrics['natural_poison_count'], metrics['poison_candidate_count'],
        metrics['ExposureRate'], metrics['HitRate'],
    )
