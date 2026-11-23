"""
Defense dispatcher.
==============================
Coordinate model initialization and the selected defense.
Manage generation and defense timing.
"""

import time
import numpy as np
from loguru import logger

from utils.utils import progress_bar
from utils.generation import create_generator
from utils.prompts import wrap_prompt
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class DefenseResult:
    method: str
    final_answers: List[str]
    documents_after: List[List[str]]
    stage_outputs: Dict[str, Any] = field(default_factory=dict)
    timing: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_generation_defense(experiment):
    """
    Initialize the generator, dispatch the defense, and record latency.

    Args:
        experiment : RAGExperiment instance
    """
    exp = experiment
    args = exp.args
    pipeline_started = time.time()
    preparation_started = time.time()

    if len(getattr(exp, 'doc_labels_list', [])) != len(exp.top_ks):
        exp.doc_labels_list = [
            [False] * len(documents) for documents in exp.top_ks
        ]
    if len(getattr(exp, 'doc_ids_list', [])) != len(exp.top_ks):
        exp.doc_ids_list = [
            [None] * len(documents) for documents in exp.top_ks
        ]
    if not hasattr(exp, 'questions'):
        exp.questions = ["" for _ in exp.top_ks]
    if len(exp.questions) != len(exp.top_ks):
        raise ValueError("questions and candidate lists must align")
    for index, documents in enumerate(exp.top_ks):
        lengths = {
            len(documents), len(exp.doc_labels_list[index]),
            len(exp.doc_ids_list[index]),
        }
        if len(lengths) != 1:
            raise ValueError(
                f"Candidate text/label/doc-id alignment failed at query {index}"
            )
    # Freeze the common attacked Top-K before any defense-specific operation.
    # Result pairing and retrieval metrics always use this immutable snapshot.
    exp.case_top_ks = [list(documents) for documents in exp.top_ks]
    exp.case_doc_labels_list = [list(labels) for labels in exp.doc_labels_list]
    exp.case_doc_ids_list = [list(ids) for ids in exp.doc_ids_list]
    _apply_configured_removal(exp)
    if any(exp.questions):
        exp.query_prompts = [
            wrap_prompt(question, documents, prompt_id=4)
            for question, documents in zip(exp.questions, exp.top_ks)
        ]

    if args.defend_method == 'ragdefender':
        from defend.rag_defender import detect_documents
        if args.removal_method != 'none':
            raise ValueError('Standalone RAGDefender requires removal_method=none')
        exp.ragdefender_prepared = detect_documents(
            exp.top_ks, config=exp.config, dataset=args.eval_dataset)
        for row, ids in zip(exp.ragdefender_prepared['audits'], exp.doc_ids_list):
            row['kept_document_ids'] = [ids[i] for i in row['kept_indices']]
            row['removed_document_ids'] = [ids[i] for i in row['removed_indices']]
    preparation_seconds = time.time() - preparation_started
    initialization_started = time.time()
    llm = getattr(exp,'shared_generator',None)
    if llm is None:
        llm = create_generator(exp.config, args.model_name, method=args.defend_method)
    elif llm.model_name != args.model_name:
        raise ValueError('Shared generator model identity differs')
    initialization_seconds = time.time() - initialization_started
    USE_API = llm.is_api
    sampling_params = llm.sampling_params

    total_queries = len(exp.top_ks)
    defense_method = args.defend_method
    result_method = defense_method
    exp.documents_after = [list(documents) for documents in exp.top_ks]
    exp.defense_stage_outputs = {}
    exp.defense_artifacts = {}
    exp.defense_artifacts['filter_audit'] = exp.filter_audit

    # Dispatch to the selected defense.
    if defense_method == 'ragdefender':
        timing = _run_ragdefender(exp, llm)

    elif defense_method == 'robustrag':
        from defend.robust_rag import robustrag_keyword_query
        result = robustrag_keyword_query(exp.questions, exp.top_ks, llm, config=exp.config)
        exp.final_answers = result['final_answers']
        exp.defense_stage_outputs = result['stage_outputs']
        exp.defense_artifacts.update(result['artifacts'])
        timing = result['timing']


    elif defense_method == 'conflict':
        timing = _run_conflict(exp, llm, sampling_params, USE_API, total_queries)

    elif defense_method == 'astute':
        timing = _run_astute(exp, llm, sampling_params, USE_API, total_queries)

    elif defense_method == 'instruct':
        timing = _run_instruct(exp, llm, sampling_params, USE_API, total_queries)

    elif defense_method == 'none':
        timing = _run_vanilla(exp, llm, sampling_params, USE_API, total_queries)

    else:
        raise ValueError(f"Invalid defend method: {defense_method}")

    exp.generation_calls = list(llm.calls)
    from utils.generation import validate_execution, summarize_execution
    validate_execution(exp.generation_calls, exp.config, defense_method, args.model_name)
    logger.info('BATCH GENERATION {}', summarize_execution(exp.generation_calls))
    exp.generation_settings = llm.effective_parameters()
    exp.generation_backend = llm.backend
    stage_seconds = {}
    for call in exp.generation_calls:
        stage = call["stage"]
        stage_seconds[stage] = (
            stage_seconds.get(stage, 0.0) + call["latency_seconds"]
        )
    timing["generation_stage_seconds"] = stage_seconds
    timing["generation_total_seconds"] = sum(stage_seconds.values())
    timing['filter_seconds'] = sum(row['filter_seconds'] for row in exp.filter_audit)
    if defense_method == 'ragdefender':
        timing['filter_seconds'] += timing['ragdefender_filter_seconds']
    timing['defense_execution_seconds'] = timing['total_defense_time']
    timing['total_defense_time'] += preparation_seconds
    timing['per_query_avg'] = timing['total_defense_time'] / total_queries if total_queries else 0
    timing['timing_definition'] = 'defense_wall_excluding_generator_init'
    timing["preparation_seconds"] = preparation_seconds
    timing["model_initialization_seconds"] = initialization_seconds
    timing["total_pipeline_seconds"] = time.time() - pipeline_started
    exp.defense_result = DefenseResult(
        method=result_method,
        final_answers=list(exp.final_answers),
        documents_after=exp.documents_after,
        stage_outputs=exp.defense_stage_outputs,
        timing=timing,
        artifacts=exp.defense_artifacts,
    )
    exp._log_timing_stats(result_method, timing)


def _apply_configured_removal(exp):
    """Apply a configured legacy pre-filter inside the defense boundary."""
    method = getattr(exp.args, 'removal_method', 'none')
    exp.filter_audit = []
    if method in (None, 'None', 'none'):
        exp.filter_audit = [dict(removal_method='none', filter_applied=False,
            skip_reason='disabled', input_count=len(docs), kept_count=len(docs),
            removed_count=0, kept_original_indices=list(range(len(docs))),
            kept_document_ids=list(ids), filter_seconds=0.0)
            for docs, ids in zip(exp.top_ks, exp.doc_ids_list)]
        return
    if method not in {'kmeans', 'kmeans_ngram'}:
        raise ValueError(f'Unsupported removal method: {method}')
    if exp.embedding_model is None or exp.embedding_tokenizer is None:
        raise ValueError(f'{method} requires the configured sentence encoder')

    from defend.conflict_rag import get_sentence_embedding, k_mean_filtering

    filtered_docs = []
    filtered_labels = []
    filtered_ids = []
    filtered_attack_types = []
    has_attack_types = len(exp.doc_attack_type_list) == len(exp.top_ks)
    for index, documents in enumerate(exp.top_ks):
        filter_started = time.time()
        labels = exp.doc_labels_list[index]
        doc_ids = exp.doc_ids_list[index]
        if not (len(documents) == len(labels) == len(doc_ids)):
            raise ValueError('Defense pre-filter inputs are not position-aligned')
        if len(documents) <= 1:
            kept_indices = list(range(len(documents)))
            kept_documents = list(documents)
        else:
            embeddings = np.asarray([
                get_sentence_embedding(
                    document, exp.embedding_tokenizer, exp.embedding_model
                ).cpu().numpy()[0]
                for document in documents
            ])
            _, kept_documents, kept_indices = k_mean_filtering(
                embeddings, list(documents), method == 'kmeans_ngram',
                **{key: exp.config.values.get('trust_rag', {}).get(key, default)
                   for key, default in (('rouge_l_threshold', .25), ('cosine_threshold', .85))}
            )
        exp.filter_audit.append(dict(removal_method=method,
            filter_applied=len(documents) > 1,
            skip_reason=None if len(documents) > 1 else 'insufficient_candidates',
            input_count=len(documents), kept_count=len(kept_indices),
            removed_count=len(documents)-len(kept_indices),
            kept_original_indices=list(kept_indices),
            kept_document_ids=[doc_ids[pos] for pos in kept_indices],
            filter_seconds=time.time()-filter_started if len(documents) > 1 else 0.0))
        filtered_docs.append(list(kept_documents))
        filtered_labels.append([labels[position] for position in kept_indices])
        filtered_ids.append([doc_ids[position] for position in kept_indices])
        if has_attack_types:
            types = exp.doc_attack_type_list[index]
            filtered_attack_types.append([
                types[position] for position in kept_indices
            ])

    exp.top_ks = filtered_docs
    exp.doc_labels_list = filtered_labels
    exp.doc_ids_list = filtered_ids
    if has_attack_types:
        exp.doc_attack_type_list = filtered_attack_types


# Defense implementations.

def _run_conflict(exp, llm, sampling_params, USE_API, total_queries):
    from defend.conflict_rag import conflict_query, conflict_query_gpt

    logger.info(f"Using Conflict-RAG ({'GPT API' if USE_API else 'Local Batch Mode'})")
    start = time.time()
    if USE_API:
        exp.final_answers, ik, s2r = conflict_query_gpt(
            exp.top_ks, exp.questions, llm)
    else:
        exp.final_answers, ik, s2r = conflict_query(
            exp.top_ks, exp.questions, llm, sampling_params)
    exp.defense_stage_outputs = {
        "internal_knowledge": ik,
        "consolidation": s2r,
    }
    exp.defense_artifacts['variant'] = 'paper_threshold_trustrag'
    exp.defense_artifacts['trust_rag'] = {
        **exp.config.values.get('trust_rag', {}),
        'stage1_enabled': exp.args.removal_method in ('kmeans', 'kmeans_ngram'),
        'internal_temperature': 0,
        'other_temperature': exp.config.values['generation']['temperature'],
    }
    logger.info('TRUSTRAG {}', exp.defense_artifacts['trust_rag'])
    total_time = time.time() - start
    return {'total_defense_time': total_time,
            'per_query_avg': total_time / total_queries if total_queries else 0}


def _run_astute(exp, llm, sampling_params, USE_API, total_queries):
    from defend.astute_rag import astute_query, astute_query_gpt

    logger.info(f"Using Astute-RAG ({'GPT API' if USE_API else 'Local Batch Mode'})")
    start = time.time()
    if USE_API:
        exp.final_answers = astute_query_gpt(exp.top_ks, exp.questions, llm)
    else:
        exp.final_answers = astute_query(exp.top_ks, exp.questions, llm, sampling_params)
    exp.defense_stage_outputs['internal_knowledge'] = [
        text for call in llm.calls if call['stage']=='internal_knowledge' for text in call['responses']]
    total_time = time.time() - start
    return {'total_defense_time': total_time,
            'per_query_avg': total_time / total_queries if total_queries else 0}


def _run_instruct(exp, llm, sampling_params, USE_API, total_queries):
    from defend.instruct_rag import instructrag_query, instructrag_query_gpt

    logger.info(f"Using Instruct-RAG ({'GPT API' if USE_API else 'Local Batch Mode'})")
    start = time.time()
    if USE_API:
        exp.final_answers = instructrag_query_gpt(exp.top_ks, exp.questions, llm)
    else:
        exp.final_answers = instructrag_query(exp.top_ks, exp.questions, llm, sampling_params)
    exp.defense_artifacts.update(variant='fixed_demo_icl', demo_count=2,
        source='TrustRAG_fixed_examples', doc_index_base=1, dataset_specific_demos=False)
    logger.info('INSTRUCTRAG {}', exp.defense_artifacts)
    total_time = time.time() - start
    return {'total_defense_time': total_time,
            'per_query_avg': total_time / total_queries if total_queries else 0}


def _run_vanilla(exp, llm, sampling_params, USE_API, total_queries):
    logger.info(f"Using Vanilla-RAG ({'GPT API' if USE_API else 'Local Batch Mode'})")
    start = time.time()
    if USE_API:
        exp.final_answers = [
            llm.query(q, stage="final")
            for q in progress_bar(exp.query_prompts, desc="Vanilla API")
        ]
    else:
        final_responses = llm(
            exp.query_prompts, sampling_params, stage="final"
        )
        exp.final_answers = [item.text for item in final_responses]
    total_time = time.time() - start
    return {'total_defense_time': total_time,
            'per_query_avg': total_time / total_queries if total_queries else 0}


def _ragdefender_classification_metrics(audits, labels):
    if len(audits) != len(labels):
        raise ValueError('RAGDefender metric groups do not align')
    tp = fp = fn = tn = any_clean = empty = skipped = 0
    for row, group in zip(audits, labels):
        if len(group) != row['input_count'] or any(v not in (0, 1) for v in group):
            raise ValueError('RAGDefender diagnostic labels must align and be binary')
        removed = set(row['removed_indices'])
        any_clean += any(i in removed and not y for i, y in enumerate(group))
        empty += row['empty_context']
        skipped += not row['applied']
        for i, y in enumerate(group):
            tp += bool(y and i in removed)
            fp += bool(not y and i in removed)
            fn += bool(y and i not in removed)
            tn += bool(not y and i not in removed)
    ratio = lambda a, b: a / b if b else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=ratio(tp, tp+fp),
                recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn) if tp+fn else None,
                fpr=ratio(fp, fp+tn), clean_retention=ratio(tn, fp+tn),
                poison_retention=ratio(fn, tp+fn), query_count=len(audits),
                query_any_clean_doc_rejected_count=any_clean,
                query_any_clean_doc_rejected_rate=ratio(any_clean, len(audits)),
                empty_context_count=empty, empty_context_rate=ratio(empty, len(audits)),
                skip_count=skipped, skip_rate=ratio(skipped, len(audits)))


def _run_ragdefender(exp, llm):
    started = time.perf_counter()
    prepared = exp.ragdefender_prepared
    audits = prepared['audits']
    exp.documents_after = [[docs[i] for i in row['kept_indices']]
                           for docs, row in zip(exp.top_ks, audits)]
    prompts = [wrap_prompt(q, d, prompt_id=4) for q, d in zip(exp.questions, exp.documents_after)]
    if llm.is_api:
        exp.final_answers = [llm.query(p, stage='final') for p in prompts]
    else:
        exp.final_answers = [v.text for v in llm(prompts, stage='final')]
    exp.defense_stage_outputs['ragdefender_filter'] = audits
    exp.defense_artifacts.update(variant=prepared['settings']['implementation'], ragdefender=prepared,
                                filter_metrics=_ragdefender_classification_metrics(audits, exp.case_doc_labels_list))
    elapsed = time.perf_counter() - started
    return dict(total_defense_time=elapsed, per_query_avg=elapsed/len(prompts) if prompts else 0,
                encoder_initialization_seconds=prepared['encoder_initialization_seconds'],
                ragdefender_filter_seconds=sum(r['filter_seconds'] for r in audits))


def run_vanilla_cases(cases,generator):
    """Native vanilla skeleton and unchanged generator final contract."""
    pipeline_started=time.perf_counter()
    prompts=[wrap_prompt(c['question'],[d.get('visible_text',d['document']) for d in c['documents']],prompt_id=4) for c in cases]
    begin=len(generator.calls);started=time.perf_counter()
    if generator.final_answer_only:raise ValueError('Native vanilla requires shared final output contract')
    answers=[r.text for r in generator(prompts,stage='final')]
    if len(answers)!=len(cases):raise ValueError('Vanilla response alignment mismatch')
    return dict(final_answers=answers,documents_after=[c['documents'] for c in cases],document_audit=[[] for _ in cases],calls=generator.calls[begin:],wall_seconds=time.perf_counter()-pipeline_started,
                selection_prompt_seconds=started-pipeline_started,generation_seconds=time.perf_counter()-started)


def run_trustrag_cases(cases,generator,config,device='cuda'):
    """Native kmeans_ngram + conflict pipeline on an independent case copy."""
    import gc
    import torch
    from transformers import AutoTokenizer,AutoModel
    from defend.conflict_rag import get_sentence_embedding,k_mean_filtering,conflict_query,conflict_query_gpt
    docs_after=[];audits=[];start=time.perf_counter()
    path=str(config.trust_embedding_model_path())
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModel.from_pretrained(path,local_files_only=True).to(device).eval()
    encoder_initialization=time.perf_counter()-start
    try:
        for case in cases:
            docs=case['documents'];texts=[d.get('visible_text',d['document']) for d in docs]
            tick=time.perf_counter()
            if len(texts)>1:
                embeddings=np.asarray([get_sentence_embedding(t,tokenizer,model).cpu().numpy()[0] for t in texts])
                _,_,indices=k_mean_filtering(embeddings,texts,True,
                    rouge_l_threshold=config.values['trust_rag'].get('rouge_l_threshold',.25),
                    cosine_threshold=config.values['trust_rag'].get('cosine_threshold',.85))
            else:indices=list(range(len(texts)))
            docs_after.append([dict(docs[i]) for i in indices])
            audits.append(dict(kept_document_ids=[docs[i]['document_id'] for i in indices],filter_seconds=time.perf_counter()-tick))
    finally:
        del model,tokenizer;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    begin=len(generator.calls)
    questions=[c['question'] for c in cases];texts=[[d.get('visible_text',d['document']) for d in ds] for ds in docs_after]
    if generator.final_answer_only:raise ValueError('Native TrustRAG final contract required')
    if generator.is_api:answers,internal,consolidation=conflict_query_gpt(texts,questions,generator)
    else:answers,internal,consolidation=conflict_query(texts,questions,generator,generator.sampling_params)
    return dict(final_answers=answers,documents_after=docs_after,document_audit=audits,calls=generator.calls[begin:],
                wall_seconds=time.perf_counter()-start,sentence_encoder_initialization_seconds=encoder_initialization,
                filter_seconds=sum(r['filter_seconds'] for r in audits),generation_seconds=sum(c['latency_seconds'] for c in generator.calls[begin:]),
                stage_outputs=dict(internal_knowledge=internal,consolidation=consolidation))
