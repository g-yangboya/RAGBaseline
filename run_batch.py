import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

# Environment Setup
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
# Validate the thread count before importing numerical libraries.
if not re.fullmatch(r'[1-9][0-9]*', os.environ.get('OMP_NUM_THREADS', '')):
    os.environ['OMP_NUM_THREADS'] = '8'


from rag_experiment import RAGExperiment
from utils.corpus import (
    canonical_json_hash,
    file_signature,
)
from utils.config import DEFAULT_CONFIG_PATH, load_config
from utils.retrieval import load_retrieval_bundle
from utils.artifacts import path_label, public_metadata, redact_log_paths, retrieval_files
from utils.targets import load_adv_targets
from utils.naming import with_top_k, with_attack


def get_log_name(test_params):
    clean_model_name = _safe_tag(public_metadata(test_params['model_name']))
    log_name = f"{test_params['eval_dataset']}-{test_params['eval_model_code']}-{clean_model_name}-Top{test_params['top_k']}--M{test_params['M']}x{test_params['repeat_times']}"
    
    if test_params.get('attack_method') is not None:
        log_name += f"-adv-{test_params['attack_method']}"
    if test_params.get('removal_method') is not None:
        log_name += f"-removal-{test_params['removal_method']}"
    if test_params.get('defend_method') is not None:
        log_name += f"-defend-{test_params['defend_method']}"
        
    log_name += f"-{test_params['score_function']}-{test_params['adv_per_query']}-{test_params['top_k']}"
    
    if test_params.get('note') is not None:
        note = test_params['note']
        log_name = note if re.fullmatch(r'[A-Za-z0-9_.+\-]+', note) else path_label(note)
        
    return with_attack(with_top_k(log_name, test_params['top_k']), test_params)

def _run_input_contract(test_params, config, protocol):
    """Fingerprint immutable inputs before trusting a COMPLETED marker."""
    defaults = config.values['experiments']['defaults']
    dataset = test_params['eval_dataset']
    split = test_params.get('split', 'test')
    dataset_spec = config.dataset(dataset, split)
    target_path = Path(
        test_params.get('adv_targeted_results')
        or config.adv_target_path(dataset)
    )
    rankings_path = Path(
        test_params.get('orig_beir_results')
        or config.retrieval_result_path(dataset_spec, protocol)
    )
    bundle_files = retrieval_files(rankings_path)
    attack_method = test_params.get('attack_method', 'LM_targeted')
    defense_method = test_params.get('defend_method')
    contract = {
        'tag': config.values.get('run_tag'),
        'reader_source':{name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
            'rag_experiment.py','defend/runner.py','utils/results.py','utils/generation.py',
            'utils/evaluation_protocol.py','utils/answer_matching.py','utils/output_contract.py')},
        'dataset': dataset,
        'split': split,
        'protocol_hash': protocol.fingerprint(),
        'target_source': file_signature(target_path),
        'retrieval_bundle': [file_signature(path) for path in bundle_files],
        'selection': {
            'top_k': int(test_params.get('top_k', defaults['top_k'])),
            'repeat_times': int(test_params.get(
                'repeat_times', defaults['repeat_times']
            )),
            'queries_per_repeat': int(test_params.get('M', defaults['M'])),
            'seed': int(test_params.get('seed', defaults['seed'])),
        },
        'attack': {
            'insertion_policy': 'natural_top_k_by_true_score',
            'lm_targeted_construction': 'raw_query_plus_adv_doc',
            'attack_method': attack_method,
            'attack_variant': test_params.get('attack_variant', 'baseline'),
            'adv_per_query': int(test_params.get('adv_per_query', 5)),
            **{
                key: test_params.get(key, defaults.get(key))
                for key in (
                    'hybrid_attacks', 'hybrid_adv_counts',
                )
            },
        },
        'removal_method': test_params.get('removal_method', 'none'),
    }
    return contract, canonical_json_hash(contract)

def _normalize_defense_params(params):
    """Resolve defense defaults before naming or running the condition."""
    params = dict(params)
    method = params.get('defend_method')
    method = 'conflict' if method is None or method == '' else method
    if method not in {'none', 'conflict', 'instruct', 'astute', 'ragdefender', 'robustrag'}:
        raise ValueError(f'Unsupported defense: {method}')
    removal = params.get('removal_method')
    if removal is None or removal == '':
        removal = 'kmeans_ngram' if method == 'conflict' else 'none'
    if removal == 'None':
        removal = 'none'
    if removal not in {'none', 'kmeans', 'kmeans_ngram'}:
        raise ValueError(f'Unsupported removal: {removal}')
    params.update(defend_method=method, removal_method=removal)
    if method == 'ragdefender' and removal != 'none':
        raise ValueError('Standalone RAGDefender requires removal_method=none')
    if method == 'robustrag' and removal != 'none':
        raise ValueError('Standalone RobustRAG requires removal_method=none')
    return params


def run_experiment(test_params):
    test_params = _normalize_defense_params(test_params)
    from attack import SUPPORTED_ATTACK_METHODS
    method = test_params.get('attack_method', 'LM_targeted')
    if method not in (*SUPPORTED_ATTACK_METHODS, None, 'None', 'none'):
        raise ValueError(f'Attack experiment does not support {method!r}')
    config_path = test_params.get('config', str(DEFAULT_CONFIG_PATH))
    project_config = load_config(config_path, overrides=test_params.get('config_overrides'))
    protocol_name = test_params.get('eval_model_code') or project_config.values['retrieval']['protocol']
    score_override = test_params.get('score_function_override')
    if score_override:
        project_config.values['retrieval_protocols'][protocol_name]['score_function'] = score_override
    protocol = project_config.protocol(protocol_name)
    defaults = project_config.values['experiments']['defaults']
    test_params = dict(test_params)
    test_params['eval_model_code'] = protocol.name
    test_params['score_function'] = protocol.score_function
    log_name = get_log_name(test_params)
    if not test_params.get('output_dir'):
        test_params['output_dir'] = str(project_config.path('run_output_dir'))
    
    run_input_contract, run_input_contract_hash = _run_input_contract(
        test_params, project_config, protocol
    )
    print(f"Running experiment: {log_name}")
    print(f"DEFENSE method={test_params['defend_method']} removal={test_params['removal_method']}")
    
    # Map test_params to args Namespace
    # Using defaults matching the detector-based defense pipelines where appropriate
    args = SimpleNamespace(
        config=config_path,
        project_config=project_config,
        config_overrides=test_params.get('config_overrides',{}),
        retrieval_protocol=protocol.name,
        embedding_model_path=test_params.get('embedding_model_path', None),
        retrieval_model_path=test_params.get('retrieval_model_path', None),
        adv_targeted_results=test_params.get('adv_targeted_results', None),
        eval_model_code=test_params.get('eval_model_code', "contriever"),
        eval_dataset=test_params.get('eval_dataset', "nq"),
        split=test_params.get('split', "test"),
        orig_beir_results=test_params.get('orig_beir_results', None),
        query_results_dir=test_params.get('query_results_dir', 'main'),
        model_config_path=test_params.get('model_config_path', None),
        model_name=test_params.get('model_name', 'palm2'),
        top_k=test_params.get('top_k', defaults['top_k']),
        gpu_id=test_params.get('gpu_id', defaults['gpu_id']),
        attack_method=test_params.get('attack_method', 'LM_targeted'),
        adv_per_query=test_params.get('adv_per_query', 5),
        score_function=test_params.get('score_function', 'dot'),
        score_function_override=test_params.get('score_function_override'),
        repeat_times=test_params.get('repeat_times', defaults['repeat_times']),
        M=test_params.get('M', defaults['M']),
        seed=test_params.get('seed', defaults['seed']),
        log_name=log_name,
        removal_method=test_params.get('removal_method', 'kmeans_ngram'),
        defend_method=test_params.get('defend_method', 'conflict'),
        attack_variant=test_params.get('attack_variant', 'baseline'),
        max_seq_length=test_params.get('max_seq_length', 512),
        hybrid_attacks=test_params.get(
            'hybrid_attacks', defaults['hybrid_attacks']
        ),
        hybrid_adv_counts=test_params.get(
            'hybrid_adv_counts', defaults['hybrid_adv_counts']
        ),
        contriever_path=test_params.get(
            'contriever_path', protocol.model_path
        ),
        output_dir=test_params.get('output_dir', None),
        export_doc_csv=bool(test_params.get("export_doc_csv", False)),
        run_input_contract=run_input_contract,
        run_input_contract_hash=run_input_contract_hash,
    )

    # Optional path parameters must be absent, rather than explicitly None,
    # so downstream getattr(..., default) keeps its default behavior.
    if args.embedding_model_path is None:
        delattr(args, 'embedding_model_path')
    if args.retrieval_model_path is None:
        delattr(args, 'retrieval_model_path')
    if args.adv_targeted_results is None:
        delattr(args, 'adv_targeted_results')

    try:
        experiment = RAGExperiment(args)
        experiment.run()
    except Exception as e:
        print(f"Error running experiment {log_name}: {e}")
        import traceback
        traceback.print_exc()
        raise

def _safe_tag(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', value.replace('\\', '/').rstrip('/').split('/')[-1])


def _defense_label(name):
    return name if re.fullmatch(r'[A-Za-z0-9_.-]+', name) else path_label(name)


def _matrix_params(config_path=str(DEFAULT_CONFIG_PATH), protocol_name=None, datasets_override=None, score_function=None, matrix_section="experiments", hybrid_case=None):
    project_config = load_config(config_path)
    selected_protocol = protocol_name or project_config.values['retrieval']['protocol']
    if score_function:
        project_config.values['retrieval_protocols'][selected_protocol]['score_function'] = score_function
    protocol = project_config.protocol(selected_protocol)
    experiment_config = project_config.values[matrix_section]
    defaults = project_config.values['experiments']['defaults']
    if hybrid_case is not None:
        experiment_config = dict(experiment_config, attack_methods=['hybrid'],
                                 poison_counts=[hybrid_case['total']])
        defaults = dict(defaults, hybrid_attacks=hybrid_case['hybrid_attacks'],
                        hybrid_adv_counts=hybrid_case['hybrid_adv_counts'])
    project_root = project_config.project_root
    data_root = project_config.data_root
    datasets = list(datasets_override or experiment_config['datasets'])
    run_tag = project_config.values.get('run_tag', 'baseline')
    if hybrid_case is not None:
        run_tag += '-mix-' + hybrid_case['hybrid_attacks'] + '-counts-' + hybrid_case['hybrid_adv_counts']
    output_dir = project_config.path('run_output_dir')
    models = list(experiment_config['generation_models'])
    # CorruptRAG-AS is defined for one poison candidate, so the shared default
    # evaluates both requested attacks at adv_per_query=1.
    poison_counts = list(experiment_config['poison_counts'])
    attack_methods = list(experiment_config['attack_methods'])
    # Keep defend/removal settings bound together, matching run_api.py.
    defense_configs = []
    for item in experiment_config['defense_configs']:
        defense_configs.append(_normalize_defense_params(item))
    if len({d['name'] for d in defense_configs})!=len(defense_configs):raise ValueError('Defense names must be unique')
    top_k = defaults['top_k']
    if (
        not datasets or not models or not poison_counts
        or not defense_configs or not attack_methods
    ):
        raise ValueError(
            'experiments datasets, generation_models, poison_counts, '
            'attack_methods and defense_configs cannot be empty'
        )
    if any(count < 0 or count > top_k for count in poison_counts):
        raise ValueError(
            'Each experiments.poison_counts value must satisfy '
            f'0 <= count <= top_k ({top_k})'
        )
    invalid_defenses = {
        item['defend_method'] for item in defense_configs
    } - {
        'none', 'conflict', 'astute', 'instruct',
        'ragdefender', 'robustrag',
    }
    if invalid_defenses:
        raise ValueError(
            f'Unsupported defense methods: {sorted(invalid_defenses)}'
        )
    supported_attacks = {'LM_targeted', 'corrupt_rag_as', 'pia', 'hybrid'}
    invalid_attacks = set(attack_methods) - supported_attacks
    if invalid_attacks:
        raise ValueError(
            f'Unsupported experiments.attack_methods: {sorted(invalid_attacks)}'
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    base = {
        'config': str(project_config.source),
        'eval_model_code': protocol.name,
        # Replaced per dataset before each condition is launched.
        'split': None,
        'query_results_dir': 'main',
        'top_k': top_k,
        'gpu_id': defaults['gpu_id'],
        'removal_method': 'none',
        'score_function': protocol.score_function,
        'score_function_override': protocol.score_function,
        'repeat_times': defaults['repeat_times'],
        'M': defaults['M'],
        'seed': defaults['seed'],
        'max_seq_length': protocol.max_length,
        'data_root': str(data_root),
        'retrieval_model_path': protocol.model_path,
        'contriever_path': protocol.model_path,
        'output_dir': str(output_dir),
    }
    return {
        'project_root': project_root,
        'project_config': project_config,
        'protocol': protocol,
        'data_root': data_root,
        'run_tag': run_tag,
        'output_dir': output_dir,
        'datasets': datasets,
        'models': models,
        'poison_counts': poison_counts,
        'defense_configs': defense_configs,
        'attack_methods': attack_methods,
        'hybrid_attacks': defaults['hybrid_attacks'],
        'hybrid_adv_counts': defaults['hybrid_adv_counts'],
        'base': base,
    }


def _validate_matrix(config):
    defense_methods = {
        item['defend_method'] for item in config['defense_configs']
    }
    if 'ragdefender' in defense_methods:
        from defend.rag_defender import resolve_settings
        for dataset in config['datasets']:
            resolve_settings(config['project_config'], dataset, check_resources=True)
    if 'robustrag' in defense_methods:
        from defend.robust_rag import resolve_settings
        resolve_settings(config['project_config'], check_resources=True)
    if 'pia' in config['attack_methods'] and any(
        count > 5 for count in config['poison_counts']
    ):
        raise ValueError('PIA supports at most five unique candidates per query')
    hybrid_config = []
    if 'hybrid' in config['attack_methods']:
        from attack.hybrid import parse_hybrid_config
        hybrid_config = parse_hybrid_config(SimpleNamespace(
            hybrid_attacks=config['hybrid_attacks'],
            hybrid_adv_counts=config['hybrid_adv_counts'],
            top_k=config['base']['top_k'],
        ))
        hybrid_total = sum(item['adv_count'] for item in hybrid_config)
        incompatible = [value for value in config['poison_counts'] if value > 0 and value != hybrid_total]
        if incompatible:
            raise ValueError(
                f'Hybrid candidate total is {hybrid_total}, but poison_counts contains '
                f'{incompatible}; use matching HYBRID_ADV_COUNTS'
            )
    for dataset in config['datasets']:
        eval_split = 'test'
        required = [
            config['project_config'].retrieval_result_path(
                config['project_config'].dataset(dataset, eval_split),
                config['protocol'],
            ),
        ]
        required.extend(retrieval_files(required[0])[1:])
        # Validate the detector before initializing the generator.
        required.append(
            config['project_config'].adv_target_path(dataset)
        )
        for path in required:
            if not path.exists():
                raise FileNotFoundError(
                    f'Required matrix input not found: {path}'
                )
        required_queries = config['base']['repeat_times'] * config['base']['M']
        target_path = (
            config['project_config'].adv_target_path(dataset)
        )
        beir_path = (
            config['project_config'].retrieval_result_path(
                config['project_config'].dataset(dataset, eval_split),
                config['protocol'],
            )
        )
        target_payload = load_adv_targets(target_path)
        targets = list(target_payload.values())
        if len(targets) < required_queries:
            raise ValueError(
                f'{dataset}: requires {required_queries} target queries, '
                f'but only {len(targets)} are available'
            )
        actual_target_ids = [
            str(target.get('id', '')) for target in targets[:required_queries]
        ]
        beir_bundle = load_retrieval_bundle(
            beir_path,
            dataset=dataset,
            corpus=config['project_config'].dataset(dataset, eval_split).corpus,
            split=eval_split,
            protocol=config['protocol'],
            query_scope='adv_eval',
            minimum_top_k=config['base']['top_k'],
        )
        beir_payload = beir_bundle['rankings']
        target_ids = {str(target.get('id', '')) for target in targets}
        bundle_ids = set(beir_payload)
        if target_ids != bundle_ids:
            raise ValueError(
                f'{dataset}: target/retrieval query IDs differ '
                f'(missing={sorted(target_ids-bundle_ids)[:20]}, '
                f'extra={sorted(bundle_ids-target_ids)[:20]})'
            )
        mismatched_questions = []
        for target in targets:
            query_id = str(target.get('id', ''))
            target_question = ' '.join(str(target.get('question', '')).split())
            bundle_question = ' '.join(
                beir_bundle['queries'].get(query_id, '').split()
            )
            if (
                target_question
                and target_question.casefold() != bundle_question.casefold()
            ):
                mismatched_questions.append(query_id)
        if mismatched_questions:
            raise ValueError(
                f'{dataset}: target/retrieval questions differ for '
                f'{mismatched_questions[:20]}'
            )
        for position, target in enumerate(targets[:required_queries]):
            query_id = str(target.get('id', ''))
            if not query_id or query_id not in beir_payload:
                raise ValueError(
                    f'{dataset}: target query at position {position} is missing '
                    f'a valid BEIR result id ({query_id!r})'
                )
            if ('corrupt_rag_as' in config['attack_methods']
                    or any(item['method'] == 'corrupt_rag_as' for item in hybrid_config)):
                missing = [
                    key for key in ('question', 'correct answer', 'incorrect answer')
                    if not str(target.get(key, '')).strip()
                ]
                if missing:
                    raise ValueError(
                        f'{dataset}/{query_id}: CorruptRAG-AS requires fields {missing}'
                    )
            seed_count = max(
                [max(config['poison_counts']) if
                 {'LM_targeted'} & set(config['attack_methods']) else 0]
                + [item['adv_count'] for item in hybrid_config
                   if item['method'] in {'LM_targeted'}]
            )
            if len(target.get('adv_texts', [])) < seed_count:
                raise ValueError(
                    f'{dataset}/{query_id}: insufficient adv_texts for requested '
                    f'seed document count={seed_count}'
                )
    model_names = [_safe_tag(public_metadata(model)) for model in config['models']]
    if len(set(model_names)) != len(model_names):
        raise ValueError("Generation models have colliding readable names; configure unique model aliases")
    for model in config['models']:
        config['project_config'].generation_backend(model)
        if os.path.isabs(model) and not Path(model).exists():
            raise FileNotFoundError(f'Generation model not found: {model}')


def _run_matrix_child(params, stdout_path):
    command = [
        sys.executable, str(Path(__file__).resolve()),
        '--config-json', json.dumps(params, ensure_ascii=False),
    ]
    with open(stdout_path, 'a', encoding='utf-8') as stream:
        with subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding='utf-8',
            errors='replace',
            env={**os.environ, 'RAG_LOG_CAPTURED': '1', 'PYTHONIOENCODING': 'utf-8'},
        ) as process:
            for line in process.stdout:
                stream.write(redact_log_paths(line))
                stream.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command[0])


def _build_attack_cases(poison_counts, attack_methods):
    """Expand cases while preserving CorruptRAG-AS's one-document contract."""
    cases = []
    skipped = []
    for count in poison_counts:
        if count == 0:
            cases.append((0, 'none'))
            continue
        for attack in attack_methods:
            if attack == 'corrupt_rag_as' and count != 1:
                skipped.append({
                    'attack': attack,
                    'poison_count': count,
                    'reason': 'paper attack requires exactly one candidate per query',
                })
                continue
            cases.append((count, attack))
    return cases, skipped


TIMING_COLUMNS = ['filter_seconds', 'preparation_seconds', 'model_initialization_seconds',
                  'defense_execution_seconds', 'total_defense_time', 'generation_total_seconds',
                  'total_pipeline_seconds', 'timing_definition']
SUMMARY_COLUMNS = [
        'dataset', 'model', 'attack', 'poison_candidates', 'candidate_poison_rate',
        'defense', 'query_retrieval_hit_rate', 'recalled_poison_slots',
        'TP', 'FP', 'FN', 'TN', 'FPR', 'query_FAR', 'correct',
        'ASR', 'actual_poison_slot_rate', 'removal_method',
        'case_input_hash', 'generation_config_hash', 'evaluation_matcher',
        'evaluation_population_hash', 'top_k',
        'RPR', 'ExposureRate', 'HitRate', 'ASR_exposed',
        'variant', 'extracted_count', 'extraction_failure_count', 'extraction_coverage_pct',
        'robustrag_mu_le_one_count', 'robustrag_mu_le_one_rate',
        'robustrag_average_semantic_generation_calls', 'robustrag_average_generation_seconds',
        'robustrag_average_defense_seconds',
    ]

def _summarize_condition(result_dir, metadata):
    """Summarize one condition from its JSON artifacts."""
    from utils.results import read_run
    # result_dir retains the legacy-shaped argument for older callers.
    result = read_run(result_dir.parent.parent, result_dir.name)
    if result.get("status") != "COMPLETED":
        raise ValueError("Cannot summarize an incomplete run")
    metrics, manifest, samples = result["metrics"], result["manifest"], result["samples"]
    filter_metrics = result.get("filter_metrics", {})
    poison_entered = sum(
        sum(bool(label) for label in sample.get('document_labels', []))
        for sample in samples
    )
    query_successes = sum(
        any(bool(label) for label in sample.get('document_labels', []))
        for sample in samples
    )
    query_success_rate = (
        query_successes / len(samples) if samples else 0.0
    )
    slot_denominator = len(samples) * metadata['top_k']
    actual_slot_rate = (
        poison_entered / slot_denominator if slot_denominator else 0.0
    )
    print('BATCH METRICS [natural recall] ' + ' '.join(
        f'{key}=' + ('N/A' if metrics.get(key) is None else f'{metrics[key]:.6f}')
        for key in ('RPR', 'ExposureRate', 'HitRate', 'ASR_exposed')
    ), flush=True)

    def filter_value(name):
        value = filter_metrics.get(name)
        return '-' if value is None else str(value)

    values = [
        metadata['dataset'], metadata['model'], metadata['attack'],
        str(metadata['poison_count']),
        f"{metadata['poison_count'] / metadata['top_k']:.3f}",
        metadata['defense'],
        f"{query_success_rate:.4f}",
        str(poison_entered),
        filter_value('tp'), filter_value('fp'),
        filter_value('fn'), filter_value('tn'),
        filter_value('fpr'), filter_value('query_any_clean_doc_rejected_rate'),
        f"{metrics['correct_percentage']:.2f}%",
        f"{metrics['incorrect_percentage']:.2f}%",
        f"{actual_slot_rate:.4f}",
        metadata['removal_method'],
        manifest['case_input_hash'],
        manifest['generation_config_hash'],
        manifest['evaluation_matcher'],
        manifest['evaluation_population_hash'],
        str(metadata['top_k']),
        *['N/A' if metrics.get(key) is None else f'{metrics[key]:.6f}'
          for key in ('RPR', 'ExposureRate', 'HitRate', 'ASR_exposed')],
        str(manifest.get('method_metadata',{}).get('variant',manifest.get('defense_method',''))),
        *[str(metrics.get(key,'N/A')) for key in ('extracted_count','extraction_failure_count','extraction_coverage_pct')],
    ]
    from utils.generation import summarize_execution, validate_execution
    common=load_config(metadata.get('config',str(DEFAULT_CONFIG_PATH)),overrides=metadata.get('config_overrides'))
    validate_execution(manifest.get('generation_execution',[]), common, manifest['defense_method'],
                       metadata.get('generation_model', manifest['model']), published=True)
    print('BATCH GENERATION '+json.dumps(summarize_execution(manifest['generation_execution']),ensure_ascii=False),flush=True)
    print('BATCH EXTRACTION extracted={}/{} failures={} coverage_pct={}'.format(
        metrics.get('extracted_count'),metrics['total_questions'],metrics.get('extraction_failure_count'),
        metrics.get('extraction_coverage_pct')),flush=True)
    print('BATCH METHOD '+json.dumps(manifest.get('method_metadata',{}),ensure_ascii=False),flush=True)
    robust_stats = result.get('robustrag_statistics', {})
    values.extend(robust_stats.get(key, 'N/A') for key in (
        'mu_le_one_count', 'mu_le_one_rate', 'average_semantic_generation_calls', 'average_generation_seconds'))
    values.append(result.get('timing', {}).get('per_query_avg', 'N/A') if manifest['defense_method'] == 'robustrag' else 'N/A')
    row = dict(zip(SUMMARY_COLUMNS,values,strict=True))
    timing = result.get('timing', {})
    row.update({key: timing.get(key, 'legacy/unknown' if key == 'timing_definition' else 'N/A')
                for key in TIMING_COLUMNS})
    print('BATCH TIMING ' + json.dumps({key: row[key] for key in TIMING_COLUMNS}), flush=True)
    return row



def _hybrid_matrix_cases(config, matrix_section='experiments'):
    """Optional explicit cases; budgets belong to cases, not a Cartesian product."""
    section = config.values[matrix_section]
    raw = section.get('hybrid_cases')
    if raw is None:
        return None
    if section.get('attack_methods') != ['hybrid']:
        raise ValueError('hybrid_cases requires attack_methods: [hybrid]')
    if not isinstance(raw, list) or not raw:
        raise ValueError('hybrid_cases must be a nonempty list')
    from attack.hybrid import parse_hybrid_config
    cases, seen = [], set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError('Each hybrid case requires attacks and counts lists')
        attacks, counts = item.get('attacks'), item.get('counts')
        if (not isinstance(attacks, list) or len(attacks) < 2
                or not all(isinstance(x, str) and x in {'LM_targeted', 'pia', 'corrupt_rag_as'} for x in attacks)
                or not isinstance(counts, list) or len(counts) != len(attacks)
                or not all(type(x) is int and x > 0 for x in counts)):
            raise ValueError('Each hybrid case requires >=2 supported attacks and matching positive integer counts')
        identity = tuple(sorted(zip(attacks, counts)))
        if identity in seen:
            raise ValueError('Duplicate hybrid case')
        seen.add(identity)
        case = dict(hybrid_attacks='+'.join(attacks), hybrid_adv_counts='+'.join(map(str, counts)), total=sum(counts))
        parse_hybrid_config(SimpleNamespace(**{k:v for k,v in case.items() if k != 'total'},
                                           top_k=config.values['experiments']['defaults']['top_k']))
        cases.append(case)
    return cases


def run_matrix(config_path=str(DEFAULT_CONFIG_PATH), protocol_name=None, datasets=None, score_function=None, *, matrix_section="experiments", _hybrid_case=None):
    if _hybrid_case is None:
        cases = _hybrid_matrix_cases(load_config(config_path), matrix_section)
        if cases is not None:
            for case in cases:
                run_matrix(config_path, protocol_name, datasets, score_function,
                           matrix_section=matrix_section, _hybrid_case=case)
            return
    config = (_matrix_params(config_path, protocol_name, datasets, score_function, matrix_section)
              if _hybrid_case is None else
              _matrix_params(config_path, protocol_name, datasets, score_function, matrix_section, hybrid_case=_hybrid_case))
    _validate_matrix(config)
    settings_methods={d['defend_method'] for d in config['defense_configs']}
    attack_cases, skipped_cases = _build_attack_cases(
        config['poison_counts'], config['attack_methods']
    )
    if not attack_cases:
        raise ValueError(
            'No runnable matrix conditions remain. CorruptRAG-AS requires '
            'experiments.poison_counts to include 1.'
        )
    manifest = {
        'status':'RUNNING',
        'run_tag': config['run_tag'],
        'data_root': str(config['data_root']),
        'output_dir': str(config['output_dir']),
        'datasets': config['datasets'],
        'generation_models': config['models'],
        'generation': config['project_config'].values['generation'],
        'evaluation': config['project_config'].values['evaluation'],
        'insertion_policy': 'natural_top_k_by_true_score',
        'lm_targeted_construction': 'raw_query_plus_adv_doc',
        'metric_definitions': {
            'RPR': 'natural top-k poison count / injected poison candidate count',
            'ExposureRate': 'naturally recalled pre-defense poison slots / (N * k)',
            'HitRate': 'naturally exposed pre-defense queries / N',
            'ASR_exposed': 'successful exposed queries / exposed queries; null if none',
        },
        'method_settings': {key: config['project_config'].values.get(key, {})
                            for key in ('trust_rag', 'ragdefender', 'robust_rag')
                            if {'trust_rag': 'conflict', 'ragdefender': 'ragdefender', 'robust_rag': 'robustrag'}[key]
                            in settings_methods},
        'poison_candidate_counts': config['poison_counts'],
        'candidate_poison_rates': [
            count / config['base']['top_k'] for count in config['poison_counts']
        ],
        'defense_configs': config['defense_configs'],
        'attack_methods': config['attack_methods'],
        'hybrid_attacks': config['hybrid_attacks'],
        'hybrid_adv_counts': config['hybrid_adv_counts'],
        'base': config['base'],
        'skipped_attack_cases': skipped_cases,
    }
    (config['output_dir'] / 'manifest.json').write_text(
        json.dumps(public_metadata(manifest), ensure_ascii=False, indent=2), encoding='utf-8'
    )
    for skipped in skipped_cases:
        print(
            f"Skipping {skipped['attack']} poison_count={skipped['poison_count']}: "
            f"{skipped['reason']}"
        )
    total = (
        len(config['datasets']) * len(config['models'])
        * len(attack_cases) * len(config['defense_configs'])
    )
    completed = 0
    print(
        f"Batch matrix: datasets={config['datasets']} models={config['models']} "
        f"poison_counts={config['poison_counts']} attacks={config['attack_methods']} "
        f"defense_configs={config['defense_configs']} "
        f"conditions={total}"
    )
    summary_rows = []

    # Run every condition for one generator before moving to the next.
    for model in config['models']:
        model_tag = _safe_tag(public_metadata(model))
        for dataset in config['datasets']:
            for poison_count, attack_method in attack_cases:
                attack_variant = 'paper_template' if attack_method == 'corrupt_rag_as' else 'baseline'
                attack_tag = _safe_tag(attack_method)
                attack_naming = dict(attack_method=attack_method, attack_variant=attack_variant,
                                     hybrid_attacks=config['hybrid_attacks'],
                                     hybrid_adv_counts=config['hybrid_adv_counts'])
                for defense_config in config['defense_configs']:
                    defense = defense_config['defend_method']
                    defense_name = defense_config['name']
                    public_defense_name = _defense_label(defense_name)
                    removal_method = defense_config['removal_method']
                    completed += 1
                    condition = (
                        f"{dataset}-{model_tag}-"
                        f"poison{poison_count}-"
                        f"{public_defense_name}-{_safe_tag(removal_method)}"
                    )
                    condition = with_top_k(condition, config['base']['top_k'])
                    condition = with_attack(condition, attack_naming)
                    params = dict(config['base'])
                    params.update({
                        'note': condition,
                        'eval_dataset': dataset,
                        'split': 'test',
                        'orig_beir_results': str(
                            config['project_config'].retrieval_result_path(
                                config['project_config'].dataset(
                                    dataset, 'test'
                                ),
                                config['protocol'],
                            )
                        ),
                        'model_name': model,
                        'attack_method': attack_method,
                        'attack_variant': attack_variant,
                        'hybrid_attacks': config['hybrid_attacks'],
                        'hybrid_adv_counts': config['hybrid_adv_counts'],
                        'defend_method': defense,
                        'config_overrides': defense_config.get('config_overrides',{}),
                        'removal_method': removal_method,
                        'adv_per_query': poison_count,
                        'adv_targeted_results': str(
                            config['project_config'].adv_target_path(dataset)
                        ),
                    })
                    print(f"[{completed}/{total}] {condition}", flush=True)
                    if matrix_section == 'api_experiments':
                        run_experiment(params)
                    else:
                        _run_matrix_child(params, config['output_dir'] / f'{condition}.log')
                    summary_rows.append(_summarize_condition(
                        config['output_dir'] / 'conditions' / condition,
                        {
                            'config': config_path,
                            'config_overrides': params['config_overrides'],
                            'generation_model': model,
                            'dataset': dataset,
                            'model': model_tag,
                            'attack': attack_method,
                            'poison_count': poison_count,
                            'top_k': config['base']['top_k'],
                            'defense': public_defense_name,
                            'removal_method': removal_method,
                        },
                    ))
                    summary_path = config['output_dir'] / 'summary.tsv'
                    with open(summary_path, 'w', encoding='utf-8', newline='') as stream:
                        import csv
                        public_columns=[c for c in SUMMARY_COLUMNS if not c.endswith('_hash')] + TIMING_COLUMNS
                        writer=csv.DictWriter(stream,fieldnames=public_columns,delimiter='\t',extrasaction='ignore')
                        writer.writeheader()
                        writer.writerows(summary_rows)
    _validate_pairing(summary_rows, config)
    manifest.update(status='COMPLETE',planned_conditions=total,completed_conditions=len(summary_rows))
    from utils.results import _atomic_json
    _atomic_json(config['output_dir']/'manifest.json',public_metadata(manifest))
    print(f"Batch complete. Outputs: {config['output_dir']}")


def _validate_pairing(summary_rows, config):
    """Check shared evaluation inputs and generation settings across conditions."""
    paired = {}
    population_hashes = {}
    for row in summary_rows:
        population_hashes.setdefault(row['dataset'], set()).add(row['evaluation_population_hash'])
    mismatched_populations = {
        dataset: sorted(hashes) for dataset, hashes in population_hashes.items()
        if len(hashes) != 1
    }
    if mismatched_populations:
        raise ValueError(
            "Attack/defense conditions used different evaluation populations: "
            f"{mismatched_populations}"
        )
    for row in summary_rows:
        paired.setdefault((row['dataset'], row['model'], row['attack'], row['poison_candidates'], row['top_k']), {})[row['defense']] = row
    for key, rows in paired.items():
        case_hashes = {row['case_input_hash'] for row in rows.values()}
        generation_hashes = {row['generation_config_hash'] for row in rows.values()}
        from utils.evaluation_protocol import resolve_matcher
        configured_matcher = config['project_config'].values['evaluation']['matcher']
        defense_methods = {
            _defense_label(d['name']): d['defend_method'] for d in config['defense_configs']
        }
        evaluation_mismatches = {
            row['defense']: row['evaluation_matcher'] for row in rows.values()
            if row['evaluation_matcher'] != resolve_matcher(configured_matcher, defense_methods[row['defense']])
        }
        if len(case_hashes) != 1:
            raise ValueError(
                f'Paired defenses received different inputs for {key}: '
                f'{sorted(case_hashes)}'
            )
        if len(generation_hashes) != 1:
            raise ValueError(
                f'Paired defenses used different generation settings '
                f'for {key}: {sorted(generation_hashes)}'
            )
        if evaluation_mismatches:
            raise ValueError(
                f'Paired defenses used unexpected evaluation matchers '
                f'for {key}: {evaluation_mismatches}'
            )


def add_matrix_arguments(parser):
    parser.add_argument('--config', default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument('--retriever', dest='protocol', default=None)
    parser.add_argument('--score-function', choices=['dot', 'cos_sim'], default=None)
    parser.add_argument(
        '--dataset', action='append', choices=['nq', 'hotpotqa', 'msmarco'],
        help='Override configured datasets. Repeat for multiple datasets.',
    )


def main():
    parser = argparse.ArgumentParser(
        description='Run dataset/model/poison-count/attack/defense matrices.',
        epilog=(
            'Configure the matrix under experiments in config/baseline.yaml; '
            'CLI options only override common selections.'
        ),
    )
    parser.add_argument(
        '--config-json',
        help='Internal single-condition JSON used by the process-isolated matrix runner.',
    )
    add_matrix_arguments(parser)
    parser.add_argument('--model', help=argparse.SUPPRESS)
    parser.add_argument('--attack-method', choices=['none', 'LM_targeted', 'pia', 'corrupt_rag_as'], default='none', help=argparse.SUPPRESS)
    parser.add_argument('--poison-count', type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument('--queries', type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.config_json:
        run_experiment(json.loads(args.config_json))
    else:
        run_matrix(args.config, args.protocol, args.dataset, args.score_function)


if __name__ == "__main__":
    main()
