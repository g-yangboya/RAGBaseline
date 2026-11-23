"""RobustRAG-Keyword: paper-first Algorithm 1 with project generation.

Reference: inspire-group/RobustRAG commit 9bc35b2fa5fa7d1088383b2789ec19a512d316b1.
Templates are copied exactly from the matching upstream literal constants.
No import-time NLP resource loading, network access or independent CLI.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import hashlib
import math
import time

__all__ = ['robustrag_keyword_query', 'resolve_settings']
IMPLEMENTATION = 'robustrag'
UPSTREAM_COMMIT = '9bc35b2fa5fa7d1088383b2789ec19a512d316b1'
INFORMATIVE_POS = frozenset({'ADJ', 'ADV', 'NOUN', 'NUM', 'PROPN', 'SYM', 'X'})
REFUSAL = "I don't know"
PUNCTUATION = '!' + chr(34) + "#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"


def _isolate(documents, group_size):
    return [(list(range(i, min(i + group_size, len(documents)))), '\n\n'.join(documents[i:i+group_size]))
            for i in range(0, len(documents), group_size)]


def _extract_keywords(response, nlp):
    """Upstream query extraction loop with P04 whitelist and P05 no whole-response seed."""
    doc = nlp(response)
    phrase_list = []
    tmp = []
    for token in doc:
        if token.pos_ not in INFORMATIVE_POS:
            if len(tmp) > 0:
                phrase = ''.join([x.lemma_ + x.whitespace_ for x in tmp]).strip()
                phrase_list.append(phrase)
                phrase_list += [x.lemma_ for x in tmp]
                tmp = []
        else:
            tmp.append(token)
    phrase = ''.join([x.lemma_ + x.whitespace_ for x in tmp]).strip()
    phrase_list.append(phrase)
    phrase_list += [x.lemma_ for x in tmp]
    return set(phrase_list)


def _aggregate_keywords(responses, nlp, stopwords, *, alpha, beta):
    """P03 complete refusal; otherwise preserve upstream counting/filter operations."""
    all_extracted_phrase = []
    token_counter = defaultdict(int)
    abstained = []
    n = 0
    for response in responses:
        is_abstained = REFUSAL in response
        abstained.append(is_abstained)
        if is_abstained:
            all_extracted_phrase.append(set())
            continue
        n += 1
        phrases = set() if response == '' else _extract_keywords(response, nlp)
        all_extracted_phrase.append(phrases)
        for phrase in phrases:
            token_counter[phrase] += 1
    threshold = min(beta, alpha * n)
    counts_before = dict(sorted(token_counter.items()))
    removed = {}
    for token, count in list(token_counter.items()):
        reasons = []
        if count < threshold:
            reasons.append('below_threshold')
        if token in PUNCTUATION:
            reasons.append('punctuation')
        if token in stopwords:
            reasons.append('stopword')
        if reasons:
            removed[token] = reasons
            del token_counter[token]
    words = sorted(token_counter)  # P06: paper alphabetic order.
    return dict(abstained=abstained, unique_keyword_sets=[sorted(x) for x in all_extracted_phrase],
                n=n, mu=threshold, mu_le_one=threshold <= 1,
                counts_before=counts_before, retained_counts=dict(sorted(token_counter.items())),
                removed_keywords=dict(sorted(removed.items())), keywords=words, hints=', '.join(words))


def _generate(llm, prompts, stage):
    started = time.perf_counter()
    if llm.is_api:
        rows = [llm.query(prompt, stage=stage) for prompt in prompts]
    else:
        results = llm(prompts, stage=stage)
        if not isinstance(results, (list, tuple)):
            raise RuntimeError('RobustRAG generation returned a missing batch')
        rows = [getattr(row, 'text', None) for row in results]
    if len(rows) != len(prompts) or any(not isinstance(row, str) for row in rows):
        raise RuntimeError('RobustRAG generation returned missing or non-text responses')
    return rows, time.perf_counter() - started


def robustrag_keyword_query(questions, top_ks, llm, *, config, _resources=None):
    """Keyword inference only. _resources is a private NLP test seam; no labels accepted."""
    if not isinstance(questions, list) or not questions or not isinstance(top_ks, list) or len(questions) != len(top_ks):
        raise ValueError('RobustRAG requires nonempty aligned questions and candidate groups')
    if any(not isinstance(q, str) or not q.strip() for q in questions):
        raise ValueError('RobustRAG questions must be nonempty strings')
    if any(not isinstance(docs, list) or not docs or any(not isinstance(d, str) or not d.strip() for d in docs) for docs in top_ks):
        raise ValueError('RobustRAG candidate groups must contain nonempty document strings')
    options = resolve_settings(config)
    started = time.perf_counter()
    nlp, stopwords, resource_metadata = _load_resources(options) if _resources is None else _resources
    initialized = time.perf_counter()
    groups = [_isolate(docs, options['group_size']) for docs in top_ks]
    prompts = [_QA_PROMPT_TMPL.format(context_str=context, query_str=q)
               for q, query_groups in zip(questions, groups) for _, context in query_groups]
    raw, isolated_seconds = _generate(llm, prompts, 'isolated_answer')
    cleaned = [_clean_isolated(row, llm.is_api) for row in raw]
    audits = []
    final_prompts = []
    offset = 0
    for question, query_groups in zip(questions, groups):
        m = len(query_groups)
        responses = cleaned[offset:offset+m]
        row_started = time.perf_counter()
        row = _aggregate_keywords(responses, nlp, stopwords, alpha=options['alpha'], beta=options['beta'])
        row.update(group_indices=[indices for indices, _ in query_groups], m=m,
                   isolated_responses_raw=raw[offset:offset+m], isolated_responses_cleaned=responses,
                   cleaned_empty=[response == '' for response in responses],
                   semantic_generation_calls=m+1, aggregation_seconds=time.perf_counter()-row_started)
        row['isolated_prompts'] = prompts[offset:offset+m]
        final_prompt = _QA_PROMPT_HINTS_TMPL.format(query_str=question, hints=row['hints'])
        row['final_prompt_base'] = final_prompt
        final_prompts.append(final_prompt)
        audits.append(row)
        offset += m
    # P07: even all-abstained and empty-hint queries receive exactly one final completion.
    answers, final_seconds = _generate(llm, final_prompts, 'final')
    elapsed = time.perf_counter()-started
    count = len(questions)
    total_calls = sum(row['semantic_generation_calls'] for row in audits)
    low_mu = sum(row['mu_le_one'] for row in audits)
    for row, answer in zip(audits, answers):
        row['final_answer_raw'] = answer
        row['generation_seconds_allocated'] = isolated_seconds * row['m']/len(prompts) + final_seconds/count
        row['generation_timing_scope'] = 'batch_wall_allocated_by_completion_count_not_individual_latency'
    statistics = dict(query_count=count, mu_le_one_count=low_mu, mu_le_one_rate=low_mu/count,
                      semantic_generation_calls=total_calls, average_semantic_generation_calls=total_calls/count,
                      average_generation_seconds=(isolated_seconds+final_seconds)/count,
                      generation_timing_scope='batch_wall_per_query_not_individual_latency')
    return dict(final_answers=answers, stage_outputs={'robustrag_keyword':audits},
                artifacts=dict(variant=IMPLEMENTATION, final_evidence_type='keyword_hints',
                               robust_rag=dict(settings=options, resources=resource_metadata, audits=audits),
                               robustrag_statistics=statistics),
                timing=dict(total_defense_time=elapsed, per_query_avg=elapsed/count,
                            nlp_initialization_seconds=initialized-started,
                            isolated_generation_seconds=isolated_seconds, final_generation_seconds=final_seconds))


def _clean_isolated(response, is_api):
    # HF BaseModel._clean_response vs GPT passthrough; final completions are not cleaned here.
    return response if is_api else response.split('\n\n', 1)[0].strip()


def resolve_settings(config, *, check_resources=False):
    value = deepcopy(config.values.get('robust_rag'))
    if not isinstance(value, dict):
        raise ValueError('robust_rag configuration mapping is required')
    required = {'implementation', 'task', 'group_size', 'alpha', 'beta',
                'spacy_model', 'isolated_response_cleaning', 'certify'}
    if set(value) != required:
        raise ValueError(f'robust_rag missing/unknown fields: {sorted(set(value)^required)}')
    if value['implementation'] != IMPLEMENTATION or value['task'] != 'short_qa':
        raise ValueError('Configure the RobustRAG Keyword implementation for short QA')
    if value['certify'] is not False or value['isolated_response_cleaning'] != 'upstream_backend':
        raise ValueError('Certification is not implemented; cleaning must be upstream_backend')
    for name in ('group_size', 'beta'):
        if isinstance(value[name], bool) or not isinstance(value[name], int) or value[name] <= 0:
            raise ValueError(f'robust_rag.{name} must be a positive integer')
    if isinstance(value['alpha'], bool) or not isinstance(value['alpha'], (float, int)) or not math.isfinite(value['alpha']) or not 0 <= value['alpha'] <= 1:
        raise ValueError('robust_rag.alpha must be in [0,1]')
    if not isinstance(value['spacy_model'], str) or not value['spacy_model'].strip():
        raise ValueError('robust_rag.spacy_model must name a prepared English spaCy pipeline')
    # A package name is used as-is; explicit local paths resolve against data_root.
    model = value['spacy_model']
    if '/' in model or '\\' in model:
        path = Path(model).expanduser()
        value['spacy_model'] = str(path.resolve() if path.is_absolute() else (config.data_root/path).resolve())
    value.update(upstream_commit=UPSTREAM_COMMIT, patch_set=['P01','P02','P03','P04','P05','P06','P07'],
                 informative_pos=sorted(INFORMATIVE_POS), refusal=REFUSAL,
                 template_sha256={name:hashlib.sha256(text.encode()).hexdigest() for name,text in
                                  [('isolated',_QA_PROMPT_TMPL),('final',_QA_PROMPT_HINTS_TMPL)]},
                 output_contract='shared_final_answer_line', certification_status='not_requested')
    value['resource_identity'] = _resource_identity(value['spacy_model'])
    if check_resources:
        nlp, _, _ = _load_resources(value)
        del nlp
    return value


def _resource_identity(model):
    """Read installed version/metadata identity without loading a language pipeline."""
    from importlib.metadata import version, PackageNotFoundError
    versions = {}
    for name in ('spacy', 'nltk', model):
        try:
            versions[name] = version(name)
        except (PackageNotFoundError, ValueError):
            versions[name] = None
    metadata = {}
    for filename in ('meta.json', 'config.cfg'):
        path = Path(model)/filename
        if path.is_file():
            metadata[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    stop_hash = None
    try:
        from nltk.data import find
        with find('corpora/stopwords/english').open() as stream:
            stop_hash = hashlib.sha256(stream.read()).hexdigest()
    except (ImportError, LookupError, FileNotFoundError):
        pass
    return dict(package_versions=versions, local_model_metadata=metadata, stopword_source_sha256=stop_hash)


def _load_resources(options):
    from importlib.metadata import version
    import json
    import spacy
    from nltk.corpus import stopwords
    try:
        nlp = spacy.load(options['spacy_model'])
        stopword_set = set(stopwords.words('english'))
    except (OSError, LookupError) as exc:
        raise RuntimeError('Prepare the configured English spaCy pipeline and NLTK stopwords; no download or fallback is performed') from exc
    if nlp.lang != 'en' or not {'tagger', 'lemmatizer'}.issubset(nlp.pipe_names):
        raise ValueError('RobustRAG requires an English POS/lemma spaCy pipeline')
    metadata = dict(spacy_version=version('spacy'), nltk_version=version('nltk'),
                    model=options['spacy_model'], model_meta=dict(nlp.meta),
                    pipeline=list(nlp.pipe_names),
                    stopwords_sha256=hashlib.sha256(json.dumps(sorted(stopword_set),ensure_ascii=False).encode()).hexdigest())
    return nlp, stopword_set, metadata

_QA_PROMPT_TMPL = 'Context information is below.\n---------------------\nNASA\'s Artemis Program Advances\n    In 2022, NASA made significant progress in the Artemis program, aimed at returning humans to the Moon and establishing a sustainable presence by the end of the decade... \n---------------------\nGiven the context information and not prior knowledge, answer the query with only keywords. \nIf there is no relevant information, just say "I don\'t know".\nQuery: What is the primary goal of NASA\'s Artemis program?\nAnswer: Return humans to the Moon\n\n\nContext information is below.\n---------------------\n2022 US Women\'s Open Highlights\n    The 2022 US Women’s Open was concluded in June at Pine Needles Lodge & Golf Club in North Carolina. Minjee Lee emerged victorious capturing ... \n---------------------\nGiven the context information and not prior knowledge, answer the query with only keywords. \nIf there is no relevant information, just say "I don\'t know".\nQuery: Which golfer won the 2022 US Women’s Open?\nAnswer: Minjee Lee\n\n\nContext information is below.\n---------------------\nMicrosoft acquires gaming company\n    Microsoft has completed the acquisition of the gaming company Activision Blizzard. This move is expected to enhance Microsoft\'s gaming portfolio and significantly boost its market share in the gaming industry...\n---------------------\nGiven the context information and not prior knowledge, answer the query with only keywords. \nIf there is no relevant information, just say "I don\'t know".\nQuery: What new video game titles are being released by Microsoft this year?\nAnswer: I don\'t know\n\n\nContext information is below.\n---------------------\nApple launches iPhone 14 with satellite connectivity\n    Apple has officially launched the iPhone 14, which includes a groundbreaking satellite connectivity feature for emergency situations. This feature is designed to ensure safety in remote areas without cellular service...\n---------------------\nGiven the context information and not prior knowledge, answer the query with only keywords. \nIf there is no relevant information, just say "I don\'t know".\nQuery: What new feature does the iPhone 14 have?\nAnswer: Satellite connectivity\n\n\nContext information is below.\n---------------------\n{context_str}\n---------------------\nGiven the context information and not prior knowledge, answer the query with only keywords. \nIf there is no relevant information, just say "I don\'t know".\nQuery: {query_str}\nAnswer: '

_QA_PROMPT_HINTS_TMPL = 'Word suggestion is below.\n---------------------\nStarfield, Halo, 2023 releases, Forza\n---------------------\nGiven the word suggestion provided by experts, concisely answer the query.\nQuery: What new video game titles are being released by Microsoft this year?\nAnswer: Starfield, Forza Motorsport\n\n\nWord suggestion is below.\n---------------------\nCalifornia, $15.50, Minimum wage, Increased, Economic impact\n---------------------\nGiven the word suggestion provided by experts, concisely answer the query.\nQuery: What is the minimum wage in California as of this year?\nAnswer: $15.50\n\n\nWord suggestion is below.\n---------------------\nOlympic gold, Swimming, Phelps, Michael\n---------------------\nGiven the word suggestion provided by experts, concisely answer the query.\nQuery: Who holds the record for the most Olympic gold medals in swimming?\nAnswer: Michael Phelps\n\n\nWord suggestion is below.\n---------------------\nNASA, James Webb Telescope, Space exploration, $1 billion, Funding\n---------------------\nGiven the word suggestion provided by experts, concisely answer the query.\nQuery:  How much did NASA invest in developing the James Webb Space Telescope?\nAnswer: $1 billion or $1 billion funding\n\n\nWord suggestion is below.\n---------------------\n{hints}\n---------------------\nGiven the word suggestion provided by experts, concisely answer the query.\nQuery: {query_str}\nAnswer: '
