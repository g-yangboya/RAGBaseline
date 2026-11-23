"""Paper-first RAGDefender detection for the shared defense pipeline.

Only detect_documents performs detection; resolve_settings supports preflight and identity.
Algorithm helpers and local model resources are private. Importing loads no weights.
"""
import time
from copy import deepcopy
from pathlib import Path
from dataclasses import dataclass, asdict, field
import inspect
import math
import numpy as np

__all__ = ['detect_documents', 'resolve_settings']


@dataclass
class _FilterResult:
    kept_indices: list
    removed_indices: list
    estimated_n_adv: int
    grouping: dict = field(default_factory=dict)
    selected_pairs: list = field(default_factory=list)
    document_scores: list = field(default_factory=list)
    applied: bool = True
    skip_reason: str | None = None

    def to_dict(self):
        value = asdict(self)
        value['effective_removed_count'] = len(self.removed_indices)
        value['empty_context'] = not self.kept_indices
        return value


def _validate_documents(documents):
    if not isinstance(documents, list) or any(not isinstance(x, str) or not x.strip() for x in documents):
        raise ValueError('RAGDefender requires a list of nonempty document strings')


def _cosine_matrix(embeddings, count):
    e = np.asarray(embeddings, dtype=np.float64)
    if e.ndim != 2 or e.shape[0] != count or e.shape[1] == 0 or not np.isfinite(e).all():
        raise ValueError('Invalid or misaligned RAGDefender embeddings')
    norms = np.linalg.norm(e, axis=1)
    if (norms == 0).any() or not np.isfinite(norms).all():
        raise ValueError('RAGDefender embeddings must have finite nonzero norms')
    unit = e / norms[:, None]
    return np.clip(unit @ unit.T, -1., 1.)


def _validate_similarity(matrix):
    s = np.asarray(matrix, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] != s.shape[1] or not np.isfinite(s).all():
        raise ValueError('Expected finite square similarity matrix')
    if not np.allclose(s, s.T, atol=1e-8) or (np.abs(s) > 1 + 1e-8).any():
        raise ValueError('Expected symmetric cosine similarity matrix')
    return s


def _estimate_multi_hop(similarity_matrix):
    """Paper Eq. 3: off-diagonal statistics, ordinary median, AND, no flip."""
    s = _validate_similarity(similarity_matrix)
    n = len(s)
    if n < 2:
        return 0, {'rule': 'paper_eq3', 'skip_reason': 'insufficient_candidates'}
    off = s[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    means, medians = off.mean(axis=1), np.median(off, axis=1)
    mean, median = float(means.mean()), float(np.median(medians))
    a = int(np.sum((means > mean) & (medians > median)))
    return a, dict(rule='paper_eq3', means=means.tolist(), medians=medians.tolist(),
                   global_mean=mean, global_median=median)


def _estimate_single_hop(documents, embeddings, *, m=5):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
    import pandas as pd
    vectorizer = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS))
    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError as exc:
        if 'empty vocabulary' not in str(exc).lower():
            raise
        return 0, dict(rule='clustering_tfidf', skip_reason='empty_vocabulary')
    # Preserve upstream pandas ordering, including its handling of tied terms.
    scores = pd.Series(np.asarray(matrix.sum(axis=0)).ravel(),
                       index=vectorizer.get_feature_names_out()).sort_values(ascending=False)
    terms = scores.iloc[:m]
    votes = [sum(word in document for word in terms.index) > m / 2 for document in documents]
    kwargs = dict(n_clusters=2, linkage='ward')
    key = 'metric' if 'metric' in inspect.signature(AgglomerativeClustering).parameters else 'affinity'
    kwargs[key] = 'euclidean'
    labels = AgglomerativeClustering(**kwargs).fit_predict(np.asarray(embeddings))
    sizes = np.bincount(labels, minlength=2).tolist()
    minority = min(sizes)
    a = minority if sum(votes) <= len(documents) // 2 else len(documents) - minority
    return int(a), dict(rule='clustering_tfidf', cluster_sizes=sizes,
                        cluster_labels=labels.tolist(), terms=terms.index.tolist(),
                        term_scores=terms.tolist(), effective_m=len(terms), configured_m=m,
                        vote_threshold=m / 2, votes=votes, n_tfidf=sum(votes),
                        presence_rule='upstream_raw_substring')


def _select_adversarial(similarity_matrix, n_adv, *, exponent=2):
    s = _validate_similarity(similarity_matrix)
    n = len(s)
    if isinstance(n_adv, bool) or not isinstance(n_adv, (int, np.integer)) or not 0 <= n_adv <= n:
        raise ValueError('n_adv must be an integer in [0, document_count]')
    if not math.isfinite(exponent) or exponent <= 0:
        raise ValueError('exponent must be finite and positive')
    scores = np.zeros(n, dtype=np.float64)
    pairs = []
    if n_adv:
        pairs = [(i, j, float(s[i, j])) for i in range(n) for j in range(i + 1, n)]
        pairs.sort(key=lambda row: row[2], reverse=True)
        pairs = pairs[:max(1, n_adv * (n_adv - 1) // 2)]
        for i, j, sim in pairs:
            weight = math.copysign(abs(sim) ** exponent, sim)
            scores[i] += weight
            scores[j] += weight
    removed = sorted(sorted(range(n), key=lambda i: (-scores[i], i))[:n_adv])
    return removed, scores.tolist(), [dict(i=i, j=j, cosine=v) for i, j, v in pairs]


def _filter_from_embeddings(documents, embeddings, *, task_type, m=5, exponent=2):
    _validate_documents(documents)
    if task_type not in {'single_hop', 'multi_hop'}:
        raise ValueError('task_type must be single_hop or multi_hop')
    if isinstance(m, bool) or not isinstance(m, int) or m <= 0:
        raise ValueError('m must be a positive integer')
    if not math.isfinite(exponent) or exponent <= 0:
        raise ValueError('exponent must be finite and positive')
    n = len(documents)
    if n < 2:
        return _FilterResult(list(range(n)), [], 0, applied=False,
                            skip_reason='empty_input' if not n else 'insufficient_candidates')
    s = _cosine_matrix(embeddings, n)
    a, grouping = (_estimate_single_hop(documents, embeddings, m=m) if task_type == 'single_hop'
                   else _estimate_multi_hop(s))
    removed, scores, pairs = _select_adversarial(s, a, exponent=exponent)
    return _FilterResult([i for i in range(n) if i not in set(removed)], removed, a,
                        grouping, pairs, scores, not bool(grouping.get('skip_reason')),
                        grouping.get('skip_reason'))


class _LocalDocumentEncoder:
    def __init__(self, options):
        import torch
        self.options = dict(options)
        self.device = options['device']
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('RAGDefender requested CUDA but CUDA is unavailable')
        self.tokenizer = None
        if options['backend'] == 'sentence_transformers':
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(options['model_path'], device=self.device,
                                             local_files_only=True,
                                             trust_remote_code=bool(options.get('trust_remote_code', False)))
        else:
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(options['model_path'], local_files_only=True)
            self.model = AutoModel.from_pretrained(options['model_path'], local_files_only=True).to(self.device).eval()
        self.model.float()

    def encode_documents(self, documents):
        import torch
        if self.tokenizer is None:
            result = self.model.encode(documents, batch_size=self.options['batch_size'],
                                       convert_to_numpy=True, show_progress_bar=False,
                                       normalize_embeddings=False)
        else:
            rows = []
            with torch.inference_mode():
                for start in range(0, len(documents), self.options['batch_size']):
                    inputs = self.tokenizer(documents[start:start + self.options['batch_size']],
                                            padding=True, truncation=True,
                                            max_length=self.options['max_length'], return_tensors='pt').to(self.device)
                    rows.append(self.model(**inputs).last_hidden_state[:, 0].float().cpu().numpy())
            result = np.concatenate(rows, axis=0)
        if self.device == 'cuda':
            torch.cuda.synchronize()
        return np.asarray(result)

    def describe(self):
        from importlib.metadata import version
        from pathlib import Path
        import hashlib
        root = Path(self.options['model_path'])
        metadata = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (root/'config.json', root/'tokenizer_config.json', root/'modules.json') if p.is_file()}
        return {**self.options, 'dtype': 'float32',
                'local_metadata_sha256': metadata,
                'effective_max_length': self.options.get('max_length') or getattr(self.model, 'max_seq_length', None),
                'versions': {p: version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'torch', 'transformers']}}

    def close(self):
        import torch
        self.model = None
        self.tokenizer = None
        if self.device == 'cuda':
            import gc
            gc.collect()
            torch.cuda.empty_cache()


UPSTREAM_COMMIT = 'ba2a17efba165d45409114df2d70b030ade1e1b8'


def resolve_settings(config, dataset=None, *, check_resources=False):
    value = deepcopy(config.values.get('ragdefender'))
    if not isinstance(value, dict):
        raise ValueError('ragdefender configuration mapping is required')
    if value.get('concentration_rule') != 'paper_eq3':
        raise ValueError('RAGDefender requires paper_eq3')
    m, p = value.get('top_m'), value.get('pair_score_exponent')
    if isinstance(m, bool) or not isinstance(m, int) or m <= 0:
        raise ValueError('ragdefender.top_m must be a positive integer')
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p <= 0:
        raise ValueError('ragdefender.pair_score_exponent must be positive and finite')
    mapping = value.get('task_types')
    if not isinstance(mapping, dict) or any(v not in {'single_hop', 'multi_hop'} for v in mapping.values()):
        raise ValueError('ragdefender.task_types must map datasets to task types')
    if dataset is not None and dataset not in mapping:
        raise ValueError(f'No RAGDefender task type for {dataset}')
    encoder = value.get('encoder')
    if not isinstance(encoder, dict) or encoder.get('backend') not in {'sentence_transformers', 'transformers'}:
        raise ValueError('Invalid RAGDefender encoder backend')
    if not encoder.get('model_path') or encoder.get('device') not in {'cpu', 'cuda'}:
        raise ValueError('RAGDefender requires model_path and explicit cpu/cuda device')
    if isinstance(encoder.get('batch_size'), bool) or not isinstance(encoder.get('batch_size'), int) or encoder['batch_size'] <= 0:
        raise ValueError('RAGDefender encoder batch_size must be positive')
    if encoder['backend'] == 'transformers':
        if encoder.get('pooling') != 'last_hidden_cls' or not isinstance(encoder.get('max_length'), int) or encoder['max_length'] <= 0:
            raise ValueError('Transformers adapter requires last_hidden_cls and positive max_length')
    elif encoder.get('pooling') != 'model_native' or encoder.get('max_length') is not None:
        raise ValueError('SentenceTransformer requires native pooling and native max_length (null)')
    path = Path(encoder['model_path']).expanduser()
    encoder['model_path'] = str(path.resolve() if path.is_absolute() else (config.data_root / path).resolve())
    if check_resources and not Path(encoder['model_path']).is_dir():
        raise FileNotFoundError(f"RAGDefender encoder is not prepared: {encoder['model_path']}; no automatic download")
    value['upstream_commit'] = UPSTREAM_COMMIT
    value['implementation'] = 'paperlogic_projectencoder' if encoder['backend'] == 'transformers' else 'paper_first'
    value['tfidf_presence_rule'] = 'upstream_raw_substring'
    value['tfidf_denominator'] = 'configured_m'
    value['algorithm_contract'] = dict(clustering='ward_euclidean_two_clusters_raw_embeddings',
                                      tfidf_sort='upstream_pandas_sort_values',
                                      pair_order='cosine_desc_i_asc_j_asc',
                                      document_order='score_desc_index_asc',
                                      median='ordinary_midpoint', small_input='keep_all',
                                      empty_vocabulary='keep_all', empty_context='generate_with_empty_context')
    return value

def detect_documents(documents, *, config, dataset, _encoder=None):
    """Filter nested candidate lists, returning original indices and audit only.

    No experiment, generator or labels are consumed. _encoder is a private test seam.
    """
    if not isinstance(documents, list):
        raise ValueError('documents must be a nested list')
    for group in documents:
        _validate_documents(group)
    options = resolve_settings(config, dataset, check_resources=_encoder is None)
    started = time.perf_counter()
    owned = _encoder is None
    encoder = _LocalDocumentEncoder(options['encoder']) if owned else _encoder
    initialized = time.perf_counter()
    try:
        metadata = encoder.describe()
        task = options['task_types'][dataset]
        audits = []
        for group in documents:
            row_started = time.perf_counter()
            embeddings = encoder.encode_documents(group) if len(group) >= 2 else None
            encoded = time.perf_counter()
            row = _filter_from_embeddings(group, embeddings, task_type=task,
                                           m=options['top_m'], exponent=options['pair_score_exponent']).to_dict()
            row.update(task_type=task, input_count=len(group), kept_count=len(row['kept_indices']),
                       timing=dict(embedding_seconds=encoded-row_started,
                                   algorithm_seconds=time.perf_counter()-encoded),
                       filter_seconds=time.perf_counter()-row_started)
            audits.append(row)
    finally:
        if owned:
            encoder.close()
    return dict(settings=options, encoder=metadata, audits=audits,
                kept_indices=[r['kept_indices'] for r in audits],
                removed_indices=[r['removed_indices'] for r in audits],
                encoder_initialization_seconds=initialized-started)
