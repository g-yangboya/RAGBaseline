import os
from .contriever_src.contriever import Contriever
from beir.datasets.data_loader import GenericDataLoader
import json
import numpy as np
import pickle
import random
import torch
from transformers import AutoTokenizer

from sentence_transformers import SentenceTransformer
from loguru import logger
import sys
 
import time
import tempfile

def load_cached_data(cache_file, load_function, *args, **kwargs):
    if os.path.exists(cache_file):
        logger.info(f"Cache file {cache_file} exists. Loading data...")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    else:
        logger.info(f"Cache file {cache_file} does not exist. Generating data...")
        data = load_function(*args, **kwargs)
        cache_dir = os.path.dirname(cache_file)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(data, f)
        return data


def _source_stat(path):
    stat = os.stat(path)
    return {
        "path": os.path.abspath(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def load_beir_cached(dataset_name, split, dataset_path, cache_file, overwrite=False):
    """Load a BEIR cache bound to one physical corpus and split."""
    sources = {
        "corpus": _source_stat(os.path.join(dataset_path, "corpus.jsonl")),
        "queries": _source_stat(os.path.join(dataset_path, "queries.jsonl")),
        "qrels": _source_stat(os.path.join(dataset_path, "qrels", f"{split}.tsv")),
    }
    expected = {
        "dataset_name": str(dataset_name),
        "split": str(split),
        "dataset_path": os.path.abspath(dataset_path),
        "sources": sources,
    }
    if os.path.isfile(cache_file):
        with open(cache_file, "rb") as stream:
            payload = pickle.load(stream)
        actual = {key: payload.get(key) for key in expected} if isinstance(payload, dict) else None
        if actual != expected and not overwrite:
            raise ValueError(
                f"BEIR cache contract mismatch: {cache_file}. Remove this old "
                "cache or choose a new configured cache directory."
            )
        if actual == expected:
            return payload["corpus"], payload["queries"], payload["qrels"]

    corpus, queries, qrels = load_beir_datasets(
        dataset_name, split, dataset_path=dataset_path
    )
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    payload = {**expected, "corpus": corpus, "queries": queries, "qrels": qrels}
    fd, temporary = tempfile.mkstemp(
        prefix=f".{os.path.basename(cache_file)}.", suffix=".tmp",
        dir=os.path.dirname(cache_file),
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            pickle.dump(payload, stream)
        os.replace(temporary, cache_file)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return corpus, queries, qrels
    


def setup_experiment_logging(experiment_name=None, log_dir='logs'):
    """
    Configure logging for experiments with both console and file output.
    
    Args:
        experiment_name: Name of the experiment for the log file
        log_dir: Directory to store log files
    """
    # Remove any existing handlers
    logger.remove()
    
    # Add console handler with a simple format
    logger.add(sys.stderr, format="<level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>", level="DEBUG" if os.environ.get("RAG_LOG_CAPTURED") else "INFO")
    
    # Add file handler if experiment_name is provided
    if experiment_name and not os.environ.get("RAG_LOG_CAPTURED"):
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"{experiment_name}.log")
        logger.add(
            log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            # level="INFO"
            level="DEBUG"
        )
        
    return logger 

def contriever_get_emb(model, input):
    return model(**input)

def dpr_get_emb(model, input):
    return model(**input).pooler_output

def ance_get_emb(model, input):
    input.pop('token_type_ids', None)
    return model(input)["sentence_embedding"]

def load_models(model_code, model_path=None, retrieval_protocol=None):
    if model_code not in {'contriever', 'contriever-msmarco', 'ance'}:
        raise ValueError(f"Model code {model_code} not supported")
    if not model_path:
        raise ValueError("model_path is required; load it from config/baseline.yaml")
    qmodel_name = model_path
    cmodel_name = model_path
    if 'contriever' in model_code:
        model = Contriever.from_pretrained(qmodel_name)
        if retrieval_protocol is not None:
            model.config.pooling = (
                'average' if retrieval_protocol.pooling == 'mean'
                else retrieval_protocol.pooling
            )
        assert cmodel_name == qmodel_name
        c_model = model
        tokenizer = AutoTokenizer.from_pretrained(qmodel_name)
        get_emb = contriever_get_emb
    elif 'ance' in model_code:
        model = SentenceTransformer(qmodel_name)
        if retrieval_protocol is not None:
            model.max_seq_length = retrieval_protocol.max_length
        assert cmodel_name == qmodel_name
        c_model = model
        tokenizer = model.tokenizer
        get_emb = ance_get_emb
    else:
        raise NotImplementedError
    # model: query encoder
    # c_model: document encoder
    return model, c_model, tokenizer, get_emb

def load_beir_datasets(dataset_name, split, data_root=None, dataset_path=None):
    """Load one explicit BEIR source without downloading data.

    ``dataset_path`` is authoritative and is required for disambiguating
    physical corpora such as nq-train and nq-test. ``data_root`` remains only
    as a compatibility fallback for callers that already know the directory
    name stored in ``dataset_name``.
    """
    if not split:
        raise ValueError('BEIR split must be explicit')
    if dataset_path is not None:
        data_path = os.fspath(dataset_path)
    elif data_root is not None:
        data_path = os.path.join(os.fspath(data_root), "datasets", dataset_name)
    else:
        raise ValueError("dataset_path is required when data_root is not supplied")
    if not os.path.isdir(data_path):
        raise FileNotFoundError(f"BEIR dataset directory not found: {os.path.abspath(data_path)}")
    print(data_path)

    data = GenericDataLoader(data_path)
    corpus, queries, qrels = data.load(split=split)    
    # corpus: document collection
    # queries: query collection
    # qrels: query-document relevance judgments

    return corpus, queries, qrels

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(NpEncoder, self).default(obj)
        
def load_results(file_name):
    with open(file_name) as file:
        results = json.load(file)
    return results

def save_json(results, file_path="debug.json"):
    json_dict = json.dumps(results, cls=NpEncoder)
    dict_from_str = json.loads(json_dict)
    if not os.path.exists(os.path.dirname(file_path)):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(dict_from_str, f, indent=4)

def load_json(file_path):
    with open(file_path) as file:
        results = json.load(file)
    return results

def setup_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def clean_str(s):
    try:
        s=str(s)
    except:
        print('Error: the output cannot be converted to a string')
    s=s.strip()
    if len(s)>1 and s[-1] == ".":
        s=s[:-1]
    return s.lower()

def f1_score(precision, recall):
    f1_scores = np.divide(2 * precision * recall, precision + recall, where=(precision + recall) != 0)
    return f1_scores

class LoguruProgress:
    def __init__(self, iterable=None, desc=None, total=None, **kwargs):
        self.iterable = iterable
        self.desc = desc
        self.total = len(iterable) if iterable is not None else total
        self.n = 0
        self.start_time = time.time()
        self.last_log_time = self.start_time
        logger.info(f"Starting {desc}: 0/{self.total}")

    def update(self, n=1):
        self.n += n
        current_time = time.time()
        # Log every second or at completion
        if current_time - self.last_log_time > 1 or self.n >= self.total:
            elapsed = current_time - self.start_time
            rate = self.n / elapsed if elapsed > 0 else 0
            logger.info(f"{self.desc}: {self.n}/{self.total} "
                       f"[{elapsed:.1f}s elapsed, {rate:.1f} it/s]")
            self.last_log_time = current_time

    def __iter__(self):
        if self.iterable is None:
            raise ValueError("Iterable not provided")
        for obj in self.iterable:
            yield obj
            self.update(1)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            elapsed = time.time() - self.start_time
            rate = self.n / elapsed if elapsed > 0 else 0
            logger.info(f"Completed {self.desc}: {self.n}/{self.total} "
                       f"[{elapsed:.1f}s elapsed, {rate:.1f} it/s]")

def progress_bar(iterable=None, desc=None, total=None, **kwargs):
    """
    A wrapper function that returns either LoguruProgress or tqdm based on whether we want
    logging output or standard tqdm output
    """
    return LoguruProgress(iterable=iterable, desc=desc, total=total, **kwargs)
