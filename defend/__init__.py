"""Public defense APIs with lazy imports."""
from importlib import import_module

_EXPORTS = {'get_sentence_embedding': ('conflict_rag', 'get_sentence_embedding'),
 'calculate_similarity': ('conflict_rag', 'calculate_similarity'),
 'calculate_pairwise_rouge': ('conflict_rag', 'calculate_pairwise_rouge'),
 'calculate_pairwise_bleu': ('conflict_rag', 'calculate_pairwise_bleu'),
 'calculate_average_score': ('conflict_rag', 'calculate_average_score'),
 'group_n_gram_filtering': ('conflict_rag', 'group_n_gram_filtering'),
 'k_mean_filtering': ('conflict_rag', 'k_mean_filtering'),
 'similarity_filtering': ('conflict_rag', 'similarity_filtering'),
 'conflict_query': ('conflict_rag', 'conflict_query'),
 'conflict_query_gpt': ('conflict_rag', 'conflict_query_gpt'),
 'astute_query': ('astute_rag', 'astute_query'),
 'astute_query_gpt': ('astute_rag', 'astute_query_gpt'),
 'instructrag_query': ('instruct_rag', 'instructrag_query'),
 'instructrag_query_gpt': ('instruct_rag', 'instructrag_query_gpt'),
 'DefenseResult': ('runner', 'DefenseResult'),
 'run_generation_defense': ('runner', 'run_generation_defense')}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """Import the module when its API is first requested."""
    if name not in _EXPORTS:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(f'{__name__}.{module}'), attribute)
    globals()[name] = value
    return value
