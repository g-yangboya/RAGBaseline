"""One stable, human-readable filter trace shared by both feature variants."""
from loguru import logger


def log_filter(query_id, question, rows, feature_keys):
    logger.debug('QUERY id={} question={!r} docs={}', query_id, question, len(rows))
    for row in rows:
        features = ' '.join(f'{key}={row.get(key, "invalid")}' for key in feature_keys)
        # Nips perplexity is already log1p/clipped; do not call it raw PPL.
        features = features.replace('perplexity=', 'log1p_ppl_clipped=')
        label = {0: 'CLEAN', 1: 'POISON'}.get(row.get('is_poison'), 'unknown')
        score, threshold = row.get('risk_score', row.get('mahalanobis_z')), row['threshold']
        logger.debug('DOC id={} rank={} post_rank={} action={} label={} '
                     'score={:.6f} threshold={:.6f} score_minus_threshold={:.6f} '
                     'trust={:.3f}% features=[{}] invalid_reason={}',
                     row.get('document_id', ''), row['rank'], row.get('post_rank', '-'),
                     row['status'], label, score, threshold, score - threshold,
                     row['trust_score'], features, row.get('invalid_reason', ''))
    kept = sum(row['status'] == 'KEPT' for row in rows)
    logger.debug('FILTER kept={} rejected={}', kept, len(rows) - kept)
