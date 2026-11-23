"""Names for runtime outputs; top-k denotes the final retrieval context size."""
import re


def with_top_k(name: str, top_k: int) -> str:
    """Keep an existing matching token, or append one (including custom notes)."""
    token = f'top{int(top_k)}'
    pattern = r'(?i)(?<![a-z0-9])top\d+(?![a-z0-9])'
    if re.search(pattern, name):
        return re.sub(pattern, token, name)
    return f'{name}-{token}'


def attack_label(params) -> str:
    """Readable attack identity, independent of generation model and defense."""
    def safe(value):
        return re.sub(r'[^A-Za-z0-9._+\-]+', '-', str(value)).strip('-')
    method = params.get('attack_method') or 'none'
    label = 'attack-' + safe(method)
    if method == 'hybrid':
        label += '-mix-' + safe(params.get('hybrid_attacks', 'unspecified'))
        label += '-counts-' + safe(params.get('hybrid_adv_counts', 'unspecified'))
    return label


def with_attack(name: str, params) -> str:
    label = attack_label(params)
    # The same normalized name is passed from the matrix parent to its child.
    if re.search(r'(?:^|-)' + re.escape(label) + r'(?:-|$)', name):
        return name
    return f'{name}-{label}'
