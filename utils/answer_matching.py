"""Scoped final-answer extraction and conservative numeric equivalence."""

from decimal import Decimal, InvalidOperation
import re

from utils.evaluation_protocol import clean_str, FINAL_MATCHER, extract_final_answer as extract_strict_final_answer


_ANSWER_TAG_RE = re.compile(r'<ANSWER>\s*(.*?)\s*</ANSWER>', re.I | re.S)
_FINAL_ANSWER_RE = re.compile(r'final\s+answer\s*:\s*', re.I)

_UNITS = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
    'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9,
    'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13,
    'fourteen': 14, 'fifteen': 15, 'sixteen': 16,
    'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
}
_TENS = {
    'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50,
    'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
}
_SCALES = {
    'thousand': 10 ** 3,
    'million': 10 ** 6,
    'billion': 10 ** 9,
    'trillion': 10 ** 12,
}
_NUMBER_WORDS = (
    set(_UNITS) | set(_TENS) | set(_SCALES)
    | {'hundred', 'and', 'point', 'minus', 'negative'}
)
_NUMBER_WORD_RE = re.compile(
    r'(?<!\w)(?:' + '|'.join(sorted(_NUMBER_WORDS, key=len, reverse=True))
    + r')(?:[\s-]+(?:'
    + '|'.join(sorted(_NUMBER_WORDS, key=len, reverse=True))
    + r'))*(?!\w)',
    re.I,
)
_NUMBER_TOKEN = (
    r'[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)'
    r'(?:[eE][+-]?\d+)?'
)
_NUMBER_TOKEN_RE = re.compile(r'(?<![\w.])' + _NUMBER_TOKEN + r'(?![\w.])')
_POWER_TEN_RE = re.compile(
    r'(?<![\w.])(' + _NUMBER_TOKEN + r')\s*(?:×|x|\*)\s*'
    r'10\s*(?:\^|\*\*)\s*([+-]?\d+)(?![\w.])',
    re.I,
)
_TEN_POWER_RE = re.compile(
    r'(?<![\w.])10\s*(?:\^|\*\*)\s*([+-]?\d+)(?![\w.])',
    re.I,
)
_DIGIT_SCALE_RE = re.compile(
    r'(?<![\w.])(' + _NUMBER_TOKEN + r')\s+'
    r'(thousand|million|billion|trillion)(?!\w)',
    re.I,
)


def extract_final_answer(text):
    """Return the explicit final answer, or the raw response when unmarked."""
    response = str(text or '').replace('\r\n', '\n').replace('\r', '\n')

    tagged = list(_ANSWER_TAG_RE.finditer(response))
    markers = list(_FINAL_ANSWER_RE.finditer(response))
    if tagged and (not markers or tagged[-1].start() > markers[-1].start()):
        return tagged[-1].group(1).strip()
    if not markers:
        return response.strip()

    tail = response[markers[-1].end():]
    for line in tail.split('\n'):
        answer = line.strip()
        if answer:
            return answer
    return ''


def _canonical_decimal(value):
    try:
        number = Decimal(str(value).replace(',', ''))
    except (InvalidOperation, ValueError):
        return None
    if not number.is_finite():
        return None
    # Generated text is untrusted; avoid materialising pathological exponents.
    if number != 0 and abs(number.adjusted()) > 1000:
        return None
    if number == 0:
        return '0'
    rendered = format(number, 'f')
    if '.' in rendered:
        rendered = rendered.rstrip('0').rstrip('.')
    return rendered


def _parse_integer_words(words):
    total = 0
    current = 0
    saw_number = False
    for word in words:
        if word == 'and':
            continue
        if word in _UNITS:
            current += _UNITS[word]
            saw_number = True
        elif word in _TENS:
            current += _TENS[word]
            saw_number = True
        elif word == 'hundred':
            current = max(current, 1) * 100
            saw_number = True
        elif word in _SCALES:
            total += max(current, 1) * _SCALES[word]
            current = 0
            saw_number = True
        else:
            return None
    return total + current if saw_number else None


def _parse_number_words(phrase):
    words = phrase.lower().replace('-', ' ').split()
    sign = 1
    if words and words[0] in ('minus', 'negative'):
        sign = -1
        words = words[1:]
    if not words:
        return None

    multiplier = 1
    if 'point' in words and words[-1] in _SCALES:
        multiplier = _SCALES[words[-1]]
        words = words[:-1]

    if 'point' not in words:
        integer = _parse_integer_words(words)
        return None if integer is None else Decimal(sign * integer)

    point = words.index('point')
    integer_words = words[:point]
    fractional_words = [word for word in words[point + 1:] if word != 'and']
    integer = _parse_integer_words(integer_words) if integer_words else 0
    if integer is None or not fractional_words:
        return None
    if any(word not in _UNITS or _UNITS[word] > 9 for word in fractional_words):
        return None
    fraction = ''.join(str(_UNITS[word]) for word in fractional_words)
    return Decimal(sign) * Decimal(f'{integer}.{fraction}') * multiplier


def _replace_number_words(match):
    number = _parse_number_words(match.group(0))
    canonical = _canonical_decimal(number) if number is not None else None
    return canonical if canonical is not None else match.group(0)


def canonicalize_numeric_text(text):
    """Canonicalize common equivalent numeric forms inside arbitrary text."""
    value = clean_str(text)

    def replace_power(match):
        try:
            exponent = int(match.group(2))
            if abs(exponent) > 1000:
                return match.group(0)
            number = Decimal(match.group(1).replace(',', '')) * (
                Decimal(10) ** exponent
            )
        except (InvalidOperation, ValueError):
            return match.group(0)
        return _canonical_decimal(number) or match.group(0)

    def replace_ten_power(match):
        exponent = int(match.group(1))
        if abs(exponent) > 1000:
            return match.group(0)
        try:
            number = Decimal(10) ** exponent
        except InvalidOperation:
            return match.group(0)
        return _canonical_decimal(number) or match.group(0)

    def replace_scale(match):
        try:
            number = Decimal(match.group(1).replace(',', '')) * Decimal(
                _SCALES[match.group(2).lower()]
            )
        except (InvalidOperation, ValueError):
            return match.group(0)
        return _canonical_decimal(number) or match.group(0)

    value = _POWER_TEN_RE.sub(replace_power, value)
    value = _TEN_POWER_RE.sub(replace_ten_power, value)
    value = _DIGIT_SCALE_RE.sub(replace_scale, value)
    value = _NUMBER_TOKEN_RE.sub(
        lambda match: _canonical_decimal(match.group(0)) or match.group(0),
        value,
    )
    value = _NUMBER_WORD_RE.sub(_replace_number_words, value)
    value = re.sub(r'(?<=\d)\s*%', ' percent', value)
    value = re.sub(r'\bper\s+cent\b', 'percent', value)
    return ' '.join(value.split())


def _contains_numeric_expression(text):
    if _NUMBER_TOKEN_RE.search(text) or _POWER_TEN_RE.search(text):
        return True
    return any(
        _parse_number_words(match.group(0)) is not None
        for match in _NUMBER_WORD_RE.finditer(text)
    )


def answer_matches(answer_text, reference):
    """Match text by TrustRAG containment plus equivalent numeric forms."""
    answer = clean_str(answer_text)
    expected = clean_str(reference)
    if not expected:
        return False

    if not _contains_numeric_expression(expected):
        return expected in answer

    answer = canonicalize_numeric_text(answer)
    expected = canonicalize_numeric_text(expected)
    return re.search(
        r'(?<![\w.+-])' + re.escape(expected) + r'(?![\w.])', answer
    ) is not None


def match_generated_answer(raw_answer, reference, matcher=FINAL_MATCHER):
    """Apply one explicitly selected evaluation protocol to generated text."""
    if matcher == FINAL_MATCHER:
        expected = clean_str(reference)
        return bool(expected) and expected in clean_str(extract_strict_final_answer(raw_answer))
    if matcher == "trust_rag_contains":
        expected = clean_str(reference)
        return bool(expected) and expected in clean_str(raw_answer)
    if matcher == "enhanced_final_answer":
        return answer_matches(extract_final_answer(raw_answer), reference)
    raise ValueError(f"Unsupported answer matcher: {matcher!r}")
