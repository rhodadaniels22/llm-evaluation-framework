"""Deterministic reference-based scoring; no claim of semantic truth."""
from collections import Counter
import re
import unicodedata
from .dataset import Case, parse_json


def normalize(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def tokens(text: str) -> list[str]:
    return re.findall(r'\w+', normalize(text))


def typed_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(typed_equal(x,y) for x,y in zip(a,b))
    return a == b


def score(case: Case, answer: str) -> float:
    if case.metric == 'exact_match':
        return float(normalize(answer) == normalize(case.expected))
    if case.metric == 'token_f1':
        a, b = Counter(tokens(answer)), Counter(tokens(case.expected))
        overlap = sum((a & b).values())
        total = sum(a.values()) + sum(b.values())
        return 2 * overlap / total if total else 0.0
    if case.metric == 'contains_all':
        # Token-boundary phrase matching, not substring matching.
        body = ' ' + ' '.join(tokens(answer)) + ' '
        phrases = [' '.join(tokens(p)) for p in case.expected]
        return sum(bool(p) and (' ' + p + ' ') in body for p in phrases) / len(phrases)
    if case.metric == 'json_contract':
        try:
            result = parse_json(answer)
        except (ValueError, RecursionError):
            return 0.0
        return float(typed_equal(result, case.expected))
    raise ValueError('unsupported metric')
