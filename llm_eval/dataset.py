"""Validated evaluation cases and stable dataset identity."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import math

METRICS = frozenset({'exact_match', 'token_f1', 'contains_all', 'json_contract'})

@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    expected: object
    metric: str
    threshold: float
    tags: tuple[str, ...] = ()

@dataclass(frozen=True)
class Dataset:
    version: str
    fingerprint: str
    cases: tuple[Case, ...]


def reject_constant(value):
    raise ValueError(f'non-finite JSON constant: {value}')


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def parse_json(text):
    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)


def load_dataset(path: str | Path) -> Dataset:
    raw = parse_json(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or set(raw) != {'version', 'cases'}:
        raise ValueError('dataset requires version and cases')
    version, rows = raw['version'], raw['cases']
    if not isinstance(version, str) or not version.strip() or not isinstance(rows, list) or not rows:
        raise ValueError('version and nonempty cases required')
    cases, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or not {'id','prompt','expected','metric'} <= row.keys() or row.keys() - {'id','prompt','expected','metric','threshold','tags'}:
            raise ValueError('invalid case fields')
        ident, prompt, expected, metric = (row[k] for k in ('id','prompt','expected','metric'))
        if not isinstance(ident, str) or not ident.strip() or ident in seen or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('unique nonempty id and prompt required')
        if not isinstance(metric, str) or metric not in METRICS:
            raise ValueError('unknown metric')
        threshold = row.get('threshold', 1.0)
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError('threshold must be in (0, 1]')
        if metric in ('exact_match','token_f1') and (not isinstance(expected,str) or not expected.strip()):
            raise ValueError('expected nonempty text')
        if metric == 'contains_all' and (not isinstance(expected,list) or not expected or any(not isinstance(x,str) or not x.strip() for x in expected)):
            raise ValueError('expected nonempty list of phrases')
        if metric == 'json_contract' and (not isinstance(expected,dict) or not expected):
            raise ValueError('expected nonempty JSON object')
        tags = row.get('tags', [])
        if not isinstance(tags,list) or any(not isinstance(x,str) or not x.strip() for x in tags) or len(set(tags)) != len(tags):
            raise ValueError('tags must be unique nonempty strings')
        seen.add(ident)
        cases.append(Case(ident,prompt,expected,metric,float(threshold),tuple(tags)))
    canonical = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(',',':'), allow_nan=False)
    return Dataset(version, sha256(canonical.encode()).hexdigest(), tuple(cases))
