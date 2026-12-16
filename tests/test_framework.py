import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from llm_eval.dataset import Case, load_dataset, parse_json
from llm_eval.metrics import score
from llm_eval.providers import ReplayProvider, RestProvider, Response, ProviderError
from llm_eval.runner import evaluate, compare, gate
from llm_eval.cli import main
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / 'examples'

def case(metric, expected, threshold=1):
    return Case('one','test prompt',expected,metric,threshold)

class DatasetTests(unittest.TestCase):
    def modify(self, fn):
        data = json.loads((EX/'dataset.json').read_text())
        fn(data)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'dataset.json'; p.write_text(json.dumps(data))
            return load_dataset(p)
    def test_load(self):
        self.assertEqual(len(load_dataset(EX/'dataset.json').cases),10)
    def test_fingerprint_stable(self):
        self.assertEqual(self.modify(lambda d: None).fingerprint,load_dataset(EX/'dataset.json').fingerprint)
    def test_fingerprint_changes(self):
        self.assertNotEqual(self.modify(lambda d:d['cases'][0].update(prompt='different')).fingerprint,load_dataset(EX/'dataset.json').fingerprint)
    def test_duplicate_ids(self):
        with self.assertRaises(ValueError): self.modify(lambda d:d['cases'].append(d['cases'][0]))
    def test_bad_metric(self):
        with self.assertRaises(ValueError): self.modify(lambda d:d['cases'][0].update(metric='bad'))
    def test_boolean_threshold(self):
        with self.assertRaises(ValueError): self.modify(lambda d:d['cases'][0].update(threshold=True))
    def test_empty_dataset(self):
        with self.assertRaises(ValueError): self.modify(lambda d:d.update(cases=[]))
    def test_duplicate_json_keys(self):
        with self.assertRaises(ValueError): parse_json('{"a":1,"a":2}')
    def test_nonfinite_json(self):
        with self.assertRaises(ValueError): parse_json('NaN')
    def test_invalid_expected(self):
        with self.assertRaises(ValueError): self.modify(lambda d:d['cases'][0].update(expected=[]))

class MetricTests(unittest.TestCase):
    def test_exact_normalization(self): self.assertEqual(score(case('exact_match','Tokyo'), '  TOKYO\n'),1)
    def test_exact_wrong(self): self.assertEqual(score(case('exact_match','Tokyo'),'Kyoto'),0)
    def test_f1_repeated_tokens(self): self.assertAlmostEqual(score(case('token_f1','a a b'),'a b'),.8)
    def test_f1_disjoint(self): self.assertEqual(score(case('token_f1','a'),'b'),0)
    def test_phrase_boundary(self): self.assertEqual(score(case('contains_all',['cat']),'concatenate'),0)
    def test_phrase_partial(self): self.assertEqual(score(case('contains_all',['red fox','blue sky']),'Red fox'),.5)
    def test_json_key_order(self): self.assertEqual(score(case('json_contract',{'a':1,'b':False}),' {"b": false, "a": 1} '),1)
    def test_json_strict_type(self): self.assertEqual(score(case('json_contract',{'a':1}),' {"a": true} '),0)
    def test_json_extra_key(self): self.assertEqual(score(case('json_contract',{'a':1}),' {"a":1,"b":2} '),0)
    def test_json_invalid(self): self.assertEqual(score(case('json_contract',{'a':1}),'not json'),0)
    def test_json_duplicate(self): self.assertEqual(score(case('json_contract',{'a':1}),' {"a":0,"a":1} '),0)

