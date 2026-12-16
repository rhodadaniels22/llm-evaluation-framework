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

class ProviderTests(unittest.TestCase):
    def build(self,name,data):
        calls=[]
        def transport(*args):
            calls.append(args); return data
        with patch.dict(os.environ,{'OPENAI_API_KEY':'test','ANTHROPIC_API_KEY':'test','GEMINI_API_KEY':'test'}):
            p=RestProvider(name,'example-model',transport=transport)
        return p,calls
    def test_openai(self):
        p,calls=self.build('openai',{'choices':[{'message':{'content':'yes'},'finish_reason':'stop'}],'usage':{'prompt_tokens':5,'completion_tokens':2}})
        self.assertEqual(p.generate(case('exact_match','yes')),Response('yes',5,2))
        self.assertEqual(calls[0][2]['messages'][0]['content'],'test prompt')
        self.assertTrue(calls[0][0].endswith('/chat/completions'))
    def test_anthropic(self):
        p,calls=self.build('anthropic',{'content':[{'type':'text','text':'yes'}],'usage':{'input_tokens':4,'output_tokens':1},'stop_reason':'end_turn'})
        self.assertEqual(p.generate(case('exact_match','yes')),Response('yes',4,1))
        self.assertIn('anthropic-version',calls[0][1])
    def test_gemini(self):
        p,calls=self.build('gemini',{'candidates':[{'content':{'parts':[{'text':'private','thought':True},{'text':'yes'}]},'finishReason':'STOP'}],'usageMetadata':{'promptTokenCount':4,'candidatesTokenCount':1}})
        self.assertEqual(p.generate(case('exact_match','yes')),Response('yes',4,1))
        self.assertIn('x-goog-api-key',calls[0][1])
        self.assertNotIn('test',calls[0][0])
    def test_invalid_response(self):
        p,_=self.build('openai',{})
        with self.assertRaises(ProviderError): p.generate(case('exact_match','yes'))
    def test_truncated(self):
        p,_=self.build('openai',{'choices':[{'message':{'content':'yes'},'finish_reason':'length'}]})
        with self.assertRaises(ProviderError): p.generate(case('exact_match','yes'))
    def test_missing_key(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(ValueError): RestProvider('openai','model')
    def test_missing_replay(self):
        with self.assertRaises(ProviderError): ReplayProvider(EX/'baseline.json').generate(case('exact_match','yes'))
    def test_retry(self):
        p,_=self.build('openai',{})
        p.retries=1; p.sleep=lambda n:None
        attempts=[]
        def transport(*a):
            attempts.append(1)
            if len(attempts)==1: raise ProviderError('http_429',True)
            return {'choices':[{'message':{'content':'yes'}}]}
        p.transport=transport
        self.assertEqual(p.generate(case('exact_match','yes')).text,'yes')
        self.assertEqual(len(attempts),2)
    def test_no_retry_permanent(self):
        p,_=self.build('openai',{}); p.retries=2; attempts=[]
        def transport(*a):
            attempts.append(1); raise ProviderError('http_401')
        p.transport=transport
        with self.assertRaises(ProviderError): p.generate(case('exact_match','yes'))
        self.assertEqual(len(attempts),1)
    def test_response_usage_type(self):
        with self.assertRaises(ProviderError): Response('yes',True)
    def test_empty(self):
        with self.assertRaises(ProviderError): Response('  ')

class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.ds=load_dataset(EX/'dataset.json')
        self.base=evaluate(self.ds,ReplayProvider(EX/'baseline.json'))
        self.candidate=evaluate(self.ds,ReplayProvider(EX/'candidate.json'))
    def test_baseline_rate(self): self.assertEqual(self.base['summary']['pass_rate'],.8)
    def test_candidate_rate(self): self.assertEqual(self.candidate['summary']['pass_rate'],1)
    def test_missing_usage(self): self.assertIsNone(self.base['summary']['input_tokens'])
    def test_redaction(self): self.assertNotIn('output',self.base['cases'][0])
    def test_opt_in_output(self): self.assertIn('output',evaluate(self.ds,ReplayProvider(EX/'candidate.json'),include_outputs=True)['cases'][0])
    def test_error_denominator(self):
        p=ReplayProvider(EX/'candidate.json'); p.rows.pop('math')
        r=evaluate(self.ds,p); self.assertEqual(r['summary']['pass_rate'],.9); self.assertEqual(r['summary']['error'],1); self.assertFalse(gate(r))
    def test_tag_summary(self): self.assertEqual(self.base['summary']['by_tag']['structured']['pass_rate'],.5)
    def test_improvement(self): self.assertEqual(compare(self.base,self.candidate)['improvements'],['json2','policy'])
    def test_regression(self):
        r=evaluate(self.ds,ReplayProvider(EX/'regressed.json')); c=compare(self.candidate,r)
        self.assertFalse(c['gate_passed']); self.assertEqual(c['regressions'],['capital','math','sql'])
    def test_different_dataset(self):
        r=copy.deepcopy(self.candidate); r['dataset_sha256']='other'
        with self.assertRaises(ValueError): compare(self.base,r)
    def test_case_mismatch(self):
        r=copy.deepcopy(self.candidate); r['cases'].pop()
        with self.assertRaises(ValueError): compare(self.base,r)
    def test_nan_gate(self):
        with self.assertRaises(ValueError): gate(self.base,min_pass_rate=float('nan'))

class CliTests(unittest.TestCase):
    def run_quiet(self,args):
        with redirect_stdout(StringIO()),redirect_stderr(StringIO()): return main(args)
    def test_report_written(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'result.json'
            code=self.run_quiet(['run','--dataset',str(EX/'dataset.json'),'--fixtures',str(EX/'baseline.json'),'--output',str(path)])
            self.assertEqual(code,0); self.assertTrue(json.loads(path.read_text())['gate']['passed'])
    def test_gate_exit(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_quiet(['run','--dataset',str(EX/'dataset.json'),'--fixtures',str(EX/'baseline.json'),'--output',str(Path(d)/'r.json'),'--min-pass-rate','1']),1)
    def test_live_requires_opt_in(self):
        self.assertEqual(self.run_quiet(['run','--dataset',str(EX/'dataset.json'),'--provider','openai','--model','x','--output','unused.json']),2)
    def test_missing_dataset(self):
        self.assertEqual(self.run_quiet(['run','--dataset','not-present.json','--output','unused.json']),2)

if __name__=='__main__': unittest.main()
