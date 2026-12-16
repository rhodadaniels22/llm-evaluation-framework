"""Evaluation results, conservative gates and comparable baselines."""
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from statistics import mean
from time import perf_counter
import math
from . import __version__
from .metrics import score
from .providers import ProviderError


def evaluate(dataset, provider, *, include_outputs=False):
    results = []
    for case in dataset.cases:
        start = perf_counter()
        row = {'id':case.id,'metric':case.metric,'threshold':case.threshold,'tags':list(case.tags)}
        try:
            response = provider.generate(case)
            value = score(case,response.text)
            row.update(status='pass' if value >= case.threshold else 'fail', score=value,
                       input_tokens=response.input_tokens,output_tokens=response.output_tokens,
                       output_sha256=sha256(response.text.encode()).hexdigest())
            if include_outputs:
                row['output'] = response.text
        except ProviderError as exc:
            row.update(status='error',score=None,error=exc.code,input_tokens=None,output_tokens=None)
        row['latency_ms'] = round((perf_counter()-start)*1000,3)
        results.append(row)
    return {'schema_version':1,'framework_version':__version__, 'created_at':datetime.now(timezone.utc).isoformat(),
            'dataset_version':dataset.version,'dataset_sha256':dataset.fingerprint,'provider':provider.name,'model':provider.model,
            'summary':summarize(results),'cases':results}


def summarize(rows):
    n = len(rows)
    if not n:
        raise ValueError('empty evaluation')
    counts = {k:sum(r['status']==k for r in rows) for k in ('pass','fail','error')}
    latencies = sorted(r['latency_ms'] for r in rows)
    groups = defaultdict(list)
    for row in rows:
        for tag in row['tags']:
            groups[tag].append(row['status']=='pass')
    # Unknown usage must not be counted as zero.
    def total(field):
        values = [r[field] for r in rows]
        return sum(values) if all(v is not None for v in values) else None
    return {'total':n,**counts,'pass_rate':counts['pass']/n,'mean_score_all':sum(r['score'] or 0 for r in rows)/n,
            'mean_latency_ms':round(mean(latencies),3),'p95_latency_ms':latencies[math.ceil(.95*n)-1],
            'input_tokens':total('input_tokens'),'output_tokens':total('output_tokens'),
            'by_tag':{k:{'total':len(v),'pass_rate':sum(v)/len(v)} for k,v in sorted(groups.items())}}


def gate(report, *, min_pass_rate=.8, max_errors=0):
    if not math.isfinite(min_pass_rate) or not 0 <= min_pass_rate <= 1 or max_errors < 0:
        raise ValueError('invalid gate limits')
    summary = report['summary']
    return summary['pass_rate'] >= min_pass_rate and summary['error'] <= max_errors


def compare(baseline, candidate, *, max_drop=0.0):
    if not math.isfinite(max_drop) or not 0 <= max_drop <= 1:
        raise ValueError('max drop must be between zero and one')
    for key in ('schema_version','framework_version','dataset_sha256'):
        if baseline[key] != candidate[key]:
            raise ValueError(f'incomparable reports: {key}')
    def index(report):
        rows = report['cases']
        indexed = {r['id']:r for r in rows}
        if len(indexed) != len(rows) or not rows:
            raise ValueError('invalid case IDs')
        for r in rows:
            if r['status'] not in ('pass','fail','error'):
                raise ValueError('invalid case status')
        return indexed
    a,b = index(baseline),index(candidate)
    if a.keys() != b.keys() or any((a[k]['metric'],a[k]['threshold']) != (b[k]['metric'],b[k]['threshold']) for k in a):
        raise ValueError('incomparable case contracts')
    old = sum(r['status']=='pass' for r in a.values())/len(a)
    new = sum(r['status']=='pass' for r in b.values())/len(b)
    errors = sum(r['status']=='error' for r in b.values())
    return {'baseline_pass_rate':old,'candidate_pass_rate':new,'delta':new-old,
            'regressions':[k for k in sorted(a) if a[k]['status']=='pass' and b[k]['status']!='pass'],
            'improvements':[k for k in sorted(a) if a[k]['status']!='pass' and b[k]['status']=='pass'],
            'candidate_errors':errors,'gate_passed':new-old >= -max_drop-1e-12 and errors==0}
