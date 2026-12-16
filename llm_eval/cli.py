"""Command-line evaluation and regression checks."""
import argparse
import json
from pathlib import Path
import sys
from .dataset import load_dataset, parse_json
from .providers import ReplayProvider, RestProvider
from .runner import evaluate, gate, compare


def write_report(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='llm-eval',description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    run = sub.add_parser('run',help='evaluate a dataset')
    run.add_argument('--dataset',required=True)
    run.add_argument('--provider',choices=['replay','openai','anthropic','gemini'],default='replay')
    run.add_argument('--fixtures')
    run.add_argument('--model')
    run.add_argument('--output',required=True)
    run.add_argument('--min-pass-rate',type=float,default=.8)
    run.add_argument('--max-errors',type=int,default=0)
    run.add_argument('--timeout',type=float,default=30)
    run.add_argument('--retries',type=int,default=0)
    run.add_argument('--max-tokens',type=int,default=1024)
    run.add_argument('--include-outputs',action='store_true',help='opt in to potentially sensitive raw model outputs')
    run.add_argument('--allow-live',action='store_true',help='explicitly allow paid external model calls')
    comp = sub.add_parser('compare',help='compare two reports on the same dataset')
    comp.add_argument('--baseline',required=True)
    comp.add_argument('--candidate',required=True)
    comp.add_argument('--max-drop',type=float,default=0)
    comp.add_argument('--output')
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            dataset = load_dataset(args.dataset)
            # Validate gate before spending any API credits.
            gate({'summary':{'pass_rate':0,'error':0}},min_pass_rate=args.min_pass_rate,max_errors=args.max_errors)
            if args.provider == 'replay':
                if not args.fixtures:
                    raise ValueError('--fixtures required for replay')
                provider = ReplayProvider(args.fixtures)
            else:
                if not args.allow_live or not args.model:
                    raise ValueError('live evaluation requires --allow-live and --model')
                provider = RestProvider(args.provider,args.model,timeout=args.timeout,retries=args.retries,max_tokens=args.max_tokens)
            report = evaluate(dataset,provider,include_outputs=args.include_outputs)
            passed = gate(report,min_pass_rate=args.min_pass_rate,max_errors=args.max_errors)
            report['gate'] = {'min_pass_rate':args.min_pass_rate,'max_errors':args.max_errors,'passed':passed}
            write_report(args.output,report)
            print(json.dumps(report['summary'],indent=2))
            print('Gate: PASS' if passed else 'Gate: FAIL')
            return 0 if passed else 1
        result = compare(parse_json(Path(args.baseline).read_text(encoding='utf-8')),parse_json(Path(args.candidate).read_text(encoding='utf-8')),max_drop=args.max_drop)
        if args.output:
            write_report(args.output,result)
        print(json.dumps(result,indent=2))
        return 0 if result['gate_passed'] else 1
    except (ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        print(f'Configuration or report error ({type(exc).__name__}). Check input paths, schema and options.',file=sys.stderr)
        return 2

if __name__ == '__main__':
    sys.exit(main())
