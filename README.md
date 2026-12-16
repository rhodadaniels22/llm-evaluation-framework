# LLM Evaluation Framework

**Reproducible evaluation and regression testing for LLM-powered applications.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![Runtime dependencies](https://img.shields.io/badge/runtime%20dependencies-0-64748b) ![Local tests](https://img.shields.io/badge/local%20tests-48%20passed-238636)

A useful evaluation harness should make it possible to change a model, prompt, or application component and find out what broke. It should also distinguish a bad answer from a failed request. Otherwise, a single score can hide the operational problems that matter most.

This repository takes an offline-first approach: versioned datasets, explicit scoring contracts, replayable model responses, and quality gates that can run in CI without API credentials. Live provider adapters use the same evaluation path as the offline fixtures.

This is a standalone companion to the **AI Systems — From Prototype to Production** engineering series.

## Architecture

![Evaluation architecture](assets/architecture.svg)

The evaluation runner owns the execution loop, not the scoring logic or the model client. Providers implement a small `generate(case) -> Response` interface; metrics consume a case and a text response. Reports capture the dataset fingerprint, provider, model, scoring outcomes and latency. The regression gate checks that two reports are comparable before evaluating changes.

## Features

- Validated JSON datasets with explicit version, unique case IDs, tags and per-case thresholds.
- Four deterministic metrics: normalized exact match, token F1, phrase coverage and strict JSON value/type matching.
- Offline replay provider and optional OpenAI, Anthropic (Claude), and Gemini REST adapters.
- Separate pass, fail and execution-error outcomes; errors remain in the pass-rate denominator.
- Provider request timeouts, opt-in bounded retries and explicit live-call authorization.
- JSON reports with aggregate and per-tag statistics, latency, reported token usage and output hashes.
- Baseline comparison with case-level regressions and improvements.
- CI-friendly exit codes and a workflow that uses only offline fixtures.

## Quick start

Python 3.10 or later is required. No runtime packages or API keys are needed for offline evaluation. The commands below run directly from the repository root.

```bash
python -m unittest discover -s tests -v
python -m llm_eval run --dataset examples/dataset.json --fixtures examples/baseline.json --output reports/local-baseline.json
python -m llm_eval run --dataset examples/dataset.json --fixtures examples/candidate.json --output reports/local-candidate.json
python -m llm_eval compare --baseline reports/local-baseline.json --candidate reports/local-candidate.json
```

Optionally install the command-line package in a virtual environment:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
llm-eval --help
```

Editable installation may fetch setuptools; running the module directly does not require this step.

## Verified offline example

The supplied dataset has ten hand-written tasks. Three synthetic response fixtures illustrate a baseline, an improvement, and a regression.

| Fixture | Passed | Failed | Errors | Pass rate | 80% quality gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline | 8 | 2 | 0 | 80% | Pass |
| Candidate | 10 | 0 | 0 | 100% | Pass |
| Regressed | 7 | 3 | 0 | 70% | Fail |

Comparing the baseline against the candidate identifies improvements in structured JSON and instruction adherence. Comparing the candidate against the regressed fixture identifies three failed cases and returns a nonzero exit code.

These are **synthetic replay results**, not benchmark scores for commercial models or evidence of an actual model improvement. See the [verification notes](VERIFICATION.md) and [sample reports](reports/).

## Dataset format

```json
{
  "version": "1.0",
  "cases": [
    {
      "id": "http-status",
      "prompt": "Which HTTP status code means Not Found? Return only the number.",
      "expected": "404",
      "metric": "exact_match",
      "threshold": 1.0,
      "tags": ["engineering"]
    }
  ]
}
```

A replay file maps each case ID to its simulated response text, for example `{"http-status": "404"}`. The provider receives a case object, but the built-in live adapters send only its prompt. Custom providers must not use expected answers when generating real evaluation responses.

### Metrics

| Metric | Expected value | Scoring |
| --- | --- | --- |
| `exact_match` | Text | 1 when Unicode-normalized, case-folded and whitespace-normalized strings match; otherwise 0 |
| `token_f1` | Text | Multiset token overlap F1; punctuation is ignored by tokenization |
| `contains_all` | List of phrases | Fraction of reference phrases present at token boundaries |
| `json_contract` | JSON object | 1 for exact recursive value/type match, with no missing or extra keys; otherwise 0 |

The JSON metric is intentionally strict and is not a general JSON Schema validator. The text metrics cannot establish factual correctness, safety, or semantic equivalence. For subjective tasks, use human-reviewed rubrics and separately validated evaluators.

## Quality gates and baseline comparison

```bash
python -m llm_eval run --dataset examples/dataset.json --fixtures examples/candidate.json --output reports/local-candidate.json --min-pass-rate 0.9 --max-errors 0
python -m llm_eval compare --baseline reports/baseline.json --candidate reports/local-candidate.json --max-drop 0.02
```

`--max-drop` is an absolute fraction (0.02 = two percentage points). Comparison requires the same dataset fingerprint, framework/report schema versions and case scoring contracts. A candidate with execution errors fails comparison even if the aggregate pass rate improves. A different model is allowed: comparison across model configurations is a core use case.

Exit codes: `0` gate passed; `1` gate failed; `2` invalid input or configuration. Unexpected programming errors may also terminate execution with a nonzero code. Reports are written even when a quality gate fails.

## Live model adapters

Choose a text-capable model ID available to your account. Supply the API key using your shell or CI secret manager; `.env.example` is documentation and is not automatically loaded. Live calls can incur costs and transmit prompts to third parties. The CLI requires `--allow-live` to make such calls.

```bash
# Set OPENAI_API_KEY in your environment first.
python -m llm_eval run --dataset examples/dataset.json --provider openai --model YOUR_MODEL_ID --allow-live --output reports/live-openai.json
# Set ANTHROPIC_API_KEY first.
python -m llm_eval run --dataset examples/dataset.json --provider anthropic --model YOUR_MODEL_ID --allow-live --output reports/live-claude.json
# Set GEMINI_API_KEY first.
python -m llm_eval run --dataset examples/dataset.json --provider gemini --model YOUR_MODEL_ID --allow-live --output reports/live-gemini.json
```

The adapters are tested using mocked HTTP responses, not real credentials. Model compatibility and real-world API behavior require integration testing. The Anthropic API version can be overridden via `ANTHROPIC_API_VERSION`. Timeout is a socket timeout rather than a strict total wall-clock deadline. Retries default to zero because repeated requests may incur additional charges. Reported token counts are provider-specific and may omit reasoning, caching or retry consumption. No dollar-cost estimate is implied.

## Repository layout

```text
llm-evaluation-framework/
├── llm_eval/
│   ├── dataset.py
│   ├── metrics.py
│   ├── providers.py
│   ├── runner.py
│   └── cli.py
├── examples/             # versioned cases and replay fixtures
├── tests/                # unit and CLI tests
├── reports/              # sample JSON and local test results
├── docs/                 # architecture and evaluation design
├── assets/               # editable reference architecture
├── .github/workflows/    # offline CI and regression gates
├── pyproject.toml
└── README.md
```

## Privacy and operational boundaries

Raw model outputs are excluded from reports unless `--include-outputs` is selected. Reports still contain identifiers, tags and output hashes; hashes do not anonymize sensitive or low-entropy text. Never commit credentials, sensitive datasets or live response reports. The built-in HTTP adapters do not follow redirects and do not record error response bodies. There is no distributed scheduling, semantic judge, tracing platform or service UI in this release.

## Documentation

- [Architecture and design decisions](docs/architecture.md)
- [Evaluation methodology](docs/evaluation.md)
- [Verification report](VERIFICATION.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

Provider API references: [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), [Claude Messages](https://platform.claude.com/docs/en/api/messages/create), [Gemini generateContent](https://ai.google.dev/api/generate-content).

A software license has not yet been selected. No open-source license is implied by public availability.
