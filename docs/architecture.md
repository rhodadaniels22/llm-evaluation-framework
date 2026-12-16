# Architecture and design decisions

## Execution flow

1. Load a validated dataset and compute a SHA-256 fingerprint of its canonical JSON representation.
2. For each case, request a text response from a provider and time generation plus scoring.
3. Apply the case-specific deterministic metric. Provider errors are recorded separately from quality failures.
4. Aggregate results, including errors in denominators, and export a JSON report.
5. Apply absolute quality gates or compare against an earlier report on the same scoring contract.

![Architecture](../assets/architecture.svg)

## Why replay first?

A change in a model response is not necessarily a change in evaluation code. Replaying known text makes metric, reporting and gate behavior testable independently. This reduces dependency on paid APIs and model nondeterminism. A replay fixture cannot tell us how a live model performs.

## Interfaces

`Case` holds the task and scoring reference; `Response` holds generated text and optional token counts. The provider protocol supplies `name`, `model`, and `generate(case)`. Built-in live adapters send only `case.prompt`. A custom provider should never inspect expected answers for generation. `score(case, answer)` is a separate deterministic function. The report schema has an explicit version; baseline comparisons also require the same framework version and dataset hash.

## Failure policy

Expected provider failures are categorized with sanitized error codes. Unknown programming errors propagate instead of becoming a low-quality response. Retriable HTTP status codes and network errors support a bounded retry policy with backoff; retries are opt-in. The runner is sequential. Parallel execution, rate-limit coordination and strict end-to-end deadlines are future extensions, not implemented features.

## Trust boundaries

Evaluation datasets and model outputs are untrusted input. JSON parsing rejects duplicate keys and named non-finite constants; schema checks reject invalid fields. Credentials stay in the environment and requests go to fixed provider endpoints. No live request is sent by default. Report consumers should treat reports as local, trusted artifacts; they are not signed or tamper-resistant.
