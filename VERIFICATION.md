# Verification

Local verification was performed using Python 3.13.5. The source declares Python 3.10+ compatibility; the other supported versions are configured in CI but have not been executed here.

| Check | Result |
| --- | --- |
| Unit and CLI tests | 48 passed, 0 failed |
| Offline baseline quality gate | 80%, exit 0 |
| Offline candidate quality gate | 100%, exit 0 |
| Candidate vs. baseline | +20 percentage points, exit 0 |
| Intentionally regressed fixture | 70%, exit 1 |
| Regression vs. candidate | -30 percentage points, exit 1 |
| Live provider requests | Not executed; mocked request and response tests only |
| GitHub Actions | Configured, not run on GitHub |

See [test output](reports/test-results.txt), [baseline](reports/baseline.json), [candidate](reports/candidate.json), [comparison](reports/comparison.json) and [regression](reports/regression.json). Timing values describe the local replay harness only and are not model inference latency.
