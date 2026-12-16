# Evaluation methodology

## Build representative datasets

Start from product requirements. Include ordinary tasks, ambiguous inputs, unsupported requests and examples of known failures. Keep a held-out dataset for validation. Version changes to prompts, expected answers, thresholds and tags. A fingerprint prevents accidental comparisons across different dataset versions but does not prove that the dataset itself is representative.

## Measure the right outcomes

- Pass rate = passing cases / all cases, including errors.
- Mean score includes errors as zero; quality and execution errors remain separately visible.
- p95 uses nearest rank across end-to-end case timings. A ten-case sample is too small for a meaningful latency SLO.
- Token totals are reported only when all cases provide that count. They do not include unreported retry usage.
- Per-tag pass rates may overlap because one case can belong to several groups.

## Interpreting changes

The supplied fixtures demonstrate expected evaluation mechanics. The candidate fixes two known answers; the regressed fixture introduces three mistakes. An aggregate gate can still hide individual regressions; inspect the case-level differences and introduce critical-case policies where required. For live experiments use multiple runs, keep model and prompt configuration records, and consider statistical uncertainty. This version does not implement significance testing.

## Limitations of lexical metrics

Correct paraphrases may be penalized; answers with misleading context may match expected phrases. Strict JSON value matching is appropriate only where exact structure and values matter. Subjective evaluation requires a validated rubric, calibration against human reviewers and attention to bias. Do not use these metrics alone for safety-critical decisions.
