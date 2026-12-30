# V8 local benchmark

V8 answered **33 of 42 supported questions** and cited the expected section
in **26 of those 33 answers**. It retained all 19 exact matches from V7.
Both runs used the same fine-tuned Q4_K_M model and the same
[50 questions](../eval/eval_questions.json). This compares two retrieval and
answer-selection pipelines, not a base model against a fine-tuned one.

| Measure | V7 | V8 |
|---|---:|---:|
| Expected page in the first five results | 40/42 (95.24%) | 40/42 (95.24%) |
| Answer coverage | 32/42 (76.19%) | 33/42 (78.57%) |
| Exact section citation precision | 19/32 (59.38%) | 26/33 (78.79%) |
| Correct refusals on unsupported questions | 8/8 | 8/8 |
| Mean response time | 13.46 s | 6.39 s |
| 95th-percentile response time | 31.08 s | 23.13 s |

## How the run was scored

- Each request used live retrieval and the extractive application pipeline
  with evidence checks enabled. V8 ranked passages, searched sibling sections
  and verified a focused excerpt before trying slower fallbacks.
- Hit@5 uses the original five results only. The exact section appeared in
  those results for 26/42 questions. This is a separate measurement from the
  26 exact citations: sibling search can supply a different final source.
- Coverage counts non-refusals on supported questions. Citation precision
  requires the single **Source** field to match the reference section URL.
  URLs in code examples do not count. The older all-URL rule scored 25/33.
- Timing covers retrieval through final validation on local CPU, excluding
  model startup and UI rendering. V8 completed all 50 requests without
  execution errors. Median latency was 4.76 seconds.
- Both pipelines also refused all 40 negative calibration prompts. These
  were separate checks, not extra benchmark questions or unseen test data.

## Interpretation

V8 still refused nine supported questions and returned seven answers with
different citations. A different section may be relevant, and an exact URL
does not prove the explanation is correct. Human groundedness was not scored.
The benchmark informed development, so the results are not an independent
estimate of performance on new questions.

In separate spot checks, V8 confused hiding a route from OpenAPI with hiding
a query parameter and declined a question about mounting static files.

For a comparable run, use the [application pipeline](../src/rag_pipeline.py)
with live retrieval, not the cached generation runner. Record the first five
results, final answer, validation outcome and elapsed time for each question.
The [evaluation module](../eval/run_eval.py) defines the citation and coverage
metrics. Raw responses, model weights and caches are not included in Git.
