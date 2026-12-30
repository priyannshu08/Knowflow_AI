# Regression test report

**189 tests passed** on Windows with Python 3.11.9 at revision `5281c82`
on 2026-12-30. The full run reported no failures, errors or skips.
`pip check` found no broken requirements in the project virtual environment.

## Reproduce the checks

From the repository root in PowerShell, with the project environment installed:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:GRADIO_ANALYTICS_ENABLED = "False"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests
```

The [test suite](../tests/) covers these areas:

| Area | Tests | Examples of behavior checked |
|---|---:|---|
| API client and dataset preparation | 90 | Request limits, evidence selection and dataset review |
| Ingestion, chunking and calibration | 20 | Documentation processing and evidence thresholds |
| Model selection, retrieval, pipeline and refusals | 51 | Sibling search, verification and rejection of unsupported examples |
| Citations, evaluation and reviews | 15 | Source URLs outside code, benchmark isolation and review scoring |
| Application, configuration and packaging | 13 | Gradio construction, feedback handling and bundle contents |

For changes to the application, retrieval, evaluation or packaging, the
following subset also passed independently (76 of the 189 tests):

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest `
  tests.test_app tests.test_models tests.test_retriever tests.test_pipeline `
  tests.test_citations tests.test_config tests.test_refusal `
  tests.test_eval_integrity tests.test_uploads
```

## What the results establish

These tests check software behavior, including failure paths. Some use fixtures
and mocked model responses. For example, the Gradio construction test does not
load model weights. Passing the suite does not measure answer accuracy, latency
or hosted deployment readiness. Use the [manual checklist](manual-verification.md)
to verify the active model, inspect a cited answer and check a refusal.
