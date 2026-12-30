# KnowFlow AI

**Ask a FastAPI question, inspect a working example, and follow the citation
back to the official documentation.**

KnowFlow AI is a local Gradio application that combines keyword and semantic
search with a quantized Qwen2.5-1.5B model. It runs on CPU without a paid API.
When the evidence checks fail, it returns `Not found in the docs`.

[Run locally](#run-locally) · [Architecture](#architecture) · [Benchmark](docs/benchmark.md) · [Training](docs/training.md) · [Tests](docs/testing.md)

## What an answer looks like

Try **How is a GET path operation declared with a decorator?** Check that the
answer shows `@app.get(...)` above the handler and links to the section that
explains the decorator. The UI distinguishes the **Cited** section from
**Retrieved only** results. It displays code separately and labels generated
explanations so you can tell them apart from documentation excerpts.

## Local benchmark

V8 returned **33 answers to 42 supported questions**. Of those answers, **26
cited the expected section**, up from 19 in V7. Both runs used the same
fine-tuned model and the same [50 questions](eval/eval_questions.json).

| Metric | V7 | V8 |
|---|---:|---:|
| Expected page in the first five results | 95.24% (40/42) | 95.24% (40/42) |
| Answer coverage | 76.19% (32/42) | 78.57% (33/42) |
| Exact section citation precision | 59.38% (19/32) | 78.79% (26/33) |
| Correct refusals | 8/8 | 8/8 |
| Mean response time, including retrieval | 13.46 s | 6.39 s |
| 95th-percentile response time | 31.08 s | 23.13 s |

Coverage counts answers, not correct answers. Citation precision compares the
**Source** field with one reference URL, ignoring links inside code. Both
pipelines also refused all 40 negative calibration prompts. These are separate
from the 50 benchmark questions.

The benchmark informed development. Human reviewers have not scored answer
quality. In separate checks, V8 confused hiding a route from OpenAPI with
hiding a query parameter and refused a question about mounting static files.
See the [benchmark report](docs/benchmark.md) for scoring and limitations.

## Architecture

```mermaid
flowchart TD
    Docs[FastAPI Markdown and included source files] --> Chunks[Sections with code and source URLs]
    Chunks --> Dense[BGE embeddings and Chroma]
    Chunks --> Sparse[BM25 keyword index]
    UI[Gradio question] --> Dense
    UI --> Sparse
    Dense --> Fusion[Reciprocal rank fusion]
    Sparse --> Fusion
    Fusion --> Evidence[Evidence checks]
    Fusion --> V8[Optional MiniLM ranking and sibling search]
    V8 --> Evidence
    Evidence -->|Supported| Model[Local Qwen selection and verification]
    Evidence -->|Insufficient| Refuse[Not found in the docs]
    Model --> Validate[Validate source, explanation and example]
    Validate -->|Pass| Answer[Answer with section citation]
    Validate -->|Fail| Refuse
```

1. **Ingest.** Resolve code includes before splitting the official docs by
   heading. The benchmark index contained 2,221 chunks from 156 English pages.
2. **Retrieve.** [Hybrid search](src/retriever.py) combines BGE cosine
   similarity and BM25 ranks. V8 reranks short passages with MiniLM and
   searches related sections on retrieved pages while keeping full examples.
3. **Check evidence.** The [evidence gate](src/evidence.py) uses thresholds
   calibrated separately from the benchmark. Ranking alone does not authorize
   an answer.
4. **Answer.** The [pipeline](src/rag_pipeline.py) tries to verify a relevant
   excerpt. V8 can fall back to a short generated explanation. The application
   takes code and citations from the original source. Conceptual answers can
   omit code. The application does not execute retrieved code.

## Run locally

**Start with the base model on a fresh clone.** Git does not include model
weights, the documentation index, training data or caches. The first setup
needs internet access. The optional V8 setup requires additional local files.

### Windows setup

Use PowerShell from the repository root. The tested environment was Windows
x64 with Python 3.11.9. Skip environment creation if you already have the
project virtual environment.

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --only-binary=:all: -r requirements.txt -r requirements-gguf.txt
& $python -m pip check
```

The GGUF requirements use a prebuilt CPU wheel. If a matching wheel is
unavailable, check the Python version and platform before proceeding.

### Prepare the base model and index

Run these commands for a new installation. Skip them if you already have a
verified model, index and calibration for the same documentation snapshot.
Rebuilding with a different source revision can change benchmark results.

```powershell
& $python -m src.models
& $python -m src.ingest --download --validate-urls 10
& $python -m src.retriever --build
& $python -m eval.calibrate --build
```

The base model is `Qwen/Qwen2.5-1.5B-Instruct-GGUF` in Q4_K_M format.
Ingestion records the source revision. To select a specific FastAPI revision
on a new installation, pass `--revision <commit-sha>` to the ingestion command.

### Launch Gradio

In a fresh PowerShell session, explicitly select the base model:

```powershell
$env:USE_FINETUNED_MODEL = "false"
```

For V8, use the [optional V8 variables](#optional-v8-configuration) instead.
Without an explicit choice, the app attempts the fine-tuned model first and
can fall back to the base model. Launch either configuration with:

```powershell
$env:PORT = "7861"
$env:GRADIO_SERVER_NAME = "127.0.0.1"
$env:GRADIO_ANALYTICS_ENABLED = "False"
.\.venv\Scripts\python.exe -B -m app.app
```

Open <http://127.0.0.1:7861>, submit a question and check the active model
label. Keep the terminal open. Stop the server with `Ctrl+C`.

### Optional V8 configuration

Use the [verified fine-tuned GGUF](docs/training.md) and a local copy of
`cross-encoder/ms-marco-MiniLM-L-2-v2` under `data/cache/ms-marco-MiniLM-L-2-v2`.
The BGE embedding model must already be cached for offline use. Set these
variables in the same PowerShell session as the launch command:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:MODEL_PATH = (Resolve-Path ".\models\finetuned\knowflow-q4_k_m.gguf").Path
$env:USE_FINETUNED_MODEL = "true"
$env:USE_PASSAGE_RANKING = "true"
$env:USE_HIERARCHICAL_RETRIEVAL = "true"
$env:USE_GROUNDED_FALLBACK = "true"
$env:USE_SECTION_RANKING = "false"
$env:USE_RERANKER = "false"
```

Passage ranking includes MiniLM. `USE_RERANKER` controls a separate,
incompatible reranker. Follow the [manual checklist](docs/manual-verification.md)
to verify the model checksum, cited example and refusal behavior.

## Dataset and fine-tuning

The training workflow used **900 reviewed examples**: 746 training and 154
validation. Of the 900, 565 were human-approved and 335 were AI-reviewed.
The expanded training corpus is separate from the application's search index.

QLoRA training completed two epochs and 188 optimizer steps on a Kaggle T4.
Validation loss fell from 0.6183 at step 50 to 0.4752 at completion. A separate
CPU session merged the adapter and exported a standalone Q4_K_M GGUF.

See the [training and export report](docs/training.md) for settings, artifact
hashes and reproduction limits. The [dataset generator](training/generate_dataset.py)
and [training notebook](training/finetune_qlora.ipynb) are not required for
local inference.

## Testing and evaluation

The [regression report](docs/testing.md) records **189 passing tests** and
a clean dependency check. To run the suite:

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests
```

The [generation evaluation runner](eval/run_eval.py) measures raw generation
and applies validation separately. It reads `FINETUNED_MODEL_PATH`, not the
app's `MODEL_PATH`. It does not reproduce the live V8 application benchmark.
The [negative-question review](eval/negative_review.md) explains why the eight
unsupported questions were included.

## Privacy and deployment

The [Gradio app](app/app.py) runs locally without a public tunnel. Explicit
thumbs feedback stores the question, answer, rating, timestamp and source
metadata in `app/feedback.db`. Redaction is limited. Do not enter secrets or
sensitive information.

Public hosting is deferred. The [deployment template](deployment/README.md)
and [packaging scripts](scripts/) are optional. The upload utility previews
files by default. Review source and model licenses before redistributing
documentation, datasets or weights.
