# KnowFlow AI

**A local-first FastAPI documentation assistant with hybrid retrieval, evidence checks, and a cloud QLoRA training workflow.**

KnowFlow AI retrieves official documentation, uses a local model to select a prose
and Python-code excerpt, and validates the supporting section citation. Unsupported or invalid
outputs become `Not found in the docs`. It uses no paid services and makes no
automatic uploads. This directory is intentionally **not a Git repository**.

## Delivery Scope: Local Deployment

The current delivery target is the local Gradio application using the existing
base Qwen model to select documentation excerpts. Gradio is the local interface, not a future feature. Public
hosting, fine-tuned model export and full answer-quality evaluation remain future
work. The Kaggle QLoRA smoke run completed five optimizer steps on a T4 with
8 training and 2 validation examples, and saved its adapter. Full training still
requires the unfinished reviewed dataset; no answer-quality improvement is
claimed. The downloaded cloud archive passed local integrity and metadata checks;
see the [artifact verification](TEST_REPORT.md#kaggle-smoke-artifacts-verified-2026-11-10).
See the [Kaggle steps](MANUAL_CHECKLIST.md#kaggle-training-preparation-2026-11-10).

From Git Bash in the project root, with the existing models and index installed:

```bash
PORT=7861 GRADIO_SERVER_NAME=127.0.0.1 GRADIO_ANALYTICS_ENABLED=False USE_FINETUNED_MODEL=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/Scripts/python.exe -B -m app.app
```

Open http://127.0.0.1:7861 and leave the terminal running. If the port is occupied
by another application, use 7862. No public tunnel, API generation job, upload,
subscription or paid hosting is required. Offline mode requires the existing
cached embedding model and base GGUF. The app uses grammar-constrained selection
of whole, statically checked documentation examples, an explicit API-name filter,
and a separate model relevance check. Python assembles exact prose, code and
citation; the original evidence gate and response validator remain in force.
The model does not write new code in this mode. This avoids formatting failures
but does not prove semantic relevance. Supported questions may still be refused,
and broad questions can retrieve specialized examples.

Verified demonstration questions:
- How do I declare a reusable dependency in FastAPI?
- How do I declare an integer path parameter in FastAPI?

Their returned examples passed local FastAPI runtime checks. Query-default and
JSON/Pydantic body questions still refused in the final smoke check. These are
development checks, not a held-out answer-accuracy benchmark. The existing
evaluation runner defaults to its original generation mode. A separate opt-in
excerpt evaluation now covers the fixed 50 questions: full-system coverage is
14/42 supported questions, expected-section citation match is 6/14 returned
answers, and unsupported-question refusal is 8/8. These are not answer-accuracy
or human-groundedness measurements. See [excerpt results](eval/results_extractive.md).

The Hugging Face creation screen supplied on 2026-11-10 requires a paid plan for
Gradio/Docker Spaces. Earlier free CPU Basic deployment instructions below are
historical, not the current delivery path. Do not subscribe or enable billing.
Static Spaces cannot run this application's Python backend.

## Status and Scope

- Autonomous dataset continuation (audits dated 2026-11-14/15 UTC): **565 reviewed
  examples total**, including **565 compatible task-policy rows consolidated as
  451 train / 114 validation** and 0 legacy-policy rows kept separate. The latest
  work generated 99 candidates and approved 36 after AI source, distinctness,
  runtime and final-question retrieval review. No AI decision is labeled human
  approval. The consolidated dataset passes smoke admission but correctly fails
  the unchanged 900-row full-training gate; the project is not training-ready.
  [Dataset](data/experiments/official-integrations-v1/processed/reviewed_tasks_0243/fastapi_qa.jsonl),
  [provenance manifest](data/experiments/official-integrations-v1/processed/reviewed_tasks_0243/review_manifest.json),
  [progress audit](data/experiments/official-integrations-v1/processed/reviewed_tasks_0243/progress_report.json).
  **160 tests passed.** This continuation used 94 actual generation requests
  (91 HTTP200, one HTTP400, two transport failures). The ledger is at 243,
  including one retained diagnostic reservation that made no HTTP request.
  The final generator attempt was blocked before HTTP by the rolling-day token
  guard: 146,134/150,000 tokens accounted, insufficient for its next request.
  Saved cap20 is restored and locks are released. Older reservations expire
  naturally; no resets, billing changes, uploads, training or app promotion.
  Task proposals now have 2,048 output tokens included in the unchanged7,600
  total request bound. Invalid local task proposals are saved as rejected and
  skipped without approval; provider, quota and transport failures still stop.
  The following entries describe earlier stages, not current counts.

- Expanded official sources and live review (2026-11-13 session; live audit
  timestamps are 2026-11-14 UTC): staged 19 Pydantic 2.11.10 concept pages and
  17 Starlette 0.45.3 integration pages, with immutable source revisions, licenses
  and hashes, in `data/experiments/official-integrations-v1`. The active app/corpus
  is unchanged. The isolated index has 2,810 chunks, including 589 additions.
  Initial source screening found 315 code examples (1,575 theoretical task slots);
  actual heading preflight passed 191 examples (at most 955 slots), not reviewed
  questions or a guarantee of reaching the training target.
  The user confirmed free access and approved six new requests. All six were used:
  one rejected literal-newline quote, one HTTP400, one truncated completion, then
  three complete responses after limiting proposal batches to two questions.
  Four raw rows resulted. AI source/runtime/final-question retrieval review
  exported **two reviewed rows** and held two (duplicate behavior; missing WSGI
  dependencies). There are now **24 reviewed rows across separate exports**,
  not a merged training dataset. The new subset has 2 train / 0 validation and
  correctly fails cloud admission. **159 tests passed**.
  See [source report](data/experiments/official-integrations-v1/report.json),
  [retrieval preflight](data/experiments/official-integrations-v1/retrieval_preflight.json),
  [review verification](data/experiments/official-integrations-v1/processed/generated_evidence_tasks/verification_0148.json)
  and [current verification](TEST_REPORT.md#expanded-official-sources-and-live-review).
  Lifetime requests are 148; saved cap20 is restored. No requests remain in this
  allowance. No Git operations, paid services, uploads, training or app promotion
  occurred. Full training, export and final answer-quality evaluation remain open.

  Inspect the isolated generation plan without API requests:

  ```bash
  .venv/Scripts/python.exe -B -m training.generate_dataset --evidence-tasks --source-experiment data/experiments/official-integrations-v1 --plan-only
  ```

  Source-experiment mode verifies the staged corpus hash and runtime versions,
  keeps outputs separate, and still checks the active datasets for duplicates.
  Proposal requests now contain at most two questions; five categories remain
  possible across resumed batches. `API_MAX_ATTEMPTS=1` disables automatic retries;
  rejected HTTP responses are retained with key-redacted details under the API
  cache's `errors` directory. The original HTTP400 body was not retained, so its
  exact cause remains unknown. Existing frozen cloud bundles are not updated.
- Multi-question evidence policy (2026-11-13): opt-in `--evidence-tasks` permits
  one question per code/task category: implementation, input contract, response
  behavior, configuration and explicit error behavior. Categories are optional,
  not quotas. Questions must remain supported by the unchanged prose/code answer;
  strict proposals carry exact code quotes and reject repeated tasks and near
  paraphrases. Each final question independently retrieves five whole chunks.
  New rows remain **AI-review-required**, not automatically approved examples.
  Related pages, structural code and known companion-source variants form fixed
  split groups; groups touching held-out pages are excluded. Output/resume state
  is isolated in `generated_evidence_tasks`; older modes and exports are unchanged.
  Training preparation requires final-question/answer-bound alignment, distinctness,
  runtime and retrieval review records with report hashes and runtime versions.
  It rejects stale rewrites, cross-split families and mixed legacy/task exports.
  **150 tests passed**. The real offline plan has **93 eligible code examples**
  across 36 groups, with **465 theoretical task slots**, not verified questions.
  Even that ceiling is below the full-training target; the reviewed count remains
  **22**, and no API requests or new training rows were produced. See the
  [task policy audit](data/processed/evidence_tasks_plan.json) and
  [verification](TEST_REPORT.md#multi-question-evidence-policy-2026-11-13).

  ```bash
  .venv/Scripts/python.exe -B -m training.generate_dataset --evidence-tasks --plan-only
  ```

  This command is offline and writes nothing. Live generation still requires a
  separately authorized API allowance. Do not claim five useful questions exist
  for every example, silently relabel old rows, or merge frozen row-split exports.
- Offline source-coverage audit (2026-11-12): all **156 cached English pages**
  are represented in the active 2,221 chunks; no includes are unresolved.
  Recomputing chunks with the current ingestion code differs on 44 pages and
  recovers **four additional statically eligible code examples**, losing none.
  Before held-out, token-budget and existing-row exclusions, unique eligible
  code counts are 280 active / 284 regenerated; these are not the filtered
  244-candidate generation-plan counts below and are not reviewed training rows.
  Of 188 unreferenced companion Python files, 91 are empty modules, four already
  occur in documentation, three fail static checks, and 90 need documentation
  and runtime review. **84 of those 90** have documented Annotated counterparts;
  filename pairing alone does not establish behavioral equivalence or new topic
  coverage. No new reviewed rows were created; the reviewed collection remains
  **22**, and this audit does not establish capacity for 900.
  **141 tests passed**. Network/API/retrieval/model loading were blocked during
  the real audit, and 1,529 existing files were verified unchanged. The active
  corpus, index, calibration, API allowance and frozen bundles were not changed.
  See [coverage audit](data/processed/source_coverage_audit.json) and
  [verification](TEST_REPORT.md#offline-source-coverage-audit-2026-11-12).
  Repeat the offline summary without writing files:

  ```bash
  .venv/Scripts/python.exe -B -m src.ingest --audit-coverage
  ```

  Use `--audit-output NEW_PATH.json` to save a new detailed report; existing
  reports are never overwritten. Expanding this cached corpus by rerunning
  ingestion or counting alternate syntax is not a demonstrated path to the
  full dataset. Broader source coverage or a separately validated dataset
  design is still needed; no training gate has been lowered.
  A subsequent [public upstream inventory](data/processed/upstream_coverage_audit.json)
  found 158 English pages, including two new tooling pages with no Python examples.
  All 485 upstream companion Python files have byte-identical cached counterparts;
  406 apparent new paths are matched by 406 removals, not new code content.
  There are 95 changed existing Markdown pages whose prose changes have not been
  exhaustively reviewed. Updating upstream is not demonstrated to solve scale.
- Offline evidence expansion (2026-11-10): opt-in `--evidence-variants` considers
  every eligible intact prose/code pair, deduplicates Python syntax trees across
  sources and previously generated datasets, and uses stable page-grouped splits.
  Legacy generation and the app's first-excerpt default remain unchanged.
  **138 tests passed**. The real inventory increases from 230 to **244 structurally
  unique code examples**, with **214 not already recorded**. These are candidates,
  not reviewed examples; retrieval and review can reduce yield. This does not
  establish capacity for 900 reviewed rows. No API calls or quota changes were made.
  See [capacity audit](data/processed/evidence_variants_plan.json).
  Inspect capacity without retrieval, model loading or API requests:

  ```bash
  .venv/Scripts/python.exe -B -m training.generate_dataset --evidence-variants --plan-only
  ```

  Future authorized generation uses a separate `generated_evidence_variants`
  output and rejects old-mode resume state. Related examples from a source page
  stay in one split; small subsets can have an empty validation split. Do not
  blindly merge with older row-split exports. Full-training minimum checks remain
  unchanged. Live variant yield is not yet measured.
- Approved free batch (2026-11-10): **20/20 HTTP requests succeeded**, consuming
  18,080 reported tokens and producing 16 new raw examples. Focused AI review
  exported **12 examples** (10 train / 2 validation), with six question-only
  corrections and unchanged answers/code/context. Four examples remain on hold:
  two negatives without full-corpus review and two version-sensitive examples.
  Combined with the previous reviewed exports, there are **22 reviewed examples**
  (18 train / 4 validation), still below the 900-example full-training minimum.
  The frozen Kaggle smoke bundle remains at ten examples; it was not rebuilt.
  Lifetime API attempts: 142; saved cap20 restored; cumulative reported tokens:
  187,646 (not rolling-day usage). No more requests are authorized by this batch.
  See [review decisions](data/processed/generated_evidence/review_decisions_0142.json),
  [new reviewed data](data/processed/generated_evidence/reviewed_0142/fastapi_qa.jsonl)
  and [verification](data/processed/generated_evidence/verification_0142.json).
- Local excerpt evaluation (2026-11-10): **50/50 completed, zero execution
  errors**, using only the cached base model and no API configuration. Full-system
  supported-question coverage is 33.33%, expected-section citation match among
  returned answers is 42.86%, and unsupported refusal is 100% (8 questions).
  These results expose substantial coverage and relevance limitations; the
  app is a prototype, not a finished reliable documentation assistant.
  **132 tests passed** after adding isolated, resumable excerpt evaluation.
  Historical generation results remain separate. No model or gate was tuned
  in response to this evaluation. See [verification](TEST_REPORT.md).
- Kaggle smoke run (2026-11-10): user-supplied runtime output confirms five
  optimizer steps on a T4 with Python 3.13.16, Torch 2.11.0+cu130 and CUDA 13.0.
  All 8 training / 2 validation examples were retained. The final training-time
  validation loss was 1.525555, not an answer-accuracy result. Cell 15 confirmed
  adapter saving and completion with export disabled. The downloaded archive
  passed CRC and dataset-manifest checks; saved cell 12 loss is 1.52555513381958.
  Adapter metadata confirms 18,464,768 parameters. Reload/inference was not tested.
  Installation preserved protected GPU versions; global `pip check` reported
  conflicts in other preinstalled tools. Incompatible xformers was bypassed by
  Unsloth's PyTorch attention fallback, which completed this smoke training run.
  The trainer uses `max_length`. The frozen dist bundle still contains the old
  notebook; do not reimport it. See [Kaggle instructions](MANUAL_CHECKLIST.md#kaggle-training-preparation-2026-11-10).
- Local excerpt-mode verification (2026-11-10): **124 tests passed**. The original
  dependency-question refusal was traced to model-generated plain prose failing
  the required format. Exact excerpt selection now returns the cited dependency
  and integer-path examples; both passed runtime checks. False refusals and
  semantic-selection limitations remain. See [current verification](TEST_REPORT.md).
- Earlier evidence-first run (2026-11-06): 20 requests, 16,606 tokens, 10 raw
  candidates. AI source/relevance/runtime review exported **7 examples**, including
  4 explicitly recorded question rewrites; one broken-code example and two repeated
  examples were excluded. Answers/code were not rewritten. See
  [reviewed data](data/processed/generated_evidence/reviewed_0122/fastapi_qa.jsonl)
  and [verification](data/processed/generated_evidence/verification_0122.json).
  At that point, lifetime attempts were 122 with saved cap20 restored and 169,566
  cumulative reported tokens. The account-access blocker was resolved on
  2026-11-10: the authenticated dashboard confirmed no billing until upgrade,
  and the allowed model's limits were checked before the approved batch above.
  The 1,000-example training dataset remains unfinished.
- Latest full-suite verification (2026-11-06): **113 tests passed**, including
  49 dataset tests. Evidence-first generation is implemented and locally tested;
  no live calls were made for this change.
- New opt-in `--evidence-first` selects a fixed prose/code answer before requesting
  one question. It uses isolated output and AI-review-pending labels, not automatic
  approval. Offline source eligibility: 286 chunks across 84 pages; retrieval,
  relevance and runtime review can reduce that count. This is not enough to promise
  1,000 distinct examples. Existing data and API accounting are unchanged.
- Latest revised-prompt batch (2026-11-05): six requests (4 proposals/2 answers),
  8,303 tokens, **one new automatically accepted response**. AI review accepts its
  status-code answer with a runtime-version caveat; it is not human-approved.
  The three user-approved records remain separate and unchanged. Total lifetime
  attempts at that point were102, saved cap20 restored; cumulative reported tokens152,960 (not a
  rolling-day total). This small result does not establish reliable generation.
  See [the new review](data/processed/generated_budget/REVIEW.md) and
  [verification](data/processed/generated_budget/verification_0102.json).
- Dataset preparation now has opt-in `--budget-selection` and offline
  `--review-only` commands. The app and ordinary generator defaults are unchanged.
  The [five-row review sheet](data/processed/budget_answer_trial/REVIEW.md) flags
  two examples needing correction or clarification. The user accepted responses
  2, 4 and 5; original JSONL records are preserved. No new API calls were made.
- Those three approvals are exported separately as
  [reviewed records](data/processed/reviewed_budget_trial/fastapi_qa.jsonl),
  with source-bound review provenance and a checked 2/1 split. The two flagged
  records are held out. This is not the full training dataset.
- After the user reconfirmed free access, the integrated generator used20 requests
  (6 proposals/14 answers),32,350 tokens and accepted **zero new rows**. Twelve
  answers refused, one failed extractive support, and one failed source selection.
  Exact cache replay found all14 contexts contained the proposed source chunk and
  Python; several questions nevertheless asked for behavior absent from the example.
  Proposals now request one to five questions and prohibit unsupported extensions.
  That prompt change is offline-tested only. Counter96, saved cap20 restored.
  See the [run report](data/processed/generated_budget/generation_run_0076_0096.json)
  and [batch verification](data/processed/generated_budget/batch_verification.json).
- The bounded answer-only live trial accepted **5/6 answers** under unchanged
  citation, extractive-code and static-quality checks, using12,156 reported tokens.
  Five new positive rows are isolated in data/processed/budget_answer_trial
  (4 train/1 validation), all human-review-required. Inputs were preselected cached
  questions with fitting, source-bearing contexts, so this is not unbiased
  end-to-end generation yield. See the
  [live answer report](data/processed/budget_answer_trial/trial_report.json) and
  [final verification](data/processed/budget_answer_trial/final_verification.json).
- Budget-aware selection on the original corpus improved joint context-fit/source
  retrieval from **2/30 to 18/30** cached questions. On the separate 50-question
  retrieval-only evaluation, all42 answerable contexts fit and joint exact-source/
  fit improved9/42 ->21/42. Exact-section hits fell23 ->21 and gate false refusals
  rose12 ->15, so this is experimental, not the app default. No model/API calls.
  See the [budget experiment](data/experiments/budget-selection-v2/report.json) and
  [frozen-policy evaluation](data/experiments/budget-selection-v2/evaluation_retrieval_only.json).
- An earlier isolated compact
  chunking experiment improved joint context-fit/source retrieval from 2/30 to
  6/30 cached questions, still insufficient for promotion. See the
  [offline experiment](data/experiments/evidence1200-v2/report.json).
- Final verification (2026-11-03): dependency checks are clean,
  41 Python files and 20 notebook code cells parse. The local app
  responds at http://127.0.0.1:7861/. The refreshed deployment bundle contains
  20 allowlisted files, with no secrets, weights, feedback or Git metadata.
  The bundle was refreshed and all20 files match their allowlisted sources.
- Held-out retrieval-only evaluation: expected source page found in the top five
  for **34/42 answerable questions (80.95%)**, exact section for **23/42 (54.76%)**.
  See [retrieval-only results](eval/retrieval_only.json). These are not answer
  accuracy, human groundedness or fine-tuning improvement scores.
- Verified locally on Windows x64, Python **3.11.9**, project `.venv`, CPU only.
- Real Qwen2.5-1.5B Q4_K_M weights downloaded, checksum-verified and loaded.
- 156 English pages, 453 resolved code includes, zero unresolved includes,
  and 2,221 heading-derived chunks after MkDocs cleanup.
- Persistent BGE/Chroma cosine search, BM25 and RRF tested with real embeddings.
- 80 local calibration questions; 50 separate evaluation questions (42/8).
- Five explicitly labelled development examples. **The 1,000-example API dataset
  has not been generated. No fine-tuning, model merging, GGUF export or upload
  has been executed.** The notebook is structurally/syntactically checked only.
- A separate Groq pilot produced ten automatically validated examples (9 answers,
  1 refusal), using 15 new attempts and 24,908 tokens. Human review is pending;
  the original five development samples are unchanged. See the
  [pilot review](data/processed/pilot/REVIEW.md).
- The preflight-enabled end-to-end test accepted **two new positive examples**
  with real five-chunk contexts and automated code/citation checks, using six
  requests and 8,610 tokens. They remain human-review-required and are isolated
  in [the trial output](data/processed/preflight_batch_trial/trial_report.json).
  The test stopped at its request ceiling before reaching its five-example target.
- The following 20-request generation run added eight examples, bringing the
  active dataset to **10 rows: 3 supported answers and 7 provisional refusals**,
  split 9 train/1 validation. All require human review; the class balance and
  size are not training-ready. See the
  [generation run report](data/processed/preflight_batch_trial/generation_run_0044_0064.json).
- The post-fix six-request live check added **zero examples**, using 7,634 tokens.
  Four proposal calls and two answer calls completed normally; source/context
  checks still prevented acceptance. The active dataset remains ten rows.
  See the [post-fix live report](data/processed/preflight_batch_trial/generation_run_0064_0070.json).
- A two-question real-model smoke evaluation exists separately. It is not a
  benchmark. The base model failed strict response formatting in this smoke
  run, and the full system refused those outputs.

**Constraint incident:** the initial Hub local-directory download automatically
created models/base/.cache/huggingface/.gitignore. Future downloads now avoid that
helper. The accidental file was removed with your explicit project-only cleanup
permission. No Git write command or repository initialization was performed.
See TEST_REPORT.md for details.

This is an experimental engineering project, not a guarantee of hallucination-free
answers. Similarity and citation checks do not prove relevance. The deliberately
conservative extractive response validator can reject correct paraphrases and
valid shortened code, resulting in low answer coverage before training.

## Problem and Objectives

General LLMs can invent framework APIs, omit code details, and cite nonexistent
pages. FastAPI's Markdown also includes code from external source files: indexing
Markdown alone misses much of the documentation's executable content.

The objectives are reproducible source ingestion, lightweight retrieval and
inference, traceable answers, explicit refusals, measurable behavior, and a
training workflow that improves formatting rather than memorizing documentation.

## Architecture

```mermaid
flowchart TD
    A[User question] --> B[Gradio UI]
    B --> C[RAG pipeline]
    D[Public FastAPI ZIP plus docs_src] --> E[Ingestion and include resolution]
    E --> F[Heading chunks and source metadata]
    F --> G[BGE document embeddings]
    G --> H[Chroma cosine index]
    F --> I[BM25]
    C --> J[Hybrid retrieval]
    H --> J
    I --> J
    J --> K[Reciprocal Rank Fusion k=60]
    K --> L[Optional reranker]
    L --> M[Calibrated evidence gate]
    M -->|Insufficient| N[Not found in the docs]
    M -->|Sufficient| O[One quantized Qwen model]
    O --> P[Citation, code and extractive support validation]
    P --> Q[Answer / Code Example / Source]
    P -->|Invalid| N
    Q --> B
    N --> B
    B --> R[Opt-in SQLite feedback]
    F --> S[Free-tier synthetic QA with response cache]
    S --> T[Disjoint train and validation splits]
    T --> U[QLoRA on free cloud T4]
    U --> V[Cloud merge and Q4_K_M export]
    V --> W[User uploads to model Hub through Python API]
    W --> O
    F --> X[Separate local calibration set]
    X --> M
    Y[Separate 50-question evaluation] --> Z[Gate-off generations and two report views]
    O --> Z
```

## Stack and Resource Choices

| Component | Implementation |
|---|---|
| Local Python | 3.11.9, venv, pinned PyPI dependencies |
| Embeddings | BAAI/bge-small-en-v1.5, CPU, batches of 8 |
| Dense index | ChromaDB with explicit `hnsw:space=cosine` |
| Sparse retrieval | rank_bm25; identifier-aware lexical tokens |
| Fusion | Reciprocal Rank Fusion, constant 60 |
| Optional reranker | BAAI/bge-reranker-base; off by default |
| Local LLM | Qwen2.5-1.5B-Instruct Q4_K_M via llama-cpp-python |
| Training | Unsloth + TRL + PEFT + BitsAndBytes, cloud T4 only |
| Synthetic provider | Gemini or Groq, user-confirmed free tier only |
| UI and feedback | Gradio and parameterized SQLite |
| Hosting | Localhost only; public hosting deferred pending a verified no-cost option |

No FAISS or paid embedding service is used. Heavy training/export dependencies
are isolated in the cloud notebook, not installed on the laptop. Models load
lazily, one LLM at a time; GGUF memory mapping, two CPU threads, small embedding
batches, a 4,096-token inference window and bounded contexts reduce memory use.
8 GB is a constraint, not a measured peak-RAM claim. Close other memory-heavy apps.

## Project Layout

```text
.venv/                       local interpreter, never uploaded
data/raw/fastapi_docs/        untouched docs/en, docs_src, referenced FastAPI code
data/processed/              chunks, calibration, QA splits and reports
data/chroma_db/              persistent cosine index
data/cache/                  model, API and calibration caches
models/                     base and fine-tuned GGUFs, manifests
src/                        configuration, ingestion, chunking, retrieval, generation, gate
training/                   dataset generator, QLoRA notebook, export guide
eval/                       50 questions, integrity audit, runner, caches and reports
app/                        Gradio app and local feedback.db
tests/                      focused fixture, mocked API and integrity checks
scripts/                    allowlisted packaging and user-run Hub upload tools
deployment/                 Space entry point and dependency templates
dist/space/                 generated model-free Space bundle
```

## Windows Setup

All commands below run in **PowerShell from the project root**, unless labelled
cloud. The implementation terminal used Git Bash on Windows; it did not run on
a Linux container. No command here initializes or writes to a Git repository.

### 1. Verify and Isolate Python

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
where.exe python
```

Require `Python 3.11.9` and the project's `.venv\Scripts\python.exe`. Preserve an
already verified `.venv`; do not recreate it unnecessarily. If activation is
blocked, use `.\.venv\Scripts\python.exe` instead of `python` in every command.
Do not change machine-wide execution policy or fall back to Python 3.13/3.14.

### 2. Resolve and Install Wheels Only

```powershell
python -m pip install --dry-run --only-binary=:all: -r requirements.txt -r requirements-gguf.txt
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt -r requirements-gguf.txt
python -m pip check
python -c "import torch, sentence_transformers, chromadb, gradio, llama_cpp; print('Imports OK')"
```

The separate GGUF file uses the explicitly permitted prebuilt CPU wheel index.
All other packages come from PyPI. Both Windows and Linux CPython 3.11 wheel
availability was checked for llama-cpp-python 0.3.2. If a matching wheel becomes
unavailable, **stop** rather than compiling locally. Ollama or Transformers CPU
is a possible explicit migration, not an already tested automatic fallback.
Do not assume GPU training pins are validated by the local CPU installation.

### 3. Configuration and Base Weights

```powershell
Copy-Item .env.example .env
python -m src.models
```

Do not overwrite an existing `.env`. Keep secrets private and never upload it.
The base downloader uses the verified public repository
`Qwen/Qwen2.5-1.5B-Instruct-GGUF`, file
`qwen2.5-1.5b-instruct-q4_k_m.gguf`, revision
`91cad51170dc346986eccefdc2dd33a9da36ead9`. It uses `hf_hub_download`, not Git,
verifies SHA-256 against available Hub metadata, and writes a local manifest.
The current verified GGUF SHA-256 is
`6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.

## Ingestion and Retrieval

```powershell
python -m src.ingest --download --validate-urls 10
python -m src.retriever --build
python -m src.retriever --query "How do I declare a reusable dependency?"
```

The first ingestion resolves the public FastAPI source SHA and downloads its
ZIP into `data/raw`. Later runs reuse the recorded revision and archive. Use
`--revision <40-character-sha>` on a fresh source directory for a specific
snapshot. The manifest records download date, source SHA and archive SHA-256.
Never update the source during a benchmark without rebuilding and recalibrating.

Only English docs, `docs_src`, referenced FastAPI Python source and the source
license are extracted. Git metadata is excluded. Markdown includes with `hl`,
`ln`, `lines` and `title` arguments are resolved to real fenced code. Line
ranges are inclusive. Unknown or missing includes are reported explicitly and
replaced with an unavailable marker, never silently indexed as raw directives.
Raw source files are preserved. MkDocs tabs, old/new callouts and presentation
wrappers are normalized outside fenced code blocks.

Chunks keep page title, section, heading hierarchy, source file, page URL,
section URL and included-file metadata. Explicit heading IDs take precedence;
otherwise heading slugs follow the common MkDocs/Python-Markdown convention,
including duplicate suffixes. HTTP validation checks the final domain, page
status and actual HTML anchor. Dynamic API-reference directives are labelled
but not expanded into API signatures: this is a corpus limitation.

`HybridRetriever.retrieve_top_k(query, top_k=5)` returns full metadata plus dense
cosine similarity, BM25 score/rank, RRF score and optional reranker score.
BGE's recommended query instruction is applied **only to queries**. Chroma
cosine distance becomes similarity through `1 - distance`. BM25 candidates not
in the dense shortlist receive cosine similarity from their stored vectors.
RRF combines ranks using `sum(1 / (60 + rank))`; it is never used as confidence.
Stable content IDs avoid re-embedding unchanged chunks; obsolete IDs are removed.

## Evidence Calibration and Answer Validation

```powershell
python -m eval.calibrate --build
```

This builds 80 local questions without APIs: 40 heading-derived positives, 20
out-of-domain negatives and 20 fictional FastAPI-option hard negatives. Labels,
supporting excerpts and keyword absence reasons are available for inspection.
The fixed-seed stratified split has 60 fitting and 20 holdout questions. The
objective is `2 * false_accept_rate + false_refusal_rate`. Dense and reranker
thresholds are fitted independently; missing calibration fails closed.

Current dense threshold: **0.7672133446**. Current holdout: **0/10 false accepts,
4/10 false refusals**. These are calibration observations, not the 50-question
benchmark. The optional reranker was not downloaded or calibrated; enabling it
without a threshold causes refusals. Reranker loading failures return the RRF
ranking but do not bypass the missing-reranker evidence check.

The final validator requires the fixed headings, a real supplied section URL,
Python syntax, and an explanation/code copied from cited evidence. It does not
infer factual support from a URL alone. This is intentionally more restrictive
than ordinary RAG and can reject correct paraphrases. Semantic relevance still
needs review; the evidence gate and copied text do not guarantee an answer is
appropriate. Code is parsed, never executed automatically.

## Synthetic Data

### Evidence-First Generation

The locally tested `--evidence-first` mode selects a complete Python block and its
immediately preceding prose paragraph before making a request. It asks the model
for exactly one standalone question answered by that fixed evidence. Positive
answers are assembled locally from the exact source, avoiding a second answer API
call. This does not establish that the generated question is relevant.

```powershell
python -B -m training.generate_dataset --evidence-first --plan-only
```

This command only checks source eligibility: no retrieval, API calls or writes.
The current scan finds 286 eligible chunks across 84 pages. The selector takes at
most one answer per chunk and skips repeated fixed answers within a run/resume;
it cannot currently supply the target 900 positives for a 1,000-row dataset.
More distinct usable evidence is needed, not duplicated questions to fill a quota.

When a bounded free-tier run is ready, use `--evidence-first` instead of
`--budget-selection` on the generation command below. It implies budget selection,
defaults to data/processed/generated_evidence, and rejects incompatible resume
fingerprints. Exactly five whole retrieved chunks must fit, and the exact selected
source chunk must be present without injecting it into retrieval results. Reserved
questions/sections, citation checks and static code checks remain enforced.
Negative examples retain proportional balancing and their separate API audit.

New records are labelled `ai-review-required`. Review is delegated to AI, not the
user; passing static checks is not completed AI review or runtime verification.
Readable review sheets reflect that distinction. Existing datasets, review sheets,
app defaults, calibration, API limits and accounting remain unchanged. This mode
made no live calls during implementation. The subsequent 20-request run produced
10 raw candidates and a separate seven-row AI-reviewed export (6 train/1 validation).
Four questions were corrected with explicit provenance; original raw records and
all copied answers remain unchanged. This is not a training-ready dataset or an
unbiased estimate of generation quality. An offline inventory of all adjacent
eligible code/prose pairs found309 distinct fixed answers before retrieval/review;
it does not establish how many independent, nonredundant questions are possible.

### Preparation Commands

With the project virtual environment active:

```powershell
python -B -m training.generate_dataset --budget-selection --plan-only
python -B -m training.generate_dataset --review-only --output-dir data/processed/budget_answer_trial
```

The first command is source-only planning: no retrieval, API calls or writes.
The second creates a readable REVIEW.md with exact answers, pinned cited chunks,
source checksum and pending human decisions. The five-row sheet already exists;
the command deliberately refuses to overwrite it or any future reviewer notes.
It does not change JSONL labels or make data training-ready.

Once free-tier quota and a bounded request allowance are confirmed, the integrated
generation command is:

```powershell
python -B -m training.generate_dataset --budget-selection --target 1000 --max-batches 10
```

This uses a separate data/processed/generated_budget directory by default.
It selects exactly five whole candidate chunks under the current teacher request
bound, retaining source, reserved-question, citation, code and quality checks.
The conservative positive-answer bound is also used to select negative contexts;
negative audits retain their separate final request check and provisional labels.
Corpus/policy/budget fingerprints prevent incompatible resume, and questions from
other existing dataset folders are excluded. Do not copy old trial rows/progress
into this directory. No app calibration threshold is changed or reused as proof
of confidence in the selector. Integrated live yield remains unverified.

No generation calls were made during initial preparation. The subsequent bounded
20-request run completed with zero accepted rows; the subsequent six-request run
added one. Evidence-first generation then added10 raw candidates in20 requests.
Saved cap20 now blocks new calls at lifetime counter122. Keep all
accounting history. The target
is a goal, not a promise that one bounded batch will produce1,000 examples.

### Free-Tier Safeguards

Check current free access and account-specific limits before adding credentials:

- Gemini: https://ai.google.dev/gemini-api/docs/rate-limits and
  https://ai.google.dev/gemini-api/docs/pricing . Limits vary by account/model;
  inspect AI Studio. Do not enable billing.
- Groq: https://console.groq.com/docs/rate-limits . The documentation fetch was
  blocked during implementation; the user subsequently confirmed the Free plan
  and provided dashboard model/limits for `openai/gpt-oss-120b`.

Set `API_PROVIDER`, `API_MODEL`, one provider key, and `FREE_TIER_CONFIRMED=true`
in `.env` only after verifying a free-tier account/model. No model name or quota
is assumed to remain free indefinitely. The client cannot verify your billing
account automatically. A persistent request budget and requests-per-minute limit
prevent unbounded calls, but are not a substitute for disabling billing.

All network calls through `FreeAPIClient`, including full generation and API
evaluation, now share these safeguards:

- `API_MAX_TOKENS_PER_REQUEST` defaults to 7,600 (maximum allowed). The estimate
  counts UTF-8 prompt bytes plus output and framing allowances, not exact tokens.
- `API_MAX_TOKENS_PER_DAY` defaults to 150,000 (maximum allowed), enforced over a
  rolling 24-hour window rather than assuming a provider midnight reset.
- A reservation is persisted before each HTTP attempt, including retries. Valid
  reported total usage replaces the reservation after a successful response;
  failed requests or missing usage retain the full conservative reservation.
- Requests are spaced at least 60 seconds apart across client restarts. An
  exclusive lock serializes uncached callers; cache hits consume no new budget.
- The lifetime request counter never resets when token reservations expire.
  Recent legacy counts migrate only when every attempt has a cached usage total;
  incomplete recent history refuses new requests. Legacy totals are conservatively
  grouped at the latest budget/cache file modification time.
- A clock rollback, invalid ledger, or reported usage exceeding the estimate
  blocks further network work pending review. After a crash, inspect a leftover
  `data/cache/api/<provider>/request_budget.lock` only after confirming no caller
  is active; never delete accounting records to bypass limits.

These are local controls, not billing enforcement or an account-wide quota
tracker. Lower the limits when necessary for the selected provider/model and
other account usage. The saved cap is 20, with 122 attempts now recorded. The user
authorized one 15-attempt trial with a process-only cap of 33; that override has
ended. New uncached requests are blocked, and usage history has not been reset.
The earlier 18-response budget audit accounted for 28,432 tokens; the trial added
19,383 reported tokens and migrated the ledger to token accounting. A separately
authorized two-attempt follow-up smoke added 2,600 tokens; its temporary cap of
35 has also ended. One subsequent authorized proposal request added 1,066 tokens;
its temporary cap of 41 has ended with five allowed attempts unused. The subsequent
single strict-schema proposal check passed using 1,278 tokens; its process-only
cap of 37 has ended. A subsequent one-batch end-to-end trial used one request and
1,303 tokens, with zero accepted examples: four contexts exceeded the request
bound and one question failed to retrieve its source. Its temporary cap of 43
has ended with five attempts unused. The subsequent preflight-enabled test used
six requests and 8,610 tokens, accepted two examples, and stopped at its cap of
44. That override has ended. The subsequent 20-request generation run used
29,845 tokens and added eight examples; its process-only cap of 64 has ended.
The post-fix six-request check used 7,634 tokens with zero accepted examples;
its process-only cap of 70 has ended. The subsequent answer-only trial used six
requests and12,156 tokens, accepting five separately stored examples. Its temporary
cap76 has ended; saved cap20 is enforced. At that point cumulative project usage
was112,307 reported tokens. The following integrated20-request batch used32,350
tokens and accepted zero rows. Its process-only cap96 has ended; current known
cumulative usage at that point was144,657 reported tokens. The revised-prompt
six-request run then used8,303 tokens and accepted one row; its process-only cap102
has ended. The evidence-first run added16,606 tokens. Current cumulative reported
usage is169,566 tokens, saved cap20 restored.
No automatic continuation is running.
Oversized
prompts stop with an error in the shared client; they are
not silently truncated. The full dataset generator now screens whole source
sections and actual five-chunk contexts before requesting generation, skipping
those that do not fit. It never removes chunks or truncates code to fit a request.

The approved ten-example pilot has finished. Its command processes at most one
HTTP attempt per invocation, writes only to `data/processed/pilot/`, and stops
at the target or a total recorded cap of 20 (including earlier smoke calls):

```powershell
python -B -m training.generate_dataset --pilot-step
```

The pilot enforces at least 60 seconds between requests and a conservative
UTF-8-byte prompt bound plus output/framing allowance below 7,600 tokens. This is
not exact tokenization or an account-wide daily quota tracker. Pilot questions
are heading-derived or invented locally; the answers are API-generated and all
require human review. Do not use `--target 10` as a substitute: that command uses
the new full-generation workflow, not the completed pilot.

Source eligibility can be inspected without an API client, retrieval, or file
writes:

```powershell
python -B -m training.generate_dataset --plan-only
```

The current schema-aware plan has 308 eligible chunks across 90 pages. A separate local
12-page heading-query probe retrieved every target section, but only six complete
five-chunk contexts fit. These are capacity observations, not answer-quality
results or a prediction of training-set yield.

The 2026-11-03 offline experiment keeps the active corpus/index unchanged. Its
separate 2,689-chunk index uses a soft 1,200-byte target, preserves whole paragraphs
and Python examples, and retains oversized units rather than truncating code.
A discovered MkDocs cleanup bug was fixed in source: tab titles must not consume
the newline before a code fence. Applying that fix to the active corpus still
requires a versioned rebuild and recalibration, not overwriting resume artifacts.
All 616 Python blocks were independently checked for preservation. Cached-question
source hits stayed 19/30; complete-context fit improved 4/30 -> 9/30, with both
source and fit improving 2/30 -> 6/30. Only 5/30 also contain Python at the expected
section. These are development diagnostics, not answer-quality scores. The
experimental calibration is isolated; production thresholds, ranking, teacher
prompts, dataset and API cap are unchanged. No live calls were made.

A subsequent budget-selection experiment exposes the existing twenty-dense/
twenty-BM25 candidate pool, leaving normal retrieve_top_k behavior unchanged.
An experimental selector maximizes total RRF score for exactly five complete
chunks under the full 7,600 request bound, or returns no context when impossible.
It receives no expected source or answer label and never inserts or truncates
chunks. Both original and compact corpora fit30/30 cached questions; the original
corpus retained the expected Python source in18/30, versus16/30 for compact.
Expected-source diagnostics do not drive selection. RRF is still a rank score,
not evidence confidence or a semantic relevance guarantee. Isolated recalibration
preserved the60/20 split; production calibration and generation remain unchanged.
The frozen original-corpus policy was checked once on the final50 retrieval
questions; do not tune against those observed results. The runner is
`python -B -m training.retrieval_experiment --budget-selection` and refuses to
overwrite existing results. No new training examples or live-yield claims result
from this experiment.

The following live-generation command is for a later, separately approved phase.
It stops after at most ten proposal batches per invocation, even if none pass;
the existing API request/token caps still apply to every HTTP attempt and retry:

```powershell
python -B -m training.generate_dataset --target 1000 --max-batches 10 --output-dir data/processed/preflight_batch_trial
python -B -m training.generate_dataset --validate-only --output-dir data/processed/preflight_batch_trial
```

The default output is `data/processed/generated/`; the original development
samples and `pilot/` are left untouched. `--output-dir` changes the generation
and validation directory. The current growing dataset and resume progress are
in `data/processed/preflight_batch_trial/`, as used in the commands above.
To validate the old development set explicitly, use
`--validate-only --output-dir data/processed`. The target is cumulative across
resumes. Progress retains page-attempt counts and a corpus fingerprint; use a new
output directory after corpus changes. The per-run report records skip reasons,
accepted rows and stop status. Accepted examples are saved after each success.

Candidate selection excludes held-out source sections and rotates across pages
before revisiting them. Before a positive proposal call, a local page/section
heading probe retrieves five whole chunks and checks source presence and the full
answer-request bound. A rejected probe consumes no API call but advances persisted
page/batch progress and counts toward `--max-batches`. The probe is only a
conservative heuristic: it can reject usable sources and does not guarantee that
generated questions fit. Each actual question still undergoes its own retrieval
and size checks. Negative batches now depend on accepted class counts: for the
1,000-row target, at most one refusal per nine supported examples may be added.
The allowance is enforced within each proposal batch. Existing excess refusals
are preserved, but further refusals wait for supported examples to catch up.
`--plan-only` still reports source-only eligibility without retrieval.

Positive proposals request Python implementation tasks, excluding shell-command
and import-list-only tasks. Dataset teacher answers are instructed to copy one
contiguous prose span with exact Markdown/punctuation and one entire Python block;
verbatim copying takes priority over brevity. These instructions add 294 bytes to
the answer-request bound. The shared app/evaluation prompt and validators are
unchanged. Changed teacher prompts naturally use separate request cache keys;
old caches are preserved. Reports retain `invalid_answer` and overlapping
`invalid_answer:<reason>` subcounts; do not sum both as independent rejections.

Questions are API-proposed practical tasks, not locally
constructed headings. Positive answers must cite the proposed source, pass the
existing extractive validator, and pass a conservative static screen for missing
global names, relative/wildcard imports, import-only illustrations, selected
context-dependent prose and relative documentation links. This screen can reject
useful fragments and miss runtime problems; it never executes documentation code.
All new records remain `human-review-required`. Negative audits examine retrieved
sections only, not the whole corpus, and are explicitly marked provisional.

Successful API responses are cached before parsing; calls use bounded retries
and exponential backoff. Generation resumes accepted examples, validates
citations and chat structure, and rejects exact/near-duplicate questions against
calibration/evaluation and across splits. Review refusal labels and all examples
before training: a model-generated label is not ground truth. Every example
contains the retriever's actual five chunks. The completed target aims for
approximately 90% answerable / 10% refusal JSONL; incomplete runs can be skewed.
Train/validation splits are deterministic. A conservative validator may require
many API requests to reach target.

The first live trial accepted **zero records** in 15 requests: four question
batches and eleven empty negative-audit replies. All eleven audits exhausted
their 32-token output allowance. Negative-first scheduling prevented positive
generation. Offline fixes now reserve 512 output tokens for audits, stop on an
empty audit instead of continuing, and start with positive batches before
periodically requesting negatives. A two-attempt fixed-context follow-up passed:
one corrected negative audit and one source-matched supported answer. Full batch
scheduling and dataset yield remain unverified. See
[the trial report](data/processed/generated/trial_report.json) and
[verification details](TEST_REPORT.md). A subsequent single-batch trial produced
malformed JSON in its first proposal response and stopped with zero records,
using only one of six allowed attempts. Strict structured proposals were then
implemented and tested offline; no heuristic repair or additional batch was attempted.
No training or uploads occurred.

### Strict Proposal Output

On 2026-11-01, the official [Groq structured-output documentation](https://console.groq.com/docs/structured-outputs)
listed `openai/gpt-oss-120b` as supporting `strict: true` JSON schemas. Proposal
calls now request an object containing only `questions`, whose items require
`question` (string) and `answerable` (boolean), with extra properties forbidden.
Local validation still enforces one to five items and question lengths of 1-500
characters. Schema compliance does not establish relevance or correct labels.

The schema and format envelope count toward the conservative request bound
(395 additional bytes for this schema) and have a separate cache identity.
Existing plain-text caches, answers, audits, evaluation and pilot requests retain
their previous behavior. Structured refusals, empty/truncated responses, invalid
JSON and invalid proposal shapes stop the run; raw responses remain cached for
inspection. There is no text fallback or heuristic JSON repair.

Strict proposal generation is currently configured only for Groq
`openai/gpt-oss-120b`; unsupported providers/models fail before HTTP. Gemini's
existing plain-text transport remains available, but full proposal generation
now requires a separately implemented structured mode for Gemini. The no-key
development mode is unchanged. **87 offline tests pass.** One separately approved
live schema request passed on 2026-11-01: five distinct positive proposals,
normal completion, 1,278 tokens, no retries. See the
[structured smoke report](data/processed/batch_trial/structured_smoke_report.json).
This verifies proposal format, not retrieval, answer quality or dataset yield.
No training records were added. A subsequent end-to-end batch also produced valid
proposals, but accepted zero examples due to context-size/source-retrieval checks;
no answer requests ran. See the
[end-to-end trial report](data/processed/structured_batch_trial/trial_report.json).
The saved cap remains 20 and recorded attempts are now 64; further API work
requires separate approval.

An [offline replay](data/processed/structured_batch_trial/offline_context_review.json)
of ten cached questions found none that both retrieved their source and fit the
request bound. Heading probes rejected both tested sources; the new preflight
was verified to skip the failed batch's source before any proposal call. No API
usage was incurred by that investigation. A subsequent preflight-enabled live
test accepted two examples in six requests, establishing nonzero yield for this
small test only. Large-scale yield, independent human quality review and the
four-configuration generation benchmark remain unverified.

The [offline answer review](data/processed/preflight_batch_trial/offline_answer_review.json)
reproduced six rejected answers: four changed prose/code, one supplied a console
block, and one refused a supported-labelled question. Prompt and scheduling fixes
were tested offline; none of those answers was repaired or promoted. The real
3-supported/7-refusal dataset now schedules a positive proposal. Improved live
yield was not demonstrated by the subsequent six-request live check: zero new
examples passed. See the post-fix live report above; further API calls are blocked.

Without keys the command produces **five deterministic development samples**,
clearly marked in every record, with no network generation calls. It refuses to
overwrite a real API dataset with samples. The cloud notebook rejects samples.

## Cloud Training and Export

The current Kaggle smoke run has finished, and its downloaded outputs passed
local artifact checks. The cloud session can be stopped. Do not rerun installation or use Run All.
The sequence below describes the eventual full
workflow, not a verified Python 3.13 training run. Smoke mode cannot merge/export.

Open `training/finetune_qlora.ipynb` in free Kaggle/Colab T4. Supply the four data
files and the same benchmark questions through the platform UI. Run the cells
in order: environment/GPU checks, PyPI-only candidate dependencies, dataset
validation/leakage checks, Qwen loading, QLoRA, validation loss, checkpoint and
adapter saving, merge, GGUF conversion, Q4_K_M quantization and inference test.

The notebook uses rank-16 LoRA, gradient accumulation, 4-bit loading and gradient
checkpointing. It resumes the latest checkpoint and rejects overlength examples
instead of truncating away assistant labels. Cloud installation is intentionally
separate from local Windows requirements. Candidate pins require a cloud runtime
check; stop and report conflicts rather than silently changing versions.

Use mounted Drive for Colab checkpoints. Save/download Kaggle outputs frequently;
`/kaggle/working` is not guaranteed persistent after an interrupted session.
Free T4 availability is quota-dependent; wait if unavailable, never upgrade to paid.
See `training/export_gguf.md` for the user-run upload sequence. No upload has run.

## Evaluation

```powershell
python -m eval.integrity --http --audit-negatives
python eval/run_eval.py --limit 5 --max_tokens 256
```

The set has exactly 42 answerable and 8 unanswerable questions with expected
page/section/URL and reference answers. All 42 expected URLs were HTTP-validated.
The negative audit searches **every stored embedding**, BM25 over the entire
corpus, and keyword occurrences. See `eval/negative_review.md` for inspected
candidates and the distinction between strong similarity and actual support.
Never tune thresholds on these questions.

Four setups share the same question set: base without RAG, base+RAG,
fine-tuned+RAG, free API+RAG. RAG contexts are shared through a retrieval cache.
The LLM always runs with the evidence gate **off** during evaluation. Model-only
reports raw generations; full-system applies the recorded gate and final
validator to those same generations. No second generation is performed.
Missing fine-tuned files or API credentials are `unavailable`, with no numbers.

Generation caches include model checksum/identity, exact messages, max tokens
and prompt policy. Completed calls are reused; errors are logged and can be
retried. Only one local LLM is loaded at a time. `--limit` writes smoke reports
separately so partial scores cannot overwrite final benchmark results.

Metrics: Hit@5 is page retrieval on answerable questions. Citation correctness
checks the exact expected section URL on non-refusal answerable outputs; answer
coverage and denominators are also reported. Correct refusal rate uses the eight
negatives. Lexical support is only a word-overlap proxy, **not groundedness**.
Human groundedness remains TBD until reviewed. The review rubric is 0 unsupported,
0.5 partially supported, 1 fully supported including code and relevance.

Fill `human_groundedness`, `human_groundedness_full_system`, `reviewer`, and `notes`
in the generated review sheet, then run:

```powershell
python -m eval.score_reviews
```

Use `--smoke` for the smoke review sheet. Scores are means over the reviewed
subset only, with review counts, not fabricated full-dataset groundedness.
No-RAG groundedness is N/A. Refusals should not receive a perfect answer score.

Run the full benchmark in the background with logs, preferably in the cloud:

```powershell
$job = Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "eval/run_eval.py --max_tokens 256" -RedirectStandardOutput "eval/eval.log" -RedirectStandardError "eval/eval_error.log" -NoNewWindow -PassThru
$job.Id
Get-Content eval/eval.log -Tail 20
```

Linux/cloud equivalent, from the project root:

```bash
nohup python eval/run_eval.py --max_tokens 256 > eval/eval.log 2>&1 &
```

The notebook includes a Kaggle execution cell using the identical harness,
questions, prompts and caches. It uses CPU GGUF inference in the free cloud
runtime; the prebuilt CPU wheel does not accelerate inference on the T4 GPU.
Do not describe those timings as GPU inference. Save caches before session expiry.

### Final Benchmark Results

| Metric | Base LLM | Base + RAG | Fine-tuned + RAG | Free API + RAG |
|---|---|---|---|---|
| Retrieval Hit@5 | N/A | TBD | unavailable | unavailable |
| Citation Correctness | TBD | TBD | unavailable | unavailable |
| Groundedness | N/A | TBD | unavailable | unavailable |
| Correct Refusal Rate | TBD | TBD | unavailable | unavailable |

Both model-only and full-system views are in `eval/results.md`. Keep resume
metrics as placeholders until the full benchmark and human review are complete.

## Application and Feedback

```powershell
$env:PORT = "7861"
python -m app.app
```

Open http://127.0.0.1:7861 . The app reports the active model, differentiates
retrieved-only sources from cited sources, and shows code separately. Thumbs
feedback writes the question, final answer, rating, UTC timestamp and source
metadata to `app/feedback.db` using parameterized SQL. Only explicit feedback
is stored. Simple key/token patterns are redacted; this is not comprehensive
PII detection. Do not submit secrets or sensitive data. The app is a stateless
question-answering backend with a conversation display, not multi-turn reasoning.

## Hugging Face Hosting (You Execute Uploads)

1. Train/export in the cloud and verify the GGUF checksum and inference.
2. Use `scripts.hub_upload model` with explicit allowlists to upload weights to a
   **model** repository through the Python API. This is never run automatically.
3. Configure model repo, filename, immutable revision, optional SHA-256 and token.
4. Prepare the separate Space bundle: `python -m scripts.prepare_space`.
5. Preview its files, then use `scripts.hub_upload space --execute` yourself or
   the web UI. The bundle contains no GGUFs, `.env`, `.venv`, raw data or feedback.
6. Select free CPU Basic hardware and put credentials only in Space Secrets.

The Space builds its local index from bundled chunks and downloads weights via
`hf_hub_download` on startup, using the cache on subsequent starts. Base GGUF
fallback is explicit. CPU startup may be slow. Free Spaces sleep; disk caches
and SQLite data are ephemeral and can disappear. No durability is promised.

## Design Decisions

- RAG supplies current factual context; QLoRA teaches response format, concise
  behavior, refusal and citation discipline, not documentation memorization.
- A 1.5B Q4 model is practical for CPU memory but has weaker instruction following
  than larger models. Current baseline formatting failures show that tradeoff.
- BM25 matches identifiers; dense retrieval handles paraphrases. RRF merges
  incompatible score scales without pretending they are calibrated confidence.
- Evidence thresholds are separate from ranking and are measured on held-out
  calibration data. Gate-off evaluation exposes model behavior rather than
  attributing deterministic gate refusals to fine-tuning.
- Source include expansion preserves real code; stable chunks and persisted
  caches make interrupted local jobs resumable and reproducible.
- Fine-tuned and base models are distinguished in both UI and evaluation.

## Known Limitations

- No absolute hallucination guarantee; irrelevant copied evidence can still look
  supported. Human relevance/code review remains necessary.
- Strict extractive validation and conservative calibration cause false refusals.
  Baseline formatting is not yet reliable. Full benchmark and training are pending.
- Character-sized chunks can exceed BGE's 512-token embedding limit; long sections
  may be truncated for embedding. Generation uses whole selected chunks within
  a character budget and explicitly checks the LLM token budget.
- MkDocs dynamic API reference content is not fully rendered. Ten sampled URLs
  plus 42 benchmark URLs are validated, not every corpus URL.
- Near-duplicate checks are lexical, not a semantic-proof leakage detector.
  Synthetic negative labels require review; provider/model availability can change.
- Reranker/GPU notebook/Space deployment require external testing. Cloud package
  availability is verified, but a successful T4 training/export run is not claimed.
- Optional Ollama/Transformers migrations are not silently substituted for GGUF.

## What Did Not Work

- Python 3.11 was initially absent; work stopped until 3.11.9 was installed.
- PowerShell `Get-Content` did not run in Bash; subsequent commands used the actual shell.
- llama-cpp-python 0.3.16 lacked a compatible wheel; 0.3.2 had verified Windows/Linux wheels.
- Chroma's current telemetry dependency emitted a signature warning; pinning
  posthog 3.25.0 fixed the compatibility issue while telemetry remained disabled.
- A broad include regex consumed dictionary unpacking; a single-line include
  grammar fixed it. `title[...]` and FastAPI-source includes also needed handling.
- New `///` MkDocs callouts required a parser update and incremental reindexing.
- SQLite context managers did not close handles on Windows; explicit closing fixed file locks.
- VS Code normalized notebook metadata; metadata was restored and cells syntax-checked.
- The real small-model smoke run omitted required headings/citations; output
  validation refused those responses. No accuracy improvement is claimed.

## Tests and Reproduction

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src app eval training scripts deployment
python -m pip check
python -m eval.integrity --http --audit-negatives
```

See `TEST_REPORT.md` for real versus mocked checks and remaining work,
`MANUAL_CHECKLIST.md` for exact local/cloud steps, and `RESUME_BULLETS.md` for
draft bullets. Raw documentation/model licenses remain with their sources;
review redistribution rights before uploading data or weights.