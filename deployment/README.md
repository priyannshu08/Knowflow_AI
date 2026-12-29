---
title: KnowFlow AI
sdk: gradio
sdk_version: 5.29.0
python_version: 3.11
app_file: app.py
license: apache-2.0
---

# KnowFlow AI

FastAPI documentation Q&A with local hybrid retrieval and a quantized model.

**Public hosting is deferred.** The current delivery is the local Gradio app.
The Hugging Face creation screen supplied on 2026-11-10 requires a paid plan for
Gradio/Docker Spaces. Do not subscribe or enable billing; this template is future
deployment material, not proof of a free or working hosted service. Static Spaces
cannot execute this Python backend.

For a future deployment only, after verifying an acceptable no-cost host,
configure `HF_MODEL_REPO_ID`,
`HF_MODEL_FILENAME`, and an immutable `HF_MODEL_REVISION` in Space variables.
For private models set `HF_TOKEN` as a Space secret, not a file. GGUF weights
download from a separate model repository, never from this Space's file tree.
Without fine-tuned model configuration the application reports base fallback.

The vector index is built from bundled chunks on first startup. Storage, caches,
and SQLite feedback may disappear on restart. Free Spaces sleep when idle.
No permanent feedback retention or startup-time guarantee is promised.

Binary-only llama-cpp-python installation is intentional. If the build reports
no matching wheel, stop; do not install a compiler. An Ollama or Transformers
CPU migration would require a separately implemented and tested backend; no
automatic fallback to those runtimes is implemented.