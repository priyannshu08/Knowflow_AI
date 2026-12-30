# Manual verification and deployment checklist

Use this checklist for a local Windows installation. Record the Git revision,
active model, and any failed checks. A successful launch alone does not verify
the model, retrieval, or answer quality.

## Before launch

- [ ] From the repository root, run `.\.venv\Scripts\python.exe -m pip check`.
  Resolve dependency errors before testing the UI.
- [ ] Confirm that the local retrieval index and `data/processed/calibration_thresholds.json`
  match the documentation snapshot. Do not lower the threshold to force an answer.
- [ ] For V8, confirm the BGE embedding cache and `data/cache/ms-marco-MiniLM-L-2-v2`
  are available. Verify the local model with PowerShell:

  ```powershell
  Get-FileHash .\models\finetuned\knowflow-q4_k_m.gguf -Algorithm SHA256
  ```

  Expected SHA-256: `1728e9cb90f56ad2562be1dcb12d1e3db4fa390874e7f0761ae101517033165f`.
  Stop if the hash differs. The model and caches are not included in Git.

## Local Gradio checks

- [ ] Follow the [README launch instructions](../README.md). Open
  `http://127.0.0.1:7861` if using port 7861. If the port is occupied, set
  `$env:PORT = "7862"` before launching and use that port instead.
- [ ] Submit a question and check the active model label. A base-model
  fallback is not a successful fine-tuned run.
- [ ] Ask **How is a GET path operation declared with a decorator?** Check
  that the example includes `@app.get(...)` above the handler. Open the cited
  section and compare both the explanation and code with the documentation.
- [ ] Check that **Cited** identifies the source used in the answer and
  **Retrieved only** identifies other search results. URLs in example code
  are not citations. Generated explanations should have a visible label.
- [ ] Ask an unrelated question, such as **What is tomorrow's weather in Tokyo?**
  Expect `Not found in the docs` with no supporting citation.
- [ ] Optionally rate a non-sensitive test response and check the confirmation.
  Keep `app/feedback.db` local. Stop the server with `Ctrl+C`.

## Optional deployment preview

Public hosting is deferred. The following commands prepare and inspect files
locally, not a running deployment. Use a clean build directory: preparation
copies files into `dist/space` and can overwrite existing copies.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_space
.\.venv\Scripts\python.exe -m scripts.hub_upload space --folder .\dist\space --repo-id YOUR_NAME/knowflow-ai
```

- [ ] Confirm the preview ends with `PREVIEW ONLY. No Hub write performed.`
  Do not pass `--execute`.
- [ ] Check the list against the [deployment template](../deployment/README.md).
  Expect application code, requirements, processed chunks and calibration
  thresholds. Stop if it includes credentials, feedback, raw data or weights.
- [ ] Do not assume the bundle includes local model caches or the V8 settings.
  Hosting, model access and runtime behavior require separate verification.
