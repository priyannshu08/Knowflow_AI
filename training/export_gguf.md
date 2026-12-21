# Cloud-Only Merge and GGUF Export

Run the training notebook on a free Kaggle/Colab T4, never on the 8 GB laptop.
QLoRA adapters contain learned updates, not a complete standalone model. The
notebook saves adapters/checkpoints, merges updates into 16-bit base weights,
then converts those weights into GGUF and quantizes them to Q4_K_M.

The notebook downloads a public llama.cpp ZIP, records its immutable revision,
and excludes Git metadata. It builds conversion tools only in the cloud. It
does not call Unsloth's automatic GGUF helper, which can run Git commands.
Cloud dependency pins and converter compatibility require a real cloud run;
syntax validation on Windows is not proof of GPU/export compatibility.

1. Generate and review the real dataset. Development samples are rejected.
2. Execute notebook cells in order. Save checkpoints frequently to mounted
   Drive or saved Kaggle outputs. Kaggle working storage is not crash-durable.
3. Keep the adapter, merged weights, checkpoint state, environment snapshot,
   converter revision, GGUF smoke output and SHA-256 manifest.
4. Download `knowflow-q4_k_m.gguf` and `manifest.json` to a separate local export
   folder using the cloud UI. Do not copy model files into the Space bundle.
5. After inspecting the files, run the upload command yourself:

```powershell
python -m scripts.hub_upload model --folder .\models\export --repo-id YOUR_NAME/knowflow-qwen-gguf
python -m scripts.hub_upload model --folder .\models\export --repo-id YOUR_NAME/knowflow-qwen-gguf --execute
```

The first command only previews allowed files. The second uses your `HF_TOKEN`
through the Python Hub HTTP API. Neither command invokes Git. No upload has
been run during implementation. Do not put your token directly in a shell
command; set it privately in `.env` or use the hosting platform's secret UI.

Configure model variables with the Hub revision from your uploaded model:

```dotenv
HF_MODEL_REPO_ID=YOUR_NAME/knowflow-qwen-gguf
HF_MODEL_FILENAME=knowflow-q4_k_m.gguf
HF_MODEL_REVISION=YOUR_IMMUTABLE_REVISION
HF_MODEL_SHA256=YOUR_MANIFEST_SHA256
USE_FINETUNED_MODEL=true
```

```powershell
python -m src.models --finetuned
```

The downloader verifies existence and checksums, caches HTTP downloads, and
records a manifest. Set `FINETUNED_MODEL_PATH` for evaluation; evaluation never
silently substitutes a base model for missing fine-tuned weights.

GGUF export is not training evaluation. Test the exported model with the same
prompts and held-out questions, then inspect generated claims and code. Check
license terms for Qwen, FastAPI source material and your synthetic provider
before redistributing datasets or models.