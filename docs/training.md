# QLoRA training and GGUF export

KnowFlow AI fine-tuned `Qwen/Qwen2.5-1.5B-Instruct` on Kaggle and exported
a standalone model for local CPU inference. The application does not need
the training environment or a separate adapter at runtime.

## Dataset and training

The reviewed dataset contained **900 examples**: 746 for training and 154
for validation. Of the 900, 565 were human-approved and 335 were AI-reviewed.
The 50 application benchmark questions were separate from these splits.

| Setting | Value |
|---|---|
| Hardware | NVIDIA T4 on Kaggle |
| Method | 4-bit QLoRA, rank 16, alpha 32, dropout 0 |
| Trainable parameters | 18,464,768 |
| Context window | 4,096 tokens |
| Learning rate | 0.0002 |
| Gradient accumulation | 8 steps |
| Completed run | 2 epochs, 188 optimizer steps, 35 min 14 s |

| Optimizer step | Validation loss |
|---:|---:|
| 50 | 0.6183 |
| 100 | 0.5332 |
| 150 | 0.4925 |
| 188 | 0.4752 |

The trainer reported a run-wide training loss of 0.7303. Declining validation
loss does not establish answer accuracy. The [application benchmark](benchmark.md)
measures the combined retrieval and answering pipeline.

## Export and verification

A separate CPU session merged the adapter into the base model, converted
the merged weights to F16 GGUF, then quantized them to Q4_K_M with llama.cpp.
The exported model was tested with local CPU inference.

| Artifact | Identifier |
|---|---|
| Base revision used for merging | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| llama.cpp revision | `a7309679fed956cbe27856a5e013835b8c658db5` |
| Adapter weights SHA-256 | `44700a1872dcb1f79376b035171de16163ca489b0400eaa2671366a4b02f12b0` |
| `knowflow-q4_k_m.gguf` | 986,054,624 bytes |
| GGUF SHA-256 | `1728e9cb90f56ad2562be1dcb12d1e3db4fa390874e7f0761ae101517033165f` |

## Reproduction limits

The [bundle preparation script](../scripts/prepare_kaggle.py) and
[training notebook](../training/finetune_qlora.ipynb) document the workflow,
not an exact replay. The Kaggle run used a Python 3.13 compatibility change
to compare code identities against the Python 3.11 dataset and used PyTorch
attention instead of xformers. The compatibility change was local to that
notebook session. The export ran separately.

The dataset, checkpoints and GGUF are not bundled with the repository.
If you have the exported model, follow the [local verification checklist](manual-verification.md)
before using it.
