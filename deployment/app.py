"""Free CPU Space entry point. No Git operations or automatic uploads."""

import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from app.app import create_app
from src.retriever import HybridRetriever

if __name__ == "__main__":
    retriever = HybridRetriever()
    print(retriever.build())
    del retriever
    create_app().launch(server_name="0.0.0.0", server_port=7860, share=False)