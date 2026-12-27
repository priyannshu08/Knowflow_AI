"""Launch with python -m app.app; no public tunnel or automatic upload."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr

from src.config import ROOT, load_settings
from src.generator import LocalGenerator, source_urls
from src.rag_pipeline import RAGPipeline


def initialize_feedback(path: Path = ROOT / "app/feedback.db") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY, question TEXT NOT NULL, answer TEXT NOT NULL, rating INTEGER NOT NULL CHECK (rating IN (-1,1)), timestamp TEXT NOT NULL, sources TEXT NOT NULL)")


def redact(text: str) -> str:
    return re.sub(r"(?i)(?:bearer\s+|(?:api[_-]?key|token|password)\s*[:=]\s*)\S+|\b(?:hf_|AIza|gsk_)[A-Za-z0-9_-]+", "[REDACTED]", text)


def save_feedback(result: dict[str, Any], rating: int, path: Path = ROOT / "app/feedback.db") -> None:
    if rating not in {-1, 1}:
        raise ValueError("Feedback must be thumbs up or thumbs down")
    initialize_feedback(path)
    sources = [{key: chunk[key] for key in ("page_title", "section", "section_url", "dense_similarity", "rrf_score") if key in chunk}
               for chunk in result["retrieved_sources"]]
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO feedback(question,answer,rating,timestamp,sources) VALUES (?,?,?,?,?)",
                           (redact(result["question"]), redact(result["answer"]), rating,
                            datetime.now(timezone.utc).isoformat(), json.dumps(sources)))


def source_markdown(result: dict[str, Any]) -> str:
    used = set(source_urls(result["answer"]))
    lines = []
    for chunk in result["retrieved_sources"]:
        role = "Cited" if chunk["section_url"] in used else "Retrieved only"
        title = re.sub(r"[\[\]<>]", "", chunk["page_title"])
        section = re.sub(r"[\[\]<>]", "", chunk["section"])
        lines.append(f"- **{role}**: [{title}: {section}]({chunk['section_url']})  \n  Cosine {chunk['dense_similarity']:.3f}; RRF {chunk['rrf_score']:.4f}")
    return "\n".join(lines) or "No retrieved sources."


def create_app(pipeline: Any = None) -> gr.Blocks:
    settings = load_settings()
    initialize_feedback()
    holder: dict[str, Any] = {"pipeline": pipeline}

    def get_pipeline() -> RAGPipeline:
        if holder["pipeline"] is None:
            generator = LocalGenerator(finetuned=os.getenv("USE_FINETUNED_MODEL", "true").lower() == "true")
            holder["pipeline"] = RAGPipeline(generator=generator, settings=settings, answer_mode="extractive")
        return holder["pipeline"]

    def startup() -> str:
        try:
            current = get_pipeline()
            current.generator.load()
            return current.generator.active_model
        except (OSError, ValueError, RuntimeError) as error:
            return f"Setup required: {type(error).__name__}. Check model and index configuration."

    def submit(question: str, history: list[dict[str, str]], records: list[dict[str, Any]]) -> tuple:
        current = get_pipeline()
        try:
            result = current.answer(question)
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(f"Request failed: {type(error).__name__}. Check the local setup and logs.") from error
        label = "_AI-generated explanation based on the cited source._\n\n" if result["validation_reason"] == "grounded_explanation" else ""
        updated = history + [{"role": "user", "content": question}, {"role": "assistant", "content": label + result["answer"]}]
        code = re.search(r"```(python|console|json|toml)\s*\n(.*?)```", result["answer"], re.DOTALL)
        language = {"console": "shell", "toml": None}.get(code[1], code[1]) if code else "python"
        example = gr.update(value=code[2].strip() if code else "", language=language)
        citations = result["answer"].split("**Source**", 1)[-1].strip()
        return "", updated, records + [result], source_markdown(result), example, citations, result["active_model"], ""

    def feedback(records: list[dict[str, Any]], event: gr.LikeData) -> str:
        index = event.index if isinstance(event.index, int) else event.index[0]
        record_index = index // 2
        if index % 2 == 0 or record_index >= len(records):
            return "No answer selected."
        save_feedback(records[record_index], 1 if event.liked else -1)
        return "Feedback saved locally."

    css = ".gradio-container {max-width:1180px!important} h1 {letter-spacing:0!important} .source-panel {border-top:2px solid #148272;padding-top:12px}"
    with gr.Blocks(title="KnowFlow AI", theme=gr.themes.Soft(primary_hue="emerald", secondary_hue="rose", neutral_hue="gray"), css=css) as demo:
        gr.Markdown("# KnowFlow AI\nFastAPI documentation Q&A")
        active = gr.Textbox(label="Active model", interactive=False, value="Not loaded")
        records = gr.State([])
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(type="messages", label="Documentation excerpts", height=430, show_copy_button=True)
                question = gr.Textbox(label="Question", placeholder="How do I declare a dependency?", max_lines=5)
                with gr.Row():
                    send = gr.Button("Ask", variant="primary")
                    clear = gr.Button("Clear")
                confirmation = gr.Markdown("")
            with gr.Column(scale=2):
                code = gr.Code(label="Code example", language="python", interactive=False)
                citations = gr.Markdown("", label="Cited source")
                sources = gr.Markdown("", elem_classes="source-panel")
        outputs = [question, chatbot, records, sources, code, citations, active, confirmation]
        send.click(submit, [question, chatbot, records], outputs, concurrency_limit=1, concurrency_id="inference")
        question.submit(submit, [question, chatbot, records], outputs, concurrency_limit=1, concurrency_id="inference")
        chatbot.like(feedback, [records], [confirmation])
        chatbot.clear(lambda: ([], "", "", "", ""), outputs=[records, sources, code, citations, confirmation])
        clear.click(lambda: ([], [], "", "", "", ""), outputs=[chatbot, records, sources, code, citations, confirmation])
        demo.load(startup, outputs=active, concurrency_limit=1, concurrency_id="inference")
    return demo.queue(default_concurrency_limit=1, max_size=8)


if __name__ == "__main__":
    create_app().launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
                        server_port=int(os.getenv("PORT", "7860")), share=False)