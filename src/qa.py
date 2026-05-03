"""Grounded question answering over retrieved evidence."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from .evidence import assess_sufficiency, summarize_source_papers
from .index_builder import get_openai_client
from .retriever import PaperRetriever
from .utils import get_env, truncate_text


def format_evidence(evidence: list[dict[str, Any]], max_chars: int = 1_100) -> str:
    """Render evidence chunks for an LLM prompt."""
    blocks: list[str] = []
    for idx, item in enumerate(evidence, start=1):
        blocks.append(
            "\n".join(
                [
                    f"[E{idx}] Paper: {item.get('paper_title', 'Unknown')}",
                    f"Section: {item.get('section_title', 'Unknown')}",
                    f"Source file: {item.get('source_file', '')}",
                    f"Score: {item.get('score', 0.0):.3f}",
                    f"Passage: {truncate_text(item.get('text', ''), max_chars)}",
                ]
            )
        )
    return "\n\n".join(blocks)


def build_qa_prompt(question: str, evidence: list[dict[str, Any]], sufficient: bool) -> list[dict[str, str]]:
    """Create a grounded QA chat prompt."""
    system = (
        "You are a research-paper assistant. Answer only from the provided evidence. "
        "Cite evidence IDs like [E1] and mention paper titles when useful. "
        "If the evidence does not support an answer, say that the evidence is insufficient "
        "and explain what is missing. Do not invent details."
    )
    user = (
        f"Question:\n{question}\n\n"
        f"Evidence sufficiency heuristic: {'sufficient' if sufficient else 'possibly insufficient'}\n\n"
        f"Evidence:\n{format_evidence(evidence)}\n\n"
        "Write a concise, evidence-grounded answer with citations."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def call_chat_model(messages: list[dict[str, str]], client: OpenAI | None = None) -> str:
    """Call an OpenAI-compatible chat model."""
    client = client or get_openai_client()
    model = get_env("OPENAI_MODEL", "gpt-4o-mini")
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content or ""


def answer_question(
    question: str,
    retriever: PaperRetriever | None = None,
    top_k: int = 6,
) -> dict[str, Any]:
    """Retrieve evidence and produce a grounded answer."""
    retriever = retriever or PaperRetriever()
    evidence = retriever.search(question, top_k=top_k)
    sufficiency = assess_sufficiency(evidence)
    messages = build_qa_prompt(question, evidence, sufficiency["is_sufficient"])
    answer = call_chat_model(messages)

    return {
        "answer": answer,
        "evidence": evidence,
        "source_papers": summarize_source_papers(evidence),
        "sufficiency": sufficiency,
    }
