"""Cross-paper comparison mode for the RAG assistant."""

from __future__ import annotations

import re
from typing import Any

from .evidence import assess_sufficiency, heuristic_agreement_conflict, summarize_source_papers
from .qa import call_chat_model, format_evidence
from .retriever import PaperRetriever


COMPARE_PATTERNS = re.compile(
    r"\b(compare|comparison|versus|vs\.?|different|difference|similar|similarity|contrast|agree|conflict)\b",
    flags=re.IGNORECASE,
)


def is_comparison_question(question: str) -> bool:
    """Detect whether a user question likely needs compare mode."""
    return bool(COMPARE_PATTERNS.search(question))


def build_compare_prompt(
    question: str,
    evidence: list[dict[str, Any]],
    sufficiency: dict[str, Any],
    heuristic_analysis: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Create a compare-mode prompt."""
    system = (
        "You compare findings across research papers using only provided evidence. "
        "Organize the response into: Summary, Similarities, Differences, Agreement, "
        "Conflict or Tension, and Evidence Gaps. Cite evidence IDs like [E1]. "
        "If multiple papers are not represented or evidence is weak, state that clearly."
    )
    user = (
        f"Comparison question:\n{question}\n\n"
        f"Evidence sufficiency: {'sufficient' if sufficiency['is_sufficient'] else 'possibly insufficient'}\n"
        f"Heuristic agreement signals: {heuristic_analysis['agreement_points']}\n"
        f"Heuristic conflict signals: {heuristic_analysis['conflict_points']}\n\n"
        f"Evidence:\n{format_evidence(evidence)}\n\n"
        "Produce a careful cross-paper comparison. Avoid unsupported claims."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def compare_papers(
    question: str,
    retriever: PaperRetriever | None = None,
    top_k: int = 10,
    per_paper_limit: int = 3,
) -> dict[str, Any]:
    """Retrieve diverse evidence and synthesize a cross-paper comparison."""
    retriever = retriever or PaperRetriever()
    evidence = retriever.search_diverse(
        question,
        top_k=top_k,
        per_paper_limit=per_paper_limit,
    )
    sufficiency = assess_sufficiency(evidence, min_evidence_count=3)
    represented_papers = {item.get("paper_id") for item in evidence}
    if len(represented_papers) < 2:
        sufficiency["is_sufficient"] = False
        sufficiency["warning"] = (
            "Compare mode retrieved evidence from fewer than two papers. "
            "A cross-paper comparison may not be reliable."
        )

    heuristic_analysis = heuristic_agreement_conflict(evidence)
    messages = build_compare_prompt(question, evidence, sufficiency, heuristic_analysis)
    summary = call_chat_model(messages)

    return {
        "comparison_summary": summary,
        "involved_papers": summarize_source_papers(evidence),
        "evidence": evidence,
        "sufficiency": sufficiency,
        "agreement_conflict": heuristic_analysis,
    }
